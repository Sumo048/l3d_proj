"""Press target definition (oracle recompute, P conversion, VLM stroke) and first-frame writer. CPU only."""
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from l3d.eval.executors import press_tcp_goal  # noqa: E402
from l3d.labels import oracle  # noqa: E402
from l3d.vlm import prompts, sim_frames  # noqa: E402


def test_press_target_formula():
    # contact z 0.770, TCP touches at 0.800 and ends at 0.785 (surface pushed 1.5 cm) -> target z 0.755
    t = oracle.press_target([0.2, 0.1, 0.770], [0.2, 0.1, 0.800], [0.2, 0.1, 0.785])
    assert np.allclose(t, [0.2, 0.1, 0.755])


def _side_and_tcp(T=40):
    tcp = np.zeros((T, 2, 7))
    tcp[..., 3] = 1
    z = np.concatenate([np.linspace(0.9, 0.80, 20), np.linspace(0.80, 0.785, 10), np.full(10, 0.785)])
    tcp[:, 1, :3] = np.stack([np.full(T, 0.2), np.full(T, 0.1), z], 1)  # right arm, descending in z
    ev = dict(skill="press", arm="right", contact_points=[[0.2, 0.1, 0.77]], approach_dir=[0, 0, -1],
              target_point=[0.2, 0.1, 0.785], meta={})
    side = dict(events=[ev], event_info=[dict(arm="right", skill="press", start=0, done=29, end=39, object="s")])
    return side, tcp


def test_recompute_press_targets_exact_contact_frame():
    side, tcp = _side_and_tcp()
    side["event_info"][0]["contact"] = 19  # tcp z 0.80 at the first contact
    ev = oracle.recompute_press_targets(side, tcp)[0]
    assert np.allclose(ev["target_point"], [0.2, 0.1, 0.77 + (0.785 - 0.80)], atol=1e-6)
    assert ev["meta"]["press_target_def"] == "surface_displaced"
    assert side["events"][0]["target_point"] == [0.2, 0.1, 0.785]  # input untouched
    again = oracle.recompute_press_targets(dict(side, events=[ev]), tcp)[0]  # idempotent
    assert again["target_point"] == ev["target_point"]


def test_recompute_heuristic_finds_slowdown():
    side, tcp = _side_and_tcp()
    ev = oracle.recompute_press_targets(side, tcp)[0]
    assert 0.0 < 0.77 - ev["target_point"][2] < 0.03  # surface displaced by ~1.5 cm, not the old 4.3 cm offset


def test_non_press_events_untouched():
    side, tcp = _side_and_tcp()
    side["events"][0]["skill"] = "grasp"
    assert oracle.recompute_press_targets(side, tcp)[0]["target_point"] == [0.2, 0.1, 0.785]


def test_P_conversion():
    c, tgt = np.array([0.3, 0.0, 0.77]), np.array([0.3, 0.0, 0.75])
    assert np.allclose(press_tcp_goal(c, tgt), tgt)                      # TCP at contact = contact
    tcp_c = np.array([0.3, 0.0, 0.80])                                   # fingertips touch 3 cm above the contact
    assert np.allclose(press_tcp_goal(c, tgt, tcp_c), [0.3, 0.0, 0.78])  # follows the surface down 2 cm


def test_vlm_stroke_constant():
    assert prompts.PRESS_STROKE_M == 0.02


def test_frame_writer_colour_order_and_format(tmp_path):
    rgb = np.zeros((48, 64, 3), np.uint8)
    rgb[10, 20] = (255, 0, 0)  # RED in RGB order
    depth = np.full((48, 64), 0.9, np.float32)
    d = str(tmp_path / "L0_s000003")
    K = np.array([[50.0, 0, 32], [0, 50, 24], [0, 0, 1]])
    sim_frames.write_frame(d, rgb, depth, K, np.eye(4), {"left": np.eye(4), "right": np.eye(4)}, "t", "L0", 3,
                           "do it", 100003)
    back = np.asarray(Image.open(os.path.join(d, "rgb.png")).convert("RGB"))
    assert tuple(back[10, 20]) == (255, 0, 0)
    assert np.load(os.path.join(d, "depth.npy")).dtype == np.float32
    m = json.load(open(os.path.join(d, "meta.json")))
    assert m["image_size"] == [64, 48] and m["level"] == 0 and m["seed"] == 3
    assert set(m["world_to_base"]) == {"left", "right"}
    assert sim_frames.frame_done(d) and sorted(os.listdir(d)) == ["depth.npy", "meta.json", "rgb.png"]
    assert not any(k in m for k in ("objects", "instances", "obj_pose", "events", "labels"))
