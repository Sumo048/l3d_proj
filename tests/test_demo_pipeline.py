"""Demo composition on CPU, using the probe frames if present."""
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import demo_pipeline as dp  # noqa: E402

D = os.environ.get("L3D_DATA", "/work/hdd/bjmd/sbhattacharya5/l3d")
FR = os.path.join(D, "cache", "first_frames_probe", "place_empty_cup", "L0_s000000")
PL = os.path.join(D, "cache", "vlm_plans", "ai_probe_place_empty_cup.jsonl")
pytestmark = pytest.mark.skipif(not os.path.exists(FR) or not os.path.exists(PL), reason="probe data missing")
INFO = dict(task="place_empty_cup", level="L0", seed=0, executor="H", ckpt="/x/lgeom/best.pt", plan_source="vlm")


def test_compose_intro():
    meta = json.load(open(FR + "/meta.json"))
    entry = dp.load_plan_entry(PL, "L0_s000000")
    imgs = dp.compose_intro(FR, entry, INFO, raw_reasoner=dp.reasoner_raw_text(PL, "L0_s000000", meta))
    assert len(imgs) == 4 and len({im.size for im in imgs}) == 1
    assert np.asarray(imgs[0]).std() > 5
    pr = dp.project_events(entry["events"], meta)
    # lifted point re-projects onto the pointer's pixel (round trip through l3d.frames, < 3 px)
    uv = entry["events"][0]["meta"]["pix"]["centre"]
    assert abs(pr[0]["pts"][0][0] - uv[0]) < 3 and abs(pr[0]["pts"][0][1] - uv[1]) < 3


def test_compose_rollout():
    frames = [np.full((480, 640, 3), 40 + i, np.uint8) for i in range(30)]
    log = [dict(phase="planner: free-space motion" if i < 15 else "learned skill: near contact",
                event="1/2 grasp (left arm)", arms={"left": "active: grasp (1/2)"}, step=i * 20) for i in range(30)]
    out = dp.compose_rollout(frames, log, INFO, success=True, hold=3)
    assert len(out) == 30 and out[0].size == (640 + dp.PANEL_W, 480 + dp.HEAD_H)
    assert not np.array_equal(np.asarray(out[0]), np.asarray(out[-1]))


def test_oracle_banner_differs():
    f = [np.zeros((480, 640, 3), np.uint8)]
    a = dp.compose_rollout(f, [{}], dict(INFO, plan_source="oracle"))[0]
    b = dp.compose_rollout(f, [{}], INFO)[0]
    assert np.asarray(a)[50, 100, 0] > 150 and np.asarray(b)[50, 100, 0] < 100  # red banner only for oracle
