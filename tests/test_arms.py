"""Comparison arms (nolift, 2d), RoboTwin protocol seeds and rollout --vlm_arm file selection. No simulator."""
import builtins
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from l3d import frames as F  # noqa: E402
from l3d.eval import rollout as ro  # noqa: E402
from l3d.events import ContactEvent  # noqa: E402
from l3d.vlm import lift, plan, prompts  # noqa: E402
from test_vlm_plan import C2W, K, W2B, FakePointer, FakeReasoner, make_frame  # noqa: E402


# ------------------------------------------------------------------ mock VLM outputs
def nolift_text(events):
    return json.dumps({"events": events})


GOOD = [
    dict(skill="grasp", arm="left", object="cup", part="handle", approach="from_above",
         contact_points=[[0.30, 0.00, 0.02], [0.30, 0.04, 0.02]], target_point=None),
    dict(skill="place", arm="left", object="cup", part="body", approach="from_above",
         contact_points=[], target_point=[0.1, 0.1, 0.05]),
]


class FakeNolift:
    def __init__(self, events):
        self.events, self.prompts = events, []

    def chat(self, image, text, system=None, max_tokens=0, temperature=0, seed=0):
        self.prompts.append(text)
        return nolift_text(self.events) if isinstance(self.events, list) else self.events


def _run_nolift(tmp_path, client):
    root = tmp_path / "frames"
    root.mkdir()
    make_frame(str(root))
    out = str(tmp_path / "plans" / "t.jsonl")
    plan.run(str(root), plan.arm_out_path(out, "nolift"), reasoner=client, log=lambda *a: None, arm="nolift")
    path = tmp_path / "plans" / "t_nolift.jsonl"
    return json.loads(open(path).readline())


# ------------------------------------------------------------------ nolift
def test_nolift_plan_validates_through_contact_event(tmp_path):
    cl = FakeNolift(GOOD)
    rec = _run_nolift(tmp_path, cl)
    assert rec["status"] == "ok" and rec["arm"] == "nolift"
    evs = [ContactEvent.from_dict(e) for e in rec["events"]]  # re-validates
    g, p = evs
    assert g.mask["closing_axis"] and len(g.contact_points) == 2
    assert np.allclose(g.approach_dir, [0, 0, -1], atol=1e-6)
    assert p.contact_points == [pytest.approx(g.centre)] and p.target_point == [0.1, 0.1, 0.05]
    assert g.meta["source"] == "vlm_nolift"
    # the prompt carries the camera description (position/orientation/intrinsics) but no depth values
    pr = cl.prompts[0]
    assert "fx=500.0" in pr and "camera position" in pr and "optical axis" in pr and "depth" in pr.lower()
    # camera position in the left base frame: world (0,0,1) -> base (-0.3, 0, 1)
    assert "[-0.300, +0.000, +1.000]" in pr


def test_nolift_rejects_bad_plans(tmp_path):
    bad_range = [dict(GOOD[0], contact_points=[[30.0, 0, 0]])]
    (tmp_path / "a").mkdir()
    assert _run_nolift(tmp_path / "a", FakeNolift(bad_range))["status"].startswith("nolift_fail:out_of_range")
    no_target = [GOOD[0], dict(GOOD[1], target_point=None)]
    (tmp_path / "b").mkdir()
    assert _run_nolift(tmp_path / "b", FakeNolift(no_target))["status"].startswith("nolift_fail:no_target")
    (tmp_path / "c").mkdir()
    assert _run_nolift(tmp_path / "c", FakeNolift([dict(GOOD[0], contact_points=[])]))["status"].startswith(
        "nolift_fail:no_contact")
    (tmp_path / "d").mkdir()
    assert _run_nolift(tmp_path / "d", FakeNolift("no json at all"))["status"].startswith("reasoner_fail")
    with pytest.raises(ValueError):
        prompts.parse_nolift('{"events":[{"skill":"grasp","arm":"left","contact_points":[[1,2]]}]}')


def test_nolift_two_close_points_become_single(tmp_path):
    ev = [dict(GOOD[0], contact_points=[[0.3, 0, 0.02], [0.3, 0.001, 0.02]])]
    rec = _run_nolift(tmp_path, FakeNolift(ev))
    assert rec["status"] == "ok" and len(rec["events"][0]["contact_points"]) == 1
    assert not rec["events"][0]["mask"]["closing_axis"]


# ------------------------------------------------------------------ 2d table-plane lift
def _synthetic_camera():
    # camera 0.9 m above the table-height plane, looking forward and down (OpenCV axes), yawed, with a base offset
    th = np.deg2rad(50.0)
    fwd = np.array([np.sin(0.4) * np.cos(th), np.cos(0.4) * np.cos(th), -np.sin(th)])
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd], 1)
    c2w = np.eye(4)
    c2w[:3, :3] = R
    c2w[:3, 3] = [0.05, -0.55, 0.74 + 0.9]
    ang = 0.6
    Rb = np.array([[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1]])
    T_wb = np.eye(4)
    T_wb[:3, :3] = Rb
    T_wb[:3, 3] = [0.1, -0.65, 0.0]
    return np.array(K), c2w, F.inv_T(T_wb), T_wb


@pytest.mark.parametrize("p_w", [[0.0, 0.0, 0.74], [0.15, -0.2, 0.74], [-0.2, 0.1, 0.74]])
def test_table_plane_lift_recovers_known_point(p_w):
    Kc, c2w, w2b, T_wb = _synthetic_camera()
    uv, z = F.project_world_to_pixel(np.array([p_w]), Kc, F.inv_T(c2w))
    assert z[0] > 0 and 0 <= uv[0, 0] < 640 and 0 <= uv[0, 1] < 480
    pb = lift.lift_pixel_table(Kc, c2w, w2b, uv[0, 0], uv[0, 1], 0.74)
    assert np.linalg.norm(np.array(pb) - F.world_to_base_points(np.array(p_w), T_wb)) < 1e-3
    pw = lift.ray_table_world(Kc, c2w, uv[0, 0], uv[0, 1], 0.74)
    assert np.linalg.norm(pw - np.array(p_w)) < 1e-3


def test_table_plane_other_height_and_degenerate():
    Kc, c2w, w2b, T_wb = _synthetic_camera()
    p_w = np.array([0.1, -0.1, 0.77])  # raised table (domain randomisation)
    uv, _ = F.project_world_to_pixel(np.array([p_w]), Kc, F.inv_T(c2w))
    pb = lift.lift_pixel_table(Kc, c2w, w2b, *uv[0], z_table=lift.table_height({"table_height": 0.77}))
    assert np.linalg.norm(np.array(pb) - F.world_to_base_points(p_w, T_wb)) < 1e-3
    assert lift.table_height({}) == 0.74 and lift.table_height({"table_height": float("nan")}) == 0.74
    # ray pointing above the horizon never meets the table
    assert lift.lift_pixel_table(Kc, c2w, w2b, 320, -5000, 0.74) is None


def test_2d_arm_plan_uses_full_pointer_cache_and_no_depth(tmp_path, monkeypatch):
    root = tmp_path / "frames"
    root.mkdir()
    make_frame(str(root))
    out = str(tmp_path / "plans" / "t.jsonl")
    plan.run(str(root), out, reasoner=FakeReasoner(), pointer=FakePointer(), log=lambda *a: None)
    opened = []
    real_open, real_load = builtins.open, np.load
    monkeypatch.setattr(builtins, "open", lambda f, *a, **k: (opened.append(str(f)), real_open(f, *a, **k))[1])
    monkeypatch.setattr(np, "load", lambda f, *a, **k: (opened.append(str(f)), real_load(f, *a, **k))[1])
    plan.run(str(root), plan.arm_out_path(out, "2d"), reasoner=None, pointer=None, log=lambda *a: None, arm="2d")
    monkeypatch.undo()
    assert not any(p.endswith("depth.npy") for p in opened)
    full = json.loads(open(out).readline())
    two = json.loads(open(str(tmp_path / "plans" / "t_2d.jsonl")).readline())
    assert two["status"] == "ok" and two["arm"] == "2d"
    g = two["events"][0]
    # pixel ~ image centre; camera 1.0 m above the world origin looking down, default table 0.74 -> world z 0.74,
    # base z = 0.74 (W2B has no z offset) whereas the depth lift of the full plan gave z = 0.02
    assert abs(g["contact_points"][0][2] - 0.74) < 1e-6
    assert abs(full["events"][0]["contact_points"][0][2] - 0.02) < 1e-6
    assert g["meta"]["pix"] == full["events"][0]["meta"]["pix"]  # same pointer pixels
    assert g["meta"]["source"] == "vlm_2d"
    ContactEvent.from_dict(g)


# ------------------------------------------------------------------ no oracle / no depth in either new arm
@pytest.mark.parametrize("arm", ["nolift", "2d"])
def test_arms_never_open_oracle_labels_or_depth(tmp_path, monkeypatch, arm):
    root = tmp_path / "frames"
    root.mkdir()
    make_frame(str(root))
    out = str(tmp_path / "plans" / "t.jsonl")
    if arm == "2d":
        plan.run(str(root), out, reasoner=FakeReasoner(), pointer=FakePointer(), log=lambda *a: None)
    opened = []
    real_open, real_load = builtins.open, np.load
    monkeypatch.setattr(builtins, "open", lambda f, *a, **k: (opened.append(str(f)), real_open(f, *a, **k))[1])
    monkeypatch.setattr(np, "load", lambda f, *a, **k: (opened.append(str(f)), real_load(f, *a, **k))[1])
    plan.run(str(root), plan.arm_out_path(out, arm), reasoner=FakeNolift(GOOD) if arm == "nolift" else None,
             pointer=None, log=lambda *a: None, arm=arm)
    monkeypatch.undo()
    reads = {os.path.basename(p) for p in opened if str(root) in p}
    assert reads <= set(plan.NO_DEPTH_FRAME_FILES), reads
    assert not any("oracle" in os.path.basename(p) or "label" in os.path.basename(p) for p in opened if str(root) in p)


def test_arm_modules_do_not_import_oracle_code():
    import re
    import l3d.vlm.arms as am
    for mod in (am, plan):
        src = open(mod.__file__).read()
        imports = " ".join(re.findall(r"^\s*(?:from|import) .*$", src, flags=re.M))
        assert "metrics" not in imports and "labels" not in imports and "oracle" not in imports


def test_nolift_prompt_has_no_oracle_fields(tmp_path):
    root = tmp_path / "frames"
    root.mkdir()
    d = make_frame(str(root))
    fr = plan.load_frame(d, with_depth=False)
    assert fr.depth is None
    from l3d.vlm import arms
    p = arms.nolift_prompt_for(fr)
    assert "secret" not in p and "oracle" not in p.lower()


# ------------------------------------------------------------------ rollout --vlm_arm
def test_vlm_plan_file_names_and_plan_label():
    base = os.path.join(ro.L3D_DATA, "cache", "vlm_plans")
    assert ro.vlm_plan_file("t", "L0", "full") == os.path.join(base, "t_L0.jsonl")
    assert ro.vlm_plan_file("t", "L0", "nolift") == os.path.join(base, "t_L0_nolift.jsonl")
    assert ro.vlm_plan_file("t", "L0", "2d", name="demo_t_L0") == os.path.join(base, "demo_t_L0_2d.jsonl")
    assert [ro.plan_label("vlm", a) for a in ro.VLM_ARMS] == ["vlm", "vlm_nolift", "vlm_2d"]
    assert ro.plan_label("oracle") == "oracle"
    assert plan.arm_out_path("/x/demo_t_L0.jsonl", "nolift") == "/x/demo_t_L0_nolift.jsonl"


def _write_plans(root, task, level, idx):
    os.makedirs(os.path.join(root, "cache", "vlm_plans"), exist_ok=True)
    ev = ContactEvent("grasp", "left", [[0.3, 0, 0.02]], [0, 0, -1],
                      dict(closing_axis=False, approach_dir=True, target_point=False, waypoints=False)).validate()
    for arm, z in (("full", 0.02), ("nolift", 0.03), ("2d", 0.74)):
        e = ev.to_dict()
        e["contact_points"] = [[0.3, 0, z]]
        rows = [dict(frame_id=f"{level}_s{idx:06d}", status="ok", events=[e]),
                dict(frame_id=f"{level}_s{idx + 1:06d}", status="lift_fail:grasp:cup", events=[])]
        with open(ro.vlm_plan_file(task, level, arm), "w") as f:
            f.write("\n".join(json.dumps(r) for r in rows) + "\n")


def test_get_plan_selects_matching_arm_file(tmp_path, monkeypatch):
    monkeypatch.setattr(ro, "L3D_DATA", str(tmp_path))
    _write_plans(str(tmp_path), "t", "L0", 3)
    env_seed = ro.SEED_BASE["L0"] + 3
    z = {a: ro.get_plan("vlm", "t", env_seed, "L0", vlm_arm=a)[0].contact_points[0][2] for a in ro.VLM_ARMS}
    assert z == {"full": 0.02, "nolift": 0.03, "2d": 0.74}
    assert ro.get_plan("vlm", "t", env_seed, "L0")[0].contact_points[0][2] == 0.02  # default = full
    with pytest.raises(ro.VlmPlanFailed):
        ro.get_plan("vlm", "t", env_seed + 1, "L0", vlm_arm="nolift")
    with pytest.raises(LookupError):
        ro.get_plan("vlm", "t", env_seed + 5, "L0", vlm_arm="2d")


def test_vlm_arm_requires_vlm_plan_source():
    with pytest.raises(SystemExit):
        ro.main(["--executor", "P", "--task", "x", "--out", "/tmp/never.jsonl", "--vlm_arm", "2d"])


# ------------------------------------------------------------------ RoboTwin protocol seeds
def test_protocol_seed_scheme_matches_robotwin():
    # eval_policy_xpolicylab.py:306  st_seed = 100000 * (1 + seed)
    assert [ro.robotwin_start_seed(s) for s in (0, 1, 2, 4)] == [100000, 200000, 300000, 500000]
    assert ro.robotwin_max_attempts(100) == 5000 and ro.robotwin_max_attempts(10, workers=4) == 500
    st = ro.robotwin_seed_stream(0, 100)
    first = [next(st) for _ in range(3)]
    assert first == [100000, 100001, 100002]
    assert len(list(ro.robotwin_seed_stream(1, 100))) == 5000
    assert ro.RT_PROTOCOL["test_num"] == 100
    assert ro.RT_PROTOCOL["settings"]["easy"][1:] == ("demo_clean", "seen")
    assert ro.RT_PROTOCOL["settings"]["hard"][1:] == ("demo_randomized", "unseen")
    # the first-frame id of a protocol seed carries the raw simulator seed (SEED_BASE 0)
    assert ro.SEED_BASE["RT-Easy"] == ro.SEED_BASE["RT-Hard"] == 0


def test_protocol_constants_agree_with_robotwin_source():
    rt = os.path.join(ro.ROBOTWIN, "scripts", "eval_policy_xpolicylab.py")
    if not os.path.exists(rt):
        pytest.skip("RoboTwin checkout not available")
    src = open(rt).read()
    assert "st_seed = 100000 * (1 + seed)" in src
    assert 'usr_args.get("test_num", 100)' in src
    cfg = os.path.join(ro.ROBOTWIN, "env_cfg", "task_config")
    assert "eval_instruction: seen" in open(os.path.join(cfg, "demo_clean.yml")).read()
    assert "eval_instruction: unseen" in open(os.path.join(cfg, "demo_randomized.yml")).read()
