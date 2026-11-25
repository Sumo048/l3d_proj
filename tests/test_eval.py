"""Track C tests: bootstrap, perturbation, field masks, resume/skip. Pure numpy; no simulator.
Run: python -m pytest tests/test_eval.py   (or: python tests/test_eval.py)"""
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from l3d.events import ContactEvent, strip_meta  # noqa: E402
from l3d.eval import aggregate as agg  # noqa: E402
from l3d.eval import perturb  # noqa: E402
from l3d.eval import rollout as ro  # noqa: E402


def _plan():
    g = ContactEvent(skill="grasp", arm="right",
                     contact_points=[[0.30, 0.00, 0.10], [0.30, 0.04, 0.10]], approach_dir=[0.0, 0.0, -1.0],
                     mask=dict(closing_axis=True, approach_dir=True, target_point=False, waypoints=False),
                     meta={"object": "cup", "src": "oracle"}).validate()
    p = ContactEvent(skill="place", arm="right", contact_points=[[0.30, 0.02, 0.10]], approach_dir=[0.0, 0.0, -1.0],
                     target_point=[0.1, 0.0, 0.05], waypoints=[[0.2, 0.0, 0.2]],
                     mask=dict(closing_axis=False, approach_dir=True, target_point=True, waypoints=True)).validate()
    return [g, p]


# ------------------------------------------------------------------ bootstrap
def test_bootstrap_mean_ci_matches_binomial():
    rng = np.random.default_rng(1)
    x = (rng.random(400) < 0.7).astype(float)
    p, lo, hi = agg.bootstrap_ci(x, n_boot=4000)
    se = np.sqrt(x.mean() * (1 - x.mean()) / len(x))
    assert abs(p - x.mean()) < 1e-12
    assert lo < p < hi
    assert abs((hi - lo) - 2 * 1.96 * se) < 0.15 * 2 * 1.96 * se  # within 15% of the normal-approx width


def test_bootstrap_coverage():
    rng = np.random.default_rng(2)
    hits = 0
    trials = 150
    for t in range(trials):
        x = (rng.random(60) < 0.5).astype(float)
        _, lo, hi = agg.bootstrap_ci(x, n_boot=600, seed=t)
        hits += lo <= 0.5 <= hi
    assert 0.88 <= hits / trials <= 0.99


def test_paired_diff_narrower_than_unpaired_and_detects_effect():
    rng = np.random.default_rng(3)
    n = 80
    difficulty = rng.random(n)  # shared per-unit difficulty -> strongly paired
    a = (difficulty < 0.75).astype(float)
    b = (difficulty < 0.55).astype(float)
    d, lo, hi = agg.paired_diff_ci(a, b, n_boot=4000)
    assert abs(d - (a.mean() - b.mean())) < 1e-12 and lo > 0  # clear paired effect
    # an unpaired bootstrap (independent resampling) is wider on this data
    r = np.random.default_rng(0)
    ia, ib = r.integers(0, n, (4000, n)), r.integers(0, n, (4000, n))
    un = a[ia].mean(1) - b[ib].mean(1)
    assert (hi - lo) < (np.quantile(un, 0.975) - np.quantile(un, 0.025))


def test_paired_diff_zero_for_identical():
    a = (np.random.default_rng(4).random(50) < 0.4).astype(float)
    d, lo, hi = agg.paired_diff_ci(a, a.copy(), n_boot=500)
    assert d == 0 and lo == 0 and hi == 0


def test_hierarchical_bootstrap_wider_with_model_seeds():
    rng = np.random.default_rng(5)
    base = (rng.random((100, 1)) < 0.6).astype(float)
    shift = np.array([[0.0, 0.25, -0.25]])  # model seeds differ systematically
    m = np.clip(base + (rng.random((100, 3)) < 0.5) * shift, 0, 1)
    _, lo1, hi1 = agg.bootstrap_ci(m.mean(1), n_boot=2000)
    _, lo2, hi2 = agg.bootstrap_ci(m, n_boot=2000)
    assert (hi2 - lo2) >= (hi1 - lo1) * 0.95


def _rows(executor, succ, level="L0", noise=0.0, task="t", valid=None):
    out = []
    for i, s in enumerate(succ):
        r = dict(task=task, level=level, seed=i, executor=executor, noise_cm=noise, fields="all",
                 plan_source="oracle", success=bool(s))
        if valid is not None:
            r["valid"] = valid[i]
        out.append(r)
    return out


def test_build_tables_pairing_and_invalid_drop():
    a = [1, 1, 1, 0, 1, 1, 0, 1, 1, 1]
    b = [1, 0, 0, 0, 1, 0, 0, 1, 0, 1]
    valid_a = [True] * 9 + [False]  # seed 9 invalid for A only -> dropped for both
    rows = _rows("P", a, valid=valid_a) + _rows("L", b)
    rates, diffs = agg.build_tables(rows, n_boot=500)
    by = {r["executor"]: r for r in rates}
    assert by["P"]["n"] == 9 and by["L"]["n"] == 9
    assert abs(by["P"]["success"] - np.mean(a[:9])) < 1e-12
    assert len(diffs) == 1 and diffs[0]["n_paired"] == 9
    assert diffs[0]["a"] == "L" and abs(diffs[0]["diff"] - (np.mean(b[:9]) - np.mean(a[:9]))) < 1e-12
    assert "Success rate" in agg.to_markdown(rates, diffs)


def test_dedup_keeps_last_row():
    rows = _rows("P", [0]) + _rows("P", [1])
    rates, _ = agg.build_tables(rows, n_boot=100)
    assert rates[0]["n"] == 1 and rates[0]["success"] == 1.0


# ------------------------------------------------------------------ perturbation
def test_perturb_magnitude_and_determinism():
    plan = _plan()
    for noise in (0.5, 1, 2, 4):
        a = perturb.perturb_plan(plan, seed=123, noise_cm=noise)
        b = perturb.perturb_plan(plan, seed=123, noise_cm=noise)
        assert [e.to_dict() for e in a] == [e.to_dict() for e in b]  # deterministic
        d = np.array(a[0].contact_points) - np.array(plan[0].contact_points)
        assert np.allclose(np.linalg.norm(d, axis=1), noise / 100.0, atol=1e-9)
        assert np.allclose(d[0], d[1])  # one shared offset: closing axis preserved
        assert np.allclose(a[1].contact_points, plan[1].contact_points)  # place not perturbed
        assert a[0].approach_dir == plan[0].approach_dir and a[1].target_point == plan[1].target_point
    c = perturb.perturb_plan(plan, seed=124, noise_cm=2)
    assert c[0].contact_points != perturb.perturb_plan(plan, seed=123, noise_cm=2)[0].contact_points


def test_perturb_zero_is_identity_and_directions_uniform():
    plan = _plan()
    z = perturb.perturb_plan(plan, seed=5, noise_cm=0)
    assert [e.to_dict() for e in z] == [e.to_dict() for e in plan]
    dirs = np.array([np.array(perturb.perturb_plan(plan, seed=s, noise_cm=1)[0].contact_points[0])
                     - np.array(plan[0].contact_points[0]) for s in range(2000)])
    assert np.abs(dirs.mean(0)).max() < 0.0006  # mean offset ~ 0 (1 cm = 0.01)


def test_perturb_does_not_depend_on_executor_or_meta():
    plan = _plan()
    p1 = strip_meta(perturb.make_eval_plan(plan, 7, 2.0, "all"))
    p2 = strip_meta(perturb.make_eval_plan(strip_meta(plan), 7, 2.0, "all"))
    assert [e.to_dict() for e in p1] == [e.to_dict() for e in p2]
    assert all(e.meta == {} for e in p1)


# ------------------------------------------------------------------ field ablation
def test_field_masks_remove_information():
    plan = _plan()
    c = perturb.apply_fields(plan, "centre")
    assert len(c[0].contact_points) == 1 and not any(c[0].mask.values())
    assert c[0].approach_dir == [0.0, 0.0, 0.0] and c[1].target_point is None and c[1].waypoints == []
    assert np.allclose(c[0].contact_points[0], plan[0].centre)
    a = perturb.apply_fields(plan, "approach")
    assert a[0].mask["approach_dir"] and not a[0].mask["closing_axis"] and len(a[0].contact_points) == 1
    cl = perturb.apply_fields(plan, "closing")
    assert cl[0].mask["closing_axis"] and len(cl[0].contact_points) == 2 and cl[1].target_point is None
    t = perturb.apply_fields(plan, "target")
    assert t[1].mask["target_point"] and t[1].target_point == plan[1].target_point and t[1].waypoints == []
    full = perturb.apply_fields(plan, "all")
    assert [e.to_dict() for e in full] == [e.to_dict() for e in plan]
    for lvl in perturb.FIELD_LEVELS:
        perturb.apply_fields(plan, lvl)  # all validate
    try:
        perturb.apply_fields(plan, "bogus")
        assert False
    except ValueError:
        pass


# ------------------------------------------------------------------ resume / skip
def test_seed_parsing_and_sharding_partition():
    s = ro.parse_seeds("0:20")
    assert s == list(range(20)) and ro.parse_seeds("3,5,9") == [3, 5, 9]
    parts = [ro.shard_seeds(s, f"{k}/4") for k in range(4)]
    assert sorted(sum(parts, [])) == s and all(len(set(p) & set(q)) == 0 for i, p in enumerate(parts)
                                               for q in parts[i + 1:])


def test_resume_skips_done_and_tolerates_truncated_line():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "sub", "run.jsonl")
        for s in (0, 1, 2):
            ro.append_row(path, dict(task="t", level="L0", seed=s, executor="P", noise_cm=0.0, fields="all",
                                     plan_source="oracle", model_tag="", success=True))
        with open(path, "a") as f:
            f.write('{"task": "t", "level": "L0", "se')  # killed mid-write
        done = ro.load_done(path)
        assert len(done) == 3
        todo = [s for s in range(5) if ro.episode_key("t", "L0", s, "P", 0.0, "all", "oracle", "") not in done]
        assert todo == [3, 4]
        # different noise / executor / fields are different episodes
        assert ro.episode_key("t", "L0", 0, "P", 1.0, "all", "oracle", "") not in done
        assert ro.episode_key("t", "L0", 0, "H", 0.0, "all", "oracle", "") not in done
        assert ro.load_done(os.path.join(d, "missing.jsonl")) == set()
        rows = agg.load_rows([path])  # aggregate also tolerates the truncated line
        assert len(rows) == 3



# ------------------------------------------------------------------ obs builder / frame adapter (no sim)
def test_obs_6d_roundtrip_and_pcd_geometry():
    from l3d import frames as F
    from l3d import obs
    from l3d.policy.tokens import rot6d_to_mat
    rng = np.random.default_rng(0)
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    ee7 = np.concatenate([[0.1, 0.2, 0.3], q])
    e9 = obs.ee7_to_ee9(ee7)
    assert np.allclose(rot6d_to_mat(e9[3:]), F.quat_to_mat(q), atol=1e-9) and np.allclose(e9[:3], ee7[:3])
    # camera at identity looking along +z of base; depth plane at 0.5 m; tcp at the plane centre
    K = np.array([[100.0, 0, 20], [0, 100.0, 15], [0, 0, 1]])
    depth = np.full((30, 40), 500, np.uint16)
    depth[0, 0] = 0  # invalid pixel dropped
    T = np.eye(4)
    tcp = np.array([0.0, 0.0, 0.5, 1, 0, 0, 0.0])
    pc = obs.wrist_pcd(depth, K, T, tcp, tcp, radius=0.08)
    assert pc.shape[1] == 3 and 0 < len(pc) < 30 * 40 - 1
    assert np.linalg.norm(pc, axis=1).max() <= 0.08 + 1e-6 and np.allclose(pc[:, 2], 0, atol=1e-6)
    ob = obs.make_obs(np.zeros(14), np.tile(ee7, (2, 1)), [0.5, 1.0], pc)
    assert ob["qpos"].shape == (14,) and ob["ee_pose"].shape == (2, 9) and ob["gripper"].shape == (2,)
    ep = dict(qpos=np.zeros((3, 14)), ee_pose=np.tile(ee7, (3, 2, 1)), tcp_pose=np.tile(tcp, (3, 2, 1)),
              gripper_width=np.ones((3, 2)), wrist_depth=np.stack([np.stack([depth, depth])] * 3),
              wrist_arm=np.array([0, 1, -1]), intrinsic_wrist=K, wrist_cam2base=np.tile(T, (3, 2, 1, 1)))
    assert "pcd" in obs.episode_obs(ep, 1) and "pcd" not in obs.episode_obs(ep, 2)


def test_frame_adapter_matches_frames_roundtrip():
    from types import SimpleNamespace as NS
    from l3d import frames as F
    from l3d.eval.executors import FrameAdapter
    pose = NS(p=np.array([0.0, -0.65, 0.0]), q=np.array([0.7071068, 0, 0, 0.7071068]))
    env = NS(robot=NS(left_entity_origion_pose=pose, right_entity_origion_pose=pose))
    fa = FrameAdapter(env)
    pb = np.array([0.1, 0.2, 0.3])
    pw = fa.pt("left", pb)
    assert np.allclose(F.world_to_base_points(pw, F.T_world_base(env)), pb)
    d = fa.vec("right", [0, 0, -1.0])
    assert np.allclose(d, [0, 0, -1.0], atol=1e-6)  # base z == world z


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)


def test_pregrasp_open_from_spec():
    from l3d.eval.executors import PlannerExecutor
    from l3d.events import ContactEvent
    P = PlannerExecutor()
    m2 = dict(closing_axis=True, approach_dir=True, target_point=False, waypoints=False)
    m1 = dict(closing_axis=False, approach_dir=True, target_point=False, waypoints=False)
    cup = ContactEvent("grasp", "left", [[0, 0, 0], [0, 0.012, 0]], [0, 0, -1.0], m2).validate()
    wide = ContactEvent("grasp", "left", [[0, 0, 0], [0, 0.2, 0]], [0, 0, -1.0], m2).validate()
    centre = ContactEvent("grasp", "left", [[0, 0, 0]], [0, 0, -1.0], m1).validate()
    assert 0.5 < P._pregrasp_open(cup) < 0.65          # expert uses 0.6 on the cup wall
    assert P._pregrasp_open(wide) == 1.0 and P._pregrasp_open(centre) == 1.0
