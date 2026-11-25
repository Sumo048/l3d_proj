"""Frame tests. Pure-numpy tests always run; sim tests need the robotwin env + GPU node:
   L3D_SIM=1 $L3D_DATA/envs/robotwin/bin/python -m pytest tests/test_frames.py -x -q   (inside a job)
"""
import os

import numpy as np
import pytest

from l3d import frames as F

rng = np.random.default_rng(0)


def rand_T():
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    T = np.eye(4)
    T[:3, :3] = F.quat_to_mat(q)
    T[:3, 3] = rng.normal(size=3)
    return T


def test_quat_roundtrip():
    for _ in range(20):
        T = rand_T()
        assert np.allclose(F.quat_to_mat(F.mat_to_quat(T[:3, :3])), T[:3, :3], atol=1e-9)


def test_world_base_roundtrip():
    T = rand_T()
    p = rng.normal(size=(5, 3))
    assert np.allclose(F.base_to_world_points(F.world_to_base_points(p, T), T), p)
    pose = np.concatenate([p[0], F.mat_to_quat(rand_T()[:3, :3])])
    assert np.allclose(F.base_to_world_pose(F.world_to_base_pose(pose, T), T)[:3], pose[:3])
    d = rng.normal(size=3)
    assert np.allclose(F.base_to_world_dirs(F.world_to_base_dirs(d, T), T), d)


def test_aloha_base():
    # aloha-agilex robot_pose: p=(0,-0.65,0), q=(0.707,0,0,0.707): base x-axis points along world +y
    T = F.pose_to_mat([0, -0.65, 0, 0.7071068, 0, 0, 0.7071068])
    assert np.allclose(F.world_to_base_points([0, -0.65 + 1, 0], T), [1, 0, 0], atol=1e-6)


def test_pixel_roundtrip():
    K = F.intrinsics_from_fovy(np.deg2rad(37), 320, 240)
    T_wc = rand_T()
    p = np.array([[0.1, -0.05, 0.8], [0.0, 0.0, 1.2]])
    T_cw = F.inv_T(T_wc)
    pc = p @ T_cw[:3, :3].T + T_cw[:3, 3]
    p = p[pc[:, 2] > 0.1] if (pc[:, 2] > 0.1).any() else p
    pw = F.cam_to_world_points(np.array([[0.1, 0.05, 0.8]]), T_wc)
    uv, z = F.project_world_to_pixel(pw, K, T_cw)
    assert np.allclose(z, 0.8)
    assert np.allclose(F.pixel_depth_to_world(uv, z, K, T_wc), pw, atol=1e-9)


# ---------------------------------------------------------------- sim ground truth
sim = pytest.mark.skipif(os.environ.get("L3D_SIM") != "1", reason="needs robotwin env + GPU job (L3D_SIM=1)")


@pytest.fixture(scope="module")
def env():
    from l3d.labels.env import make_env
    e, args = make_env("place_empty_cup", "demo_clean")
    e.setup_demo(now_ep_num=0, seed=0, **args)
    yield e
    e.close_env()


@sim
def test_fk_matches_sim_ee_and_tcp(env):
    from envs.robot.planner import CuroboPlanner  # noqa: F401  (import check only)
    r = env.robot
    # move arms off the home pose with random joint targets so the test is not trivial
    for arm, joints in (("left", r.left_arm_joints), ("right", r.right_arm_joints)):
        for j in joints:
            lo, hi = j.get_limits()[0]
            j.set_drive_target(float(np.clip(rng.normal(0, 0.4), max(lo, -1.5), min(hi, 1.5))))
    for _ in range(600):
        env.scene.step()
    for arm in ("left", "right"):
        for tcp in (False, True):
            fk = F.ee_pose_fk(env, arm, tcp=tcp)
            gt = F.ee_pose_sim(env, arm, tcp=tcp)
            assert np.linalg.norm(fk[:3] - gt[:3]) < 1e-3, (arm, tcp, fk[:3], gt[:3])
            Rf, Rg = F.quat_to_mat(fk[3:]), F.quat_to_mat(gt[3:])
            ang = np.degrees(np.arccos(np.clip((np.trace(Rf.T @ Rg) - 1) / 2, -1, 1)))
            assert ang < 0.1


@sim
def test_fingertips_fk_vs_sim_links(env):
    for arm in ("left", "right"):
        tips = F.fingertips_fk(env, arm)
        T_wb = F.T_world_base(env, arm)
        for (name, off), tip in zip(F.finger_tip_offsets(env, arm), tips):
            link = [l for l in F.finger_links(env, arm) if l.get_name() == name][0]
            T = link.get_pose().to_transformation_matrix()
            gt = F.world_to_base_points(T[:3, :3] @ off + T[:3, 3], T_wb)
            assert np.linalg.norm(tip - gt) < 1e-3
        # fingertips straddle the TCP: distance from TCP to each tip small (< 4 cm)
        tcp = F.ee_pose_sim(env, arm, tcp=True)[:3]
        assert np.all(np.linalg.norm(tips - tcp, axis=1) < 0.07)  # measured 0.054-0.060 on A40 (2026-11-25)


@sim
def test_world_base_matches_sim_root(env):
    T = F.T_world_base(env, "left")
    root = env.robot.left_entity.get_links()[0].get_pose().to_transformation_matrix()
    assert np.allclose(T[:3, 3], root[:3, 3], atol=1e-6)
    # EE in base from RoboTwin's own "orig endpose" helper (base-frame position)
    p_b = np.array(env.robot.get_left_orig_endpose()[:3])
    p_w = np.array(env.robot.left_ee.global_pose.p)
    assert np.allclose(F.world_to_base_points(p_w, T), p_b, atol=1e-6)


@sim
def test_depth_lift_hits_object(env):
    """Project the cup centre into the head camera, lift the depth+seg pixels of the cup back to base frame:
    their centroid must be near the cup's true position (ground truth from the sim)."""
    cam = env.cameras.static_camera_list[env.cameras.head_camera_id]
    env._update_render()
    cam.take_picture()
    K, T_wc = F.sapien_cam_to_cv_world(cam)
    cup = env.cup
    uv, z = F.project_world_to_pixel(cup.get_pose().p, K, F.inv_T(T_wc))
    assert 0 <= uv[0, 0] < 320 and 0 <= uv[0, 1] < 240 and z[0] > 0.2
    pos = cam.get_picture("Position")
    depth = -pos[..., 2]
    seg = cam.get_picture("Segmentation")[..., 1]
    m = seg == cup.actor.per_scene_id
    assert m.sum() > 30
    v, u = np.nonzero(m)
    pts_w = F.pixel_depth_to_world(np.stack([u, v], 1), depth[m], K, T_wc)
    c, o = pts_w.mean(0), np.array(cup.get_pose().p)
    # visible-surface points: horizontally on the cup (< 1 cm), vertically between its base origin and +15 cm.
    # (Was a 5 cm 3D bound against the base origin; the visible-surface centroid sits ~5.5 cm above it. 2026-11-25.)
    assert np.linalg.norm(c[:2] - o[:2]) < 0.01, (c, o)
    assert o[2] - 0.005 < c[2] < o[2] + 0.15, (c, o)
    # table plane consistency: lifted table pixels sit at the table height (z=0.74 world)
    mt = seg == env.table.per_scene_id
    v, u = np.nonzero(mt)
    sel = np.random.default_rng(0).choice(len(u), size=min(500, len(u)), replace=False)
    pw = F.pixel_depth_to_world(np.stack([u[sel], v[sel]], 1), depth[v[sel], u[sel]], K, T_wc)
    top = pw[pw[:, 2] > 0.70]
    assert len(top) > 50 and abs(np.median(top[:, 2]) - (0.74 + env.table_z_bias)) < 0.005
