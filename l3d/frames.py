"""Coordinate transforms for l3d. ONE function per transform; everything else must call these.

Conventions
-----------
* Quaternions are wxyz (sapien / transforms3d). Poses are 7-vectors [x,y,z,qw,qx,qy,qz] or 4x4 matrices.
* WORLD = sapien world. BASE = robot base frame = the embodiment root pose (`robot_pose` in the embodiment
  config); aloha-agilex shares ONE base for both arms (left/right differ only in arm links).
* Camera matrices are OpenCV (x right, y down, z forward). Depth is the z-depth in metres
  (RoboTwin stores mm = -Position.z of the OpenGL buffer, which equals OpenCV z).
* "EE pose" = RoboTwin's `get_{left,right}_ee_pose()` (gripper reference, x forward, 0.12 m behind the
  fingertip centre for aloha); "TCP pose" = `get_*_tcp_pose()` (fingertip centre).

Pure-numpy functions come first (no sim needed); sim-dependent helpers take the RoboTwin task env.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

ARM_IDX = {"left": 0, "right": 1}


# ---------------------------------------------------------------- quaternion / matrix basics
def quat_to_mat(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def mat_to_quat(R) -> np.ndarray:
    R = np.asarray(R, dtype=np.float64)
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q) * (1 if q[0] >= 0 else -1)


def pose_to_mat(pose) -> np.ndarray:
    pose = np.asarray(pose, dtype=np.float64)
    T = np.eye(4)
    T[:3, :3] = quat_to_mat(pose[3:7])
    T[:3, 3] = pose[:3]
    return T


def mat_to_pose(T) -> np.ndarray:
    return np.concatenate([T[:3, 3], mat_to_quat(T[:3, :3])])


def inv_T(T) -> np.ndarray:
    T = np.asarray(T, dtype=np.float64)
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


# ---------------------------------------------------------------- world <-> base
def T_world_base(env, arm: str = "left") -> np.ndarray:
    """4x4 pose of the robot base (embodiment root) in the world, for the robot carrying `arm`.
    For dual-arm embodiments (aloha-agilex) both arms return the same matrix."""
    pose = env.robot.left_entity_origion_pose if arm == "left" else env.robot.right_entity_origion_pose
    return pose_to_mat(np.concatenate([pose.p, pose.q]))


def world_to_base_points(p_w, T_wb) -> np.ndarray:
    p = np.atleast_2d(np.asarray(p_w, dtype=np.float64))
    out = (p - T_wb[:3, 3]) @ T_wb[:3, :3]  # R^T (p - t)
    return out[0] if np.ndim(p_w) == 1 else out


def base_to_world_points(p_b, T_wb) -> np.ndarray:
    p = np.atleast_2d(np.asarray(p_b, dtype=np.float64))
    out = p @ T_wb[:3, :3].T + T_wb[:3, 3]
    return out[0] if np.ndim(p_b) == 1 else out


def world_to_base_dirs(d_w, T_wb) -> np.ndarray:
    d = np.asarray(d_w, dtype=np.float64)
    return d @ T_wb[:3, :3]


def base_to_world_dirs(d_b, T_wb) -> np.ndarray:
    return np.asarray(d_b, dtype=np.float64) @ T_wb[:3, :3].T


def world_to_base_pose(pose_w, T_wb) -> np.ndarray:
    return mat_to_pose(inv_T(T_wb) @ pose_to_mat(pose_w))


def base_to_world_pose(pose_b, T_wb) -> np.ndarray:
    return mat_to_pose(T_wb @ pose_to_mat(pose_b))


# ---------------------------------------------------------------- camera
def intrinsics_from_fovy(fovy_rad: float, w: int, h: int) -> np.ndarray:
    fy = 0.5 * h / np.tan(0.5 * fovy_rad)
    return np.array([[fy, 0, w / 2.0], [0, fy, h / 2.0], [0, 0, 1.0]])


def project_world_to_pixel(p_w, K, T_cam_world) -> Tuple[np.ndarray, np.ndarray]:
    """World point(s) -> (uv (N,2), z-depth (N,)). T_cam_world is the OpenCV world->camera 4x4."""
    p = np.atleast_2d(np.asarray(p_w, dtype=np.float64))
    pc = p @ T_cam_world[:3, :3].T + T_cam_world[:3, 3]
    uv = pc @ K.T
    return uv[:, :2] / uv[:, 2:3], pc[:, 2]


def pixel_depth_to_cam(uv, depth, K) -> np.ndarray:
    uv = np.atleast_2d(np.asarray(uv, dtype=np.float64))
    d = np.atleast_1d(np.asarray(depth, dtype=np.float64))
    x = (uv[:, 0] - K[0, 2]) / K[0, 0] * d
    y = (uv[:, 1] - K[1, 2]) / K[1, 1] * d
    return np.stack([x, y, d], axis=1)


def cam_to_world_points(p_c, T_world_cam) -> np.ndarray:
    return np.atleast_2d(p_c) @ T_world_cam[:3, :3].T + T_world_cam[:3, 3]


def pixel_depth_to_world(uv, depth, K, T_world_cam) -> np.ndarray:
    return cam_to_world_points(pixel_depth_to_cam(uv, depth, K), T_world_cam)


def pixel_depth_to_base(uv, depth, K, T_world_cam, T_wb) -> np.ndarray:
    return world_to_base_points(pixel_depth_to_world(uv, depth, K, T_world_cam), T_wb)


def depth_to_cam_points(depth_m: np.ndarray, K, stride: int = 1, max_depth: float = 3.0) -> np.ndarray:
    """Dense depth image (H,W) metres -> (N,3) camera-frame points (invalid/zero/far dropped)."""
    h, w = depth_m.shape
    v, u = np.mgrid[0:h:stride, 0:w:stride]
    d = depth_m[::stride, ::stride]
    m = (d > 1e-4) & (d < max_depth)
    return pixel_depth_to_cam(np.stack([u[m], v[m]], 1), d[m], K)


def depth_to_base(depth_m, K, T_base_cam, stride: int = 1) -> np.ndarray:
    """Depth image -> points in BASE frame. T_base_cam: OpenCV camera pose in the base frame."""
    return cam_to_world_points(depth_to_cam_points(depth_m, K, stride), T_base_cam)


def sapien_cam_to_cv_world(camera) -> Tuple[np.ndarray, np.ndarray]:
    """From a sapien camera: (K, T_world_cam in OpenCV convention). Uses sapien's own extrinsic."""
    K = np.asarray(camera.get_intrinsic_matrix(), dtype=np.float64)
    ext = np.asarray(camera.get_extrinsic_matrix(), dtype=np.float64)  # world->cam, OpenCV (3x4)
    T_cw = np.eye(4)
    T_cw[:3, :4] = ext[:3, :4]
    return K, inv_T(T_cw)


# ---------------------------------------------------------------- sim-dependent: EE / TCP / fingertips by FK
def _entity(env, arm):
    return env.robot.left_entity if arm == "left" else env.robot.right_entity


_PM_CACHE = {}


def _pinocchio(env, arm):
    ent = _entity(env, arm)
    key = id(ent)
    if key not in _PM_CACHE or _PM_CACHE[key][0] is not ent:
        _PM_CACHE[key] = (ent, ent.create_pinocchio_model())
    return _PM_CACHE[key][1]


def _fk_link_pose_base(env, arm, link_name, qpos) -> np.ndarray:
    """Link pose in the robot BASE frame by pinocchio FK from full qpos (independent of sim link poses)."""
    ent = _entity(env, arm)
    pm = _pinocchio(env, arm)
    pm.compute_forward_kinematics(np.asarray(qpos, dtype=np.float64))
    names = [l.get_name() for l in ent.get_links()]
    p = pm.get_link_pose(names.index(link_name))
    return pose_to_mat(np.concatenate([p.p, p.q]))


def _ee_conversion(env, arm, tcp: bool):
    """RoboTwin Robot._trans_endpose: pose = link_pose * global_trans * delta, shifted along its x by `dis`."""
    r = env.robot
    gb = r.left_gripper_bias if arm == "left" else r.right_gripper_bias
    G = r.left_global_trans_matrix if arm == "left" else r.right_global_trans_matrix
    D = r.left_delta_matrix if arm == "left" else r.right_delta_matrix
    dis = gb if tcp else gb - 0.12
    return np.asarray(G) @ np.asarray(D), dis


def ee_pose_fk(env, arm: str, qpos=None, tcp: bool = False) -> np.ndarray:
    """EE (or TCP) pose [xyz,wxyz] in BASE frame from forward kinematics at `qpos` (default: current sim qpos).
    Reproduces RoboTwin get_*_ee_pose / get_*_tcp_pose (which are in WORLD) after world->base."""
    ent = _entity(env, arm)
    if qpos is None:
        qpos = ent.get_qpos()
    ee_joint = env.robot.left_ee if arm == "left" else env.robot.right_ee
    T = _fk_link_pose_base(env, arm, ee_joint.get_child_link().get_name(), qpos)
    # RoboTwin starts from the JOINT's global pose = child link pose * joint.pose_in_child. Using the child link
    # alone was off by exactly 180 deg (sim test 2026-11-24, A100 job 24492760); positions matched.
    pic = ee_joint.get_pose_in_child()
    T = T @ pose_to_mat(np.concatenate([pic.p, pic.q]))
    GD, dis = _ee_conversion(env, arm, tcp)
    out = np.eye(4)
    out[:3, :3] = T[:3, :3] @ GD
    out[:3, 3] = T[:3, 3] + out[:3, :3] @ np.array([dis, 0, 0])
    return mat_to_pose(out)


def ee_pose_sim(env, arm: str, tcp: bool = False) -> np.ndarray:
    """Same quantity as ee_pose_fk but read from RoboTwin (world) and moved to base. Ground truth for tests."""
    p = env.robot.get_left_tcp_pose() if (arm == "left" and tcp) else \
        env.robot.get_right_tcp_pose() if tcp else \
        env.robot.get_left_ee_pose() if arm == "left" else env.robot.get_right_ee_pose()
    return world_to_base_pose(np.asarray(p, dtype=np.float64), T_world_base(env, arm))


def finger_links(env, arm: str):
    """The two finger link objects of `arm` (base gripper joint child + mimic child)."""
    g = env.robot.left_gripper if arm == "left" else env.robot.right_gripper
    return [j[0].get_child_link() for j in g]


_TIP_CACHE = {}


def finger_tip_offsets(env, arm: str):
    """Per finger: (link_name, local offset of the fingertip point in the finger link frame).
    Tip = centroid of the collision-mesh vertices within 3 mm of the extreme along the gripper-forward axis
    (the link-frame direction of the EE x axis), computed from the finger's own collision shapes."""
    key = (id(env.robot), arm)
    if key in _TIP_CACHE:
        return _TIP_CACHE[key]
    GD, _ = _ee_conversion(env, arm, False)
    ee_link = (env.robot.left_ee if arm == "left" else env.robot.right_ee).get_child_link()
    R_ee_link = ee_link.get_pose().to_transformation_matrix()[:3, :3] @ GD  # world rot of EE frame
    res = []
    for fl in finger_links(env, arm):
        Rl = fl.get_pose().to_transformation_matrix()[:3, :3]
        fwd_local = Rl.T @ R_ee_link[:, 0]
        verts = []
        for sh in fl.get_collision_shapes():
            if hasattr(sh, "vertices"):
                V = np.asarray(sh.vertices) * np.asarray(sh.scale)
                lp = sh.get_local_pose()
                verts.append(V @ quat_to_mat(lp.q).T + lp.p)
        if not verts:
            res.append((fl.get_name(), np.zeros(3)))
            continue
        V = np.concatenate(verts)
        proj = V @ fwd_local
        tip = V[proj > proj.max() - 0.003].mean(0)
        res.append((fl.get_name(), tip))
    _TIP_CACHE[key] = res
    return res


def fingertips_fk(env, arm: str, qpos=None) -> np.ndarray:
    """(2,3) fingertip positions in BASE frame, finger order = gripper joint order (base finger, mimic finger)."""
    ent = _entity(env, arm)
    if qpos is None:
        qpos = ent.get_qpos()
    out = []
    for name, off in finger_tip_offsets(env, arm):
        T = _fk_link_pose_base(env, arm, name, qpos)
        out.append(T[:3, :3] @ off + T[:3, 3])
    return np.stack(out)
