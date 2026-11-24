"""THE observation builder: sim/recorded quantities -> the dict Track B's runtime consumes.

    obs = {"qpos": [14], "ee_pose": [2,9] (pos + 6D rot, BASE frame), "gripper": [2], "pcd": [N,3] (optional)}

Used by BOTH (a) eval (`live_obs`, reads the running sim) and (b) training-data conversion
(`episode_obs`, reads track A's label npz, contracts/episode_format.md), so train-time and eval-time
observations come from the same functions below. The live path reuses track A's own recorder code
(`Recorder.capture` for proprio, `Recorder._wrist_depth` for depth) through a shim object, so the sim
is read exactly the way the labels were recorded; nothing is re-implemented.

Definitions
* qpos: RoboTwin joint-action vector [left 6, left grip, right 6, right grip] (drive targets), as recorded.
* ee_pose: per arm gripper-reference pose (x forward, 0.12 m behind fingertip centre) in the BASE frame
  (frames.world_to_base_pose of get_*_ee_pose), converted to pos + 6D rotation (first two columns of R,
  l3d.policy.tokens.mat_to_rot6d).
* gripper: normalized opening 0..1 per arm (get_*_gripper_val).
* pcd: acting arm's wrist depth, back-projected (frames.depth_to_base), kept within `radius` (0.15 m) of the
  fingertip centre (TCP), expressed in the gripper frame = TCP origin with the EE-reference axes.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Dict, Optional

import numpy as np

from l3d import frames as F

ARMS = ("left", "right")


def ee7_to_ee9(ee7) -> np.ndarray:
    """[..., 7] (xyz, wxyz) -> [..., 9] (xyz, first two rotation-matrix columns)."""
    ee7 = np.asarray(ee7, np.float64)
    flat = ee7.reshape(-1, 7)
    out = np.empty((len(flat), 9))
    for i, p in enumerate(flat):
        R = F.quat_to_mat(p[3:])
        out[i] = np.concatenate([p[:3], R[:, 0], R[:, 1]])
    return out.reshape(ee7.shape[:-1] + (9,))


def wrist_pcd(depth_mm, K, cam2base, tcp7, ee7, radius: float = 0.15, stride: int = 1) -> np.ndarray:
    """Wrist depth (uint16 mm, 0 invalid) -> points within `radius` of the TCP, in the gripper frame [N,3]."""
    depth_m = np.asarray(depth_mm, np.float64) / 1000.0
    pts = F.depth_to_base(depth_m, np.asarray(K, np.float64), np.asarray(cam2base, np.float64), stride)
    tcp = np.asarray(tcp7, np.float64)
    keep = np.linalg.norm(pts - tcp[:3], axis=1) <= radius
    R = F.quat_to_mat(np.asarray(ee7, np.float64)[3:])
    return ((pts[keep] - tcp[:3]) @ R).astype(np.float32)  # R^T (p - t)


def make_obs(qpos14, ee7_both, grip2, pcd: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    obs = {"qpos": np.asarray(qpos14, np.float32).reshape(14),
           "ee_pose": ee7_to_ee9(np.asarray(ee7_both, np.float64).reshape(2, 7)).astype(np.float32),
           "gripper": np.asarray(grip2, np.float32).reshape(2)}
    if pcd is not None:
        obs["pcd"] = np.asarray(pcd, np.float32)
    return obs


# ------------------------------------------------------------------ training side (track A npz)
def episode_obs(ep: Dict[str, np.ndarray], t: int, with_pcd: bool = True, radius: float = 0.15) -> Dict[str, np.ndarray]:
    """Observation at frame t of a label episode (dict of arrays / loaded npz) = what live_obs would return."""
    pcd = None
    if with_pcd and "wrist_depth" in ep:
        a = int(ep["wrist_arm"][t])
        if a >= 0:
            pcd = wrist_pcd(ep["wrist_depth"][t, a], ep["intrinsic_wrist"], ep["wrist_cam2base"][t, a],
                            ep["tcp_pose"][t, a], ep["ee_pose"][t, a], radius)
    return make_obs(ep["qpos"][t], ep["ee_pose"][t], ep["gripper_width"][t], pcd)


# ------------------------------------------------------------------ eval side (live sim)
def live_obs(env, arm: str, with_pcd: bool) -> Dict[str, np.ndarray]:
    """Observation from the running sim. Proprio via track A's Recorder.capture (same code as the labels),
    wrist depth of `arm` via Recorder._wrist_depth."""
    from l3d.labels.recorder import Recorder
    shim = SimpleNamespace(env=env, frames=[], active_arms=[], cfg={}, depth=False, objects=[])
    Recorder.capture(shim, force=True)
    fr = shim.frames[-1]
    W = F.T_world_base(env)
    ee7 = np.stack([F.world_to_base_pose(p, W) for p in fr["ee_w"]])
    pcd = None
    if with_pcd:
        shim.active_arms = [arm]
        d_mm, K, T_wc = Recorder._wrist_depth(shim)[arm]
        tcp7 = F.world_to_base_pose(fr["tcp_w"][ARMS.index(arm)], W)
        pcd = wrist_pcd(d_mm, K, F.inv_T(W) @ T_wc, tcp7, ee7[ARMS.index(arm)])
    return make_obs(fr["qpos"], ee7, fr["grip"], pcd)


# ------------------------------------------------------------------ point-cloud sampling (train cache + runtime)
def sample_pcd(points, n: int = 256, rng: Optional[np.random.Generator] = None):
    """Fixed-size cloud for the policy. Returns (pts [n,3] float32, valid bool).
    More than n points: subsample without replacement. Fewer: keep all and pad by repetition.
    Empty/None: zeros and valid=False. Used identically by data conversion and the runtime."""
    if points is None or len(points) == 0:
        return np.zeros((n, 3), np.float32), False
    rng = rng if rng is not None else np.random.default_rng()
    pts = np.asarray(points, np.float32).reshape(-1, 3)
    m = len(pts)
    idx = rng.choice(m, n, replace=False) if m >= n else np.concatenate([np.arange(m), rng.choice(m, n - m, replace=True)])
    return pts[idx], True
