"""2D pixel + depth -> 3D (camera -> world -> arm base). Track D.

Conventions follow contracts/first_frame_format.md: OpenCV camera (x right, y down, z forward),
cam_to_world 4x4, world_to_base[arm] 4x4, depth = z-depth in metres.
NOTE: l3d/frames.py (track A) is the single owner of transforms. If it exists and exposes
`pixel_to_cam` / `transform_points`, switch the two helpers below to it; until then these are
the minimal pinhole equations, unit-tested in tests/test_vlm_lift.py.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from l3d import frames as F


def window_depth(depth: np.ndarray, u: float, v: float, win: int = 5,
                 noise_std: float = 0.0, rng: Optional[np.random.Generator] = None) -> float:
    """Median valid depth in a (2*win+1)^2 window around pixel (u,v). Optional gaussian depth noise
    (std in metres, added per pixel before the median). Returns nan if no valid pixel."""
    H, W = depth.shape
    ui, vi = int(round(u)), int(round(v))
    u0, u1, v0, v1 = max(ui - win, 0), min(ui + win + 1, W), max(vi - win, 0), min(vi + win + 1, H)
    patch = depth[v0:v1, u0:u1].astype(np.float64)
    patch = patch[np.isfinite(patch) & (patch > 1e-3)]
    if patch.size == 0:
        return float("nan")
    if noise_std > 0:
        rng = rng or np.random.default_rng(0)
        patch = patch + rng.normal(0, noise_std, patch.shape)
    return float(np.median(patch))


def pixel_to_cam(u: float, v: float, z: float, K: np.ndarray) -> np.ndarray:
    return np.array([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z])


def transform_points(T: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    return (T[:3, :3] @ p.T).T + T[:3, 3] if p.ndim == 2 else T[:3, :3] @ p + T[:3, 3]


def lift_pixel(depth, K, cam_to_world, world_to_base, u, v, win=5, noise_std=0.0, rng=None):
    """-> 3D point in arm base frame (list of 3 floats) or None if depth invalid."""
    z = window_depth(depth, u, v, win, noise_std, rng)
    if not np.isfinite(z):
        return None
    # Orchestrator 2026-11-24: route through l3d.frames (single owner of transforms).
    # world_to_base here is T_base_world; frames takes T_wb = base pose in world = its inverse.
    T_wb = F.inv_T(np.asarray(world_to_base, np.float64))
    pb = F.pixel_depth_to_base([u, v], z, np.asarray(K, np.float64), np.asarray(cam_to_world, np.float64), T_wb)
    return np.asarray(pb).reshape(3).tolist()


def surface_normal_cam(depth, K, u, v, win=6) -> Optional[np.ndarray]:
    """Unit normal (camera frame, facing the camera) of a plane fit to back-projected pixels around (u,v)."""
    H, W = depth.shape
    ui, vi = int(round(u)), int(round(v))
    pts = []
    for dv in range(-win, win + 1, 2):
        for du in range(-win, win + 1, 2):
            uu, vv = ui + du, vi + dv
            if 0 <= uu < W and 0 <= vv < H and np.isfinite(depth[vv, uu]) and depth[vv, uu] > 1e-3:
                pts.append(pixel_to_cam(uu, vv, float(depth[vv, uu]), np.asarray(K)))
    if len(pts) < 6:
        return None
    P = np.array(pts)
    # robust: drop points far (> 3 cm) from the median depth plane before fitting
    P = P[np.abs(P[:, 2] - np.median(P[:, 2])) < 0.03]
    if len(P) < 6:
        return None
    c = P.mean(0)
    n = np.linalg.svd(P - c)[2][-1]
    if n[2] > 0:  # make it face the camera (-z)
        n = -n
    return n / np.linalg.norm(n)


# ---- canonical approach directions, defined in terms of the IMAGE so a VLM can choose them ----
APPROACH_OPTIONS = ("from_above", "from_image_left", "from_image_right", "from_camera_side", "from_far_side",
                    "surface_normal")


def _horizontal_unit(v_world: np.ndarray) -> np.ndarray:
    h = np.array([v_world[0], v_world[1], 0.0])
    n = np.linalg.norm(h)
    return h / n if n > 1e-6 else np.array([1.0, 0, 0])


def approach_dir_world(option: str, cam_to_world: np.ndarray, normal_cam: Optional[np.ndarray] = None) -> np.ndarray:
    """Unit TRAVEL direction of the gripper (world frame, +z up assumed) for a canonical option."""
    R = np.asarray(cam_to_world)[:3, :3]
    right = _horizontal_unit(R[:, 0])      # image-right, horizontal
    fwd = _horizontal_unit(R[:, 2])        # camera viewing direction, horizontal (away from camera)
    if option == "from_above":
        return np.array([0, 0, -1.0])
    if option == "from_image_left":        # gripper starts at image-left and travels toward image-right
        return right
    if option == "from_image_right":
        return -right
    if option == "from_camera_side":       # starts near the camera, travels away from it
        return fwd
    if option == "from_far_side":
        return -fwd
    if option == "surface_normal":
        if normal_cam is None:
            return np.array([0, 0, -1.0])
        return -(R @ normal_cam)           # travel into the surface
    raise ValueError(option)


def to_base_dir(d_world: np.ndarray, world_to_base: np.ndarray) -> list:
    T_wb = F.inv_T(np.asarray(world_to_base, np.float64))
    d = np.asarray(F.world_to_base_dirs(np.asarray(d_world, np.float64), T_wb)).reshape(3)
    return (d / np.linalg.norm(d)).tolist()


# ---- 2D-only lifting (arm "2d"): camera ray -> horizontal table plane, NO depth ----
DEFAULT_TABLE_Z = 0.74  # world height (m) of the table surface when meta has no "table_height"


def table_height(meta: dict) -> float:
    """World-frame table height: meta["table_height"] if present and finite, else DEFAULT_TABLE_Z."""
    h = meta.get("table_height")
    try:
        h = float(h)
    except (TypeError, ValueError):
        return DEFAULT_TABLE_Z
    return h if np.isfinite(h) else DEFAULT_TABLE_Z


def ray_table_world(K, cam_to_world, u: float, v: float, z_table: float) -> Optional[np.ndarray]:
    """World point where the camera ray through pixel (u,v) meets the plane z = z_table, or None if the ray is
    parallel to / points away from the plane. Ray maths through l3d.frames (pixel at unit depth -> world)."""
    T = np.asarray(cam_to_world, np.float64)
    origin = T[:3, 3]
    p1 = F.pixel_depth_to_world([u, v], 1.0, np.asarray(K, np.float64), T).reshape(3)  # a point on the ray
    d = p1 - origin
    if abs(d[2]) < 1e-9:
        return None
    t = (z_table - origin[2]) / d[2]
    if t <= 0:
        return None
    return origin + t * d


def lift_pixel_table(K, cam_to_world, world_to_base, u, v, z_table: float = DEFAULT_TABLE_Z):
    """-> 3D point in the arm base frame (list of 3 floats) on the table plane, or None."""
    pw = ray_table_world(K, cam_to_world, u, v, z_table)
    if pw is None:
        return None
    T_wb = F.inv_T(np.asarray(world_to_base, np.float64))
    return np.asarray(F.world_to_base_points(pw, T_wb)).reshape(3).tolist()
