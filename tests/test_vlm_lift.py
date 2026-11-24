import numpy as np

from l3d.vlm import lift


def _cam():
    K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
    # camera 1 m above the origin looking straight down (OpenCV: z forward = world -z, x right = world +x, y down = world -y)
    R = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1.0]])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [0, 0, 1.0]
    return K, T


def test_roundtrip_pinhole():
    K, T = _cam()
    world_pt = np.array([0.10, -0.05, 0.02])
    pc = np.linalg.inv(T) @ np.append(world_pt, 1)
    u, v = K[0, 0] * pc[0] / pc[2] + K[0, 2], K[1, 1] * pc[1] / pc[2] + K[1, 2]
    depth = np.full((480, 640), pc[2], np.float32)
    W2B = np.eye(4)
    W2B[:3, 3] = [-0.3, 0.0, 0.0]
    out = lift.lift_pixel(depth, K, T, W2B, u, v)
    assert np.allclose(out, world_pt + [-0.3, 0, 0], atol=1e-4)


def test_noise_and_invalid():
    d = np.full((50, 50), 1.0, np.float32)
    d[20:30, 20:30] = np.nan
    assert np.isnan(lift.window_depth(d, 25, 25, win=2))
    assert abs(lift.window_depth(d, 5, 5, win=3, noise_std=0.01, rng=np.random.default_rng(0)) - 1.0) < 0.02


def test_normal_of_tilted_plane():
    K, T = _cam()
    H, W = 480, 640
    uu, vv = np.meshgrid(np.arange(W), np.arange(H))
    depth = (1.0 + 0.2 * (uu - 320) / 500.0).astype(np.float32)  # plane z = 1 + 0.2 x
    n = lift.surface_normal_cam(depth, K, 320, 240)
    expect = np.array([0.2, 0, -1.0])
    expect /= np.linalg.norm(expect)
    assert np.allclose(n, expect, atol=0.02) or np.allclose(n, -expect * np.sign(n[2]), atol=0.02)


def test_approach_dirs_unit_and_down():
    K, T = _cam()
    for o in lift.APPROACH_OPTIONS:
        d = lift.approach_dir_world(o, T, np.array([0, 0, -1.0]))
        assert abs(np.linalg.norm(d) - 1) < 1e-6
    assert np.allclose(lift.approach_dir_world("from_above", T), [0, 0, -1])
    assert np.allclose(lift.approach_dir_world("from_image_left", T)[:2], [1, 0], atol=1e-6)
