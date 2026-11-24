"""Mock label episodes in the REAL format (contracts/episode_format.md: .npz + .json sidecar) so that the whole path
mock labels -> l3d.data.convert -> dataset -> train -> runtime is exercised without Track A's simulator.

Fake kinematics: arm joints q[0:3]=2*ee_pos, q[3:6]=-ee_pos (exact FK/IK), EE x axis = approach_dir. Wrist depth is
ray-cast from a camera at the EE reference pose against a table plane (z=0) and a box at the contact point, so the
point cloud carries real geometry (object position relative to the gripper). Every 3rd episode (i % 3 == 2) is
dual-arm with simultaneous, unequal-length event sequences on the two arms."""
from __future__ import annotations
import json, os
import numpy as np
from l3d import frames as F
from l3d.events import ContactEvent

HOME = np.array([[-0.3, 0.2, 0.3], [0.3, 0.2, 0.3]])
OPEN, CLOSED = 1.0, 0.1
H, W = 60, 80
FOV = np.deg2rad(37.0)
K_WRIST = np.array([[0.5 * H / np.tan(FOV / 2), 0, W / 2], [0, 0.5 * H / np.tan(FOV / 2), H / 2], [0, 0, 1.0]])
STEPS = 10  # frames per waypoint


def _qpos(pos, grip):
    q = np.zeros(14)
    for a in range(2):
        q[7 * a:7 * a + 3] = 2 * pos[a]; q[7 * a + 3:7 * a + 6] = -pos[a]; q[7 * a + 6] = grip[a]
    return q


def _rot(d):
    x = d / np.linalg.norm(d)
    y = np.cross([0, 0, 1.0], x); y /= np.linalg.norm(y)
    return np.stack([x, y, np.cross(x, y)], 1)


def render_depth(cam2base, box_c, half=0.03):
    """Depth (mm, uint16) of the plane z=0 + axis-aligned box; same pixel convention as frames.depth_to_cam_points."""
    v, u = np.mgrid[0:H, 0:W]
    dc = np.stack([(u - K_WRIST[0, 2]) / K_WRIST[0, 0], (v - K_WRIST[1, 2]) / K_WRIST[1, 1], np.ones_like(u, float)], -1).reshape(-1, 3)
    R, o = cam2base[:3, :3], cam2base[:3, 3]
    d = dc @ R.T
    t = np.full(len(d), np.inf)
    m = d[:, 2] < -1e-6
    t[m] = -o[2] / d[m, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (box_c - half - o) / d, (box_c + half - o) / d
    tn, tf = np.minimum(t1, t2).max(1), np.maximum(t1, t2).min(1)
    hit = (tn <= tf) & (tf > 0)
    t = np.where(hit & (tn > 0) & (tn < t), tn, t)
    t = np.where((t > 0) & (t < 1.5), t, 0.0)
    return np.clip(t * 1000, 0, 65535).astype(np.uint16).reshape(H, W)


def _program(rng, arm, kinds):
    """Waypoint list [(tcp_pos, grip)] and event specs for one arm."""
    s = 1 if arm else -1
    c = np.array([0.15 * s, 0.0, 0.0]) + rng.uniform([-0.1, 0.1, 0.0], [0.1, 0.3, 0.15])
    d = rng.normal(size=3); d[2] = -abs(d[2]) - 0.5; d /= np.linalg.norm(d)
    tgt = c + rng.uniform([-0.15, -0.1, 0.0], [0.15, 0.1, 0.1])
    ax = np.cross(d, rng.normal(size=3)); ax /= np.linalg.norm(ax)
    two = bool(rng.integers(2))
    up = np.array([0, 0, 0.05])
    wps, specs = [], []
    for sk in kinds:
        j0 = len(wps)
        if sk == "grasp":
            wps += [(c - 0.08 * d, OPEN), (c, OPEN), (c, CLOSED), (c + up, CLOSED)]; dw = 2
            pts = [c - 0.015 * ax, c + 0.015 * ax] if two else [c]
            ev = ContactEvent("grasp", ["left", "right"][arm], [list(map(float, p)) for p in pts], list(map(float, d)),
                              dict(closing_axis=two, approach_dir=True, target_point=False, waypoints=False))
        elif sk in ("place", "move"):
            wps += [(tgt, CLOSED), (tgt, OPEN if sk == "place" else CLOSED), (tgt - 0.05 * d, OPEN if sk == "place" else CLOSED)]; dw = 1
            ev = ContactEvent(sk, ["left", "right"][arm], [list(map(float, c))], list(map(float, d)),
                              dict(closing_axis=False, approach_dir=True, target_point=True, waypoints=False), list(map(float, tgt)))
        else:  # press
            wps += [(c - 0.08 * d, CLOSED), (c + 0.01 * d, CLOSED), (c - 0.05 * d, CLOSED)]; dw = 1
            ev = ContactEvent("press", ["left", "right"][arm], [list(map(float, c))], list(map(float, d)),
                              dict(closing_axis=False, approach_dir=True, target_point=True, waypoints=False), list(map(float, c + 0.01 * d)))
        specs.append(dict(ev=ev.validate(), j0=j0, j1=len(wps), dw=j0 + dw))
    return wps, specs, _rot(d), c


def make_episode(rng, dual=False, seed=0):
    """-> (arrays dict, sidecar dict) in the real label format."""
    if dual:
        progs = [_program(rng, 0, ["grasp", "place"]), _program(rng, 1, ["press"])]
    else:
        arm = int(rng.integers(2))
        kinds = ["grasp", "place"] if rng.random() < 0.7 else (["press"] if rng.random() < 0.7 else ["grasp", "move"])
        progs = [None, None]; progs[arm] = _program(rng, arm, kinds)
    nw = max(len(p[0]) for p in progs if p)
    T = 1 + nw * STEPS
    pos = np.tile(HOME[:, None], (1, T, 1)); grip = np.full((2, T), OPEN)
    R_ee = [np.eye(3), np.eye(3)]; box = [HOME[0] * 0, HOME[1] * 0]
    events, info = [], []
    ei = -np.ones((T, 2), np.int16); ed = np.zeros((T, 2), np.int8)
    for a, p in enumerate(progs):
        if not p:
            continue
        wps, specs, R, c = p
        R_ee[a], box[a] = R, c
        cur_p, cur_g = HOME[a] + 0.12 * R[:, 0], OPEN  # tcp
        tcp = [cur_p]; gr = [cur_g]
        for w, g in wps:
            for k in range(1, STEPS + 1):
                s = k / STEPS; s = s * s * (3 - 2 * s)
                tcp.append(cur_p + s * (w - cur_p)); gr.append(cur_g + s * (g - cur_g))
            cur_p, cur_g = w, g
        tcp = np.array(tcp); gr = np.array(gr)
        tcp = np.concatenate([tcp, np.repeat(tcp[-1:], T - len(tcp), 0)]); gr = np.concatenate([gr, np.repeat(gr[-1:], T - len(gr))])
        pos[a] = tcp - 0.12 * R[:, 0]; grip[a] = gr
        for si, sp in enumerate(specs):
            start = sp["j0"] * STEPS if si else 0
            done = (sp["dw"] + 1) * STEPS
            end = sp["j1"] * STEPS if si + 1 < len(specs) else len(wps) * STEPS + 1
            sp["ev"].meta = dict(task="mock_task", seed=int(seed), source="oracle", object="mock_box", start=start, done=done, end=end)
            info.append(dict(arm=["left", "right"][a], skill=sp["ev"].skill, start=start, done=done, end=end, object="mock_box"))
            events.append(sp["ev"])
    order = np.argsort([i["start"] for i in info], kind="stable")
    events, info = [events[i] for i in order], [info[i] for i in order]
    for k, i in enumerate(info):
        a = 0 if i["arm"] == "left" else 1
        ei[i["start"]:i["end"], a] = k; ed[i["done"]:i["end"], a] = 1
    pos_t = np.transpose(pos, (1, 0, 2))  # [T,2,3] EE reference position
    grip_t = grip.T
    qpos = np.stack([_qpos(pos_t[t], grip_t[t]) for t in range(T)])
    quat = [F.mat_to_quat(R) for R in R_ee]
    ee = np.zeros((T, 2, 7)); tcp_pose = np.zeros((T, 2, 7))
    for a in range(2):
        ee[:, a, :3] = pos_t[:, a]; ee[:, a, 3:] = quat[a]
        tcp_pose[:, a, :3] = pos_t[:, a] + 0.12 * R_ee[a][:, 0]; tcp_pose[:, a, 3:] = quat[a]
    wd = np.zeros((T, 2, H, W), np.uint16); wc = np.tile(np.eye(4), (T, 2, 1, 1)); wa = -np.ones(T, np.int8)
    for t in range(T):
        for a in range(2):
            if ei[t, a] >= 0:
                C = np.eye(4)
                C[:3, :3] = np.stack([R_ee[a][:, 1], R_ee[a][:, 2], R_ee[a][:, 0]], 1); C[:3, 3] = pos_t[t, a]
                wc[t, a] = C; wd[t, a] = render_depth(C, box[a]); wa[t] = a
    arrs = dict(qpos=qpos, qpos_real=qpos.copy(), ee_pose=ee, tcp_pose=tcp_pose, gripper_width=grip_t.copy(),
                action_qpos=np.concatenate([qpos[1:], qpos[-1:]], 0), event_idx=ei, event_done=ed,
                wrist_depth=wd, wrist_arm=wa, wrist_cam2base=wc, intrinsic_wrist=K_WRIST)
    side = dict(format=1, task="mock_task", level="L0", seed=int(seed), config="demo_clean", embodiment="aloha-agilex",
                instances={"mock": [0]}, instance_level="L0", success=True, n_steps=int(T), ctrl_hz=250.0 / 15.0,
                events=[e.to_dict() for e in events], event_info=info)
    return arrs, side


def write_mock_labels(d, n=5, seed=0):
    """Mock label tree <d>/mock_task/L0/ep_<seed:07d>.{npz,json}; episode i is dual-arm when i % 3 == 2."""
    out = os.path.join(d, "mock_task", "L0"); os.makedirs(out, exist_ok=True)
    for i in range(n):
        arrs, side = make_episode(np.random.default_rng([seed, i]), dual=(i % 3 == 2), seed=1000 * seed + i)
        stem = os.path.join(out, f"ep_{side['seed']:07d}")
        np.savez_compressed(stem + ".npz", **arrs)
        json.dump(side, open(stem + ".json", "w"))
    return d


def write_mock_dataset(d, n=5, seed=0):
    """mock labels -> l3d.data.convert -> training cache. Returns the cache dir."""
    from l3d.data.convert import convert_all
    write_mock_labels(os.path.join(d, "labels"), n, seed)
    convert_all(os.path.join(d, "labels"), os.path.join(d, "cache"), log=lambda s: None)
    return os.path.join(d, "cache")
