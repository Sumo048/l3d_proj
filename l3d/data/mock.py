"""Synthetic episodes in the provisional format: straight-line reach-to-contact per event.
Fake kinematics: arm joints q[0:3]=2*ee_pos, q[3:6]=-ee_pos (so FK/IK are exact), EE rotation fixed."""
from __future__ import annotations
import os
import numpy as np
from l3d.events import ContactEvent
from l3d.data.format import Episode, save_episode
from l3d.policy.tokens import mat_to_rot6d

HOME = np.array([[-0.3, 0.2, 0.3], [0.3, 0.2, 0.3]])
R0 = np.eye(3)


def fk_pose(pos):
    return np.concatenate([pos, mat_to_rot6d(R0)])


def qpos_from(pos, grip):
    q = np.zeros(14)
    for a in range(2):
        q[7 * a:7 * a + 3] = 2 * pos[a]; q[7 * a + 3:7 * a + 6] = -pos[a]; q[7 * a + 6] = grip[a]
    return q


def make_episode(rng, n_pts=256, steps_per_seg=(14, 14)) -> Episode:
    arm = int(rng.integers(2))
    c = np.array([0.15 * (1 if arm else -1), 0.0, 0.0]) + rng.uniform([-0.1, 0.1, 0.0], [0.1, 0.3, 0.15])
    d = rng.normal(size=3); d[2] = -abs(d[2]) - 0.5; d /= np.linalg.norm(d)
    tgt = c + rng.uniform([-0.15, -0.1, 0.0], [0.15, 0.1, 0.1])
    two = bool(rng.integers(2))
    ax = np.cross(d, rng.normal(size=3)); ax /= np.linalg.norm(ax)
    pts = [c - 0.015 * ax, c + 0.015 * ax] if two else [c]
    names = ["grasp", "place"] if rng.random() < 0.7 else ["press"]
    evs = []
    for sk in names:
        mk = dict(closing_axis=two and sk == "grasp", approach_dir=True, target_point=sk != "grasp", waypoints=False)
        evs.append(ContactEvent(sk, "right" if arm else "left", [list(map(float, p)) for p in (pts if sk == "grasp" else [c])],
                                list(map(float, d)), mk, list(map(float, tgt)) if sk != "grasp" else None).validate())
    pos = HOME.copy(); grip = np.array([0.08, 0.08])
    way = []  # (target pos of acting arm, target grip)
    for sk in names:
        if sk == "grasp":
            way += [(c - 0.08 * d, 0.08), (c, 0.08), (c, 0.02)]
        elif sk == "place":
            way += [(tgt, 0.02), (tgt, 0.08)]
        else:
            way += [(c - 0.08 * d, 0.02), (c + 0.01 * d, 0.02)]
    Q, E, G, bounds, cur_seg = [], [], [], [0], 0
    wp_per_ev = [3 if sk == "grasp" else 2 for sk in names]
    ends = np.cumsum(wp_per_ev)
    for wi, (wp, g) in enumerate(way):
        p0, g0 = pos[arm].copy(), grip[arm]
        n = int(steps_per_seg[0])
        for k in range(1, n + 1):
            s = k / n; s = s * s * (3 - 2 * s)
            pos[arm] = p0 + s * (wp - p0); grip[arm] = g0 + s * (g - g0)
            Q.append(qpos_from(pos, grip)); E.append(np.stack([fk_pose(pos[0]), fk_pose(pos[1])])); G.append(grip.copy())
        if (wi + 1) in ends:
            bounds.append(len(Q))
    Q, E, G = map(np.array, (Q, E, G))
    A = np.concatenate([Q[1:], Q[-1:]], 0)  # action = next qpos
    Q0 = np.concatenate([qpos_from(HOME, [0.08, 0.08])[None], Q[:-1]], 0)
    E0 = np.concatenate([np.stack([fk_pose(HOME[0]), fk_pose(HOME[1])])[None], E[:-1]], 0)
    G0 = np.concatenate([np.array([[0.08, 0.08]]), G[:-1]], 0)  # obs at step t = state before applying a_t
    A = Q
    P = rng.normal(size=(len(Q), n_pts, 3)) * 0.03 + np.array([0, 0, 0.08])
    return Episode(Q0, E0, G0, A, evs, np.array(bounds), P.astype(np.float16))


def write_mock_dataset(d, n=5, seed=0, **kw):
    os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(seed)
    for i in range(n):
        save_episode(os.path.join(d, f"ep_{i:04d}.npz"), make_episode(rng, **kw))
    return d
