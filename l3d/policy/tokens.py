"""Event tokenizer. LEAKAGE RULE: reads ONLY the whitelisted ContactEvent attributes below
(never meta, never task/object identity). tests/test_policy.py enforces this."""
from __future__ import annotations
import numpy as np

ALLOWED_EVENT_ATTRS = frozenset({"skill", "arm", "contact_points", "approach_dir", "target_point", "waypoints", "mask"})
SKILLS = ("grasp", "place", "press", "move")
ARMS = ("left", "right")
TOKEN_DIM = 6 + 1 + 14 + 3 + 6 + 6 + 28 + 4  # 68


def rot6d_to_mat(r6):
    a, b = np.asarray(r6[:3], np.float64), np.asarray(r6[3:6], np.float64)
    a = a / (np.linalg.norm(a) + 1e-9)
    b = b - a * (a @ b)
    b = b / (np.linalg.norm(b) + 1e-9)
    return np.stack([a, b, np.cross(a, b)], axis=1)  # columns


def mat_to_rot6d(R):
    return np.concatenate([R[:, 0], R[:, 1]])


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def rand_rotate_within(d, max_deg, rng):
    """Rotate unit vector d by a random angle in [0,max_deg] about a random perpendicular axis."""
    ang = np.deg2rad(rng.uniform(0, max_deg))
    ax = _unit(np.cross(d, rng.normal(size=3)))
    return d * np.cos(ang) + np.cross(ax, d) * np.sin(ang)  # ax _|_ d so the third term vanishes


def read_event(ev):
    """The ONLY place event attributes are read."""
    return dict(
        skill=ev.skill, arm=ev.arm,
        contact_points=[np.asarray(p, np.float64) for p in ev.contact_points],
        approach_dir=np.asarray(ev.approach_dir, np.float64),
        target_point=None if ev.target_point is None else np.asarray(ev.target_point, np.float64),
        waypoints=[np.asarray(w, np.float64) for w in ev.waypoints],
        mask=dict(ev.mask),
    )


def build_token(ev, ee_pose, aug=None, rng=None):
    """ev: ContactEvent or None (-> zero token). ee_pose: [2,9] (pos + 6D rot) for both arms.
    aug: dict(jitter=True, dir_deg=10, drop_p=0.2) or None. Returns float32 [TOKEN_DIM]."""
    t = np.zeros(TOKEN_DIM, np.float32)
    if ev is None:
        return t
    f = read_event(ev)
    m = dict(f["mask"])
    pts, tgt, wps, adir = f["contact_points"], f["target_point"], f["waypoints"], f["approach_dir"]
    if aug:
        rng = rng or np.random.default_rng()
        if aug.get("jitter", True):
            s = rng.uniform(0, 0.01)
            pts = [p + rng.normal(0, s, 3) for p in pts]
            tgt = None if tgt is None else tgt + rng.normal(0, s, 3)
            wps = [w + rng.normal(0, s, 3) for w in wps]
        if aug.get("dir_deg", 10) > 0 and m["approach_dir"]:
            adir = rand_rotate_within(_unit(adir), aug.get("dir_deg", 10), rng)
        dp = aug.get("drop_p", 0.0)
        for k in ("closing_axis", "approach_dir", "target_point", "waypoints"):
            if m[k] and rng.random() < dp:
                m[k] = False
    ai = ARMS.index(f["arm"])
    pos, R = np.asarray(ee_pose[ai][:3], np.float64), rot6d_to_mat(ee_pose[ai][3:9])
    rel = lambda p: R.T @ (p - pos)
    t[SKILLS.index(f["skill"])] = 1
    t[4 + ai] = 1
    t[6] = 1
    i = 7
    use2 = m["closing_axis"] and len(pts) == 2
    slots = pts[:2] if use2 else [np.mean(pts, axis=0)]
    for s, p in enumerate(slots):
        o = i + s * 7
        t[o] = 1; t[o + 1:o + 4] = p; t[o + 4:o + 7] = rel(p)
    i += 14
    if use2:
        t[i:i + 3] = _unit(pts[1] - pts[0])
    i += 3
    if m["approach_dir"]:
        t[i:i + 3] = adir; t[i + 3:i + 6] = R.T @ adir
    i += 6
    if m["target_point"] and tgt is not None:
        t[i:i + 3] = tgt; t[i + 3:i + 6] = rel(tgt)
    i += 6
    if m["waypoints"]:
        for s, w in enumerate(wps[:4]):
            o = i + s * 7
            t[o] = 1; t[o + 1:o + 4] = w; t[o + 4:o + 7] = rel(w)
    i += 28
    t[i:i + 4] = [float(m[k]) for k in ("closing_axis", "approach_dir", "target_point", "waypoints")]
    return t
