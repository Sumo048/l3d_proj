"""Executors for contact-event plans: P (open-loop planner), L (learned), H (hybrid). Track C.

Interface (all executors; one eval loop in rollout.py):
    ex.reset(env, plan)      plan = List[ContactEvent] (already meta-stripped, base frame)
    ex.step(obs) -> None | np.ndarray[T, D]
                             None  : the executor already acted on the sim itself (P: one planned segment)
                             array : action chunk (RoboTwin qpos action space, one row per env.take_action)
    ex.done  (property)      True when the plan is finished or the executor gave up
    ex.error (property)      None or short string ("plan_fail:<segment>") when it gave up
    ex.needs_obs / ex.obs_flags   whether rollout must call env.get_obs() (and with which data_type flags)

P executes through RoboTwin's own planner/manipulation API (env.move with Action tuples), exactly
like the scripted experts. It reads only the mask-valid ContactEvent fields (never meta).
All base<->world conversions go through l3d.frames (Track A).
"""
from __future__ import annotations

import math
from typing import Iterator, List, Optional, Tuple

import os

import numpy as np

from l3d.events import ContactEvent

# --------------------------------------------------------------------------------------
# frames adapter: ONLY place where base<->world conversion is requested (l3d.frames, track A)
# --------------------------------------------------------------------------------------


class FrameAdapter:
    """Base -> world for one episode, via l3d.frames (track A). One shared base for both arms (aloha)."""

    def __init__(self, env):
        from l3d import frames
        self.F, self.T = frames, frames.T_world_base(env)

    def pt(self, arm: str, p_base) -> np.ndarray:
        return np.asarray(self.F.base_to_world_points(np.asarray(p_base, float), self.T), float)

    def vec(self, arm: str, v_base) -> np.ndarray:
        return np.asarray(self.F.base_to_world_dirs(np.asarray(v_base, float), self.T), float)


# --------------------------------------------------------------------------------------
# base class
# --------------------------------------------------------------------------------------


class Executor:
    name = "base"
    needs_obs = False
    obs_flags: dict = {}
    needs_render = False

    def reset(self, env, plan: List[ContactEvent]) -> None:
        raise NotImplementedError

    def step(self, obs=None) -> Optional[np.ndarray]:
        raise NotImplementedError

    @property
    def done(self) -> bool:
        raise NotImplementedError

    @property
    def error(self) -> Optional[str]:
        return None


# --------------------------------------------------------------------------------------
# P: open-loop planner executor
# --------------------------------------------------------------------------------------

def _unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def press_tcp_goal(contact_w, target_w, tcp_at_contact_w=None) -> np.ndarray:
    """press target_point = where the pressed surface ends up (contact + stroke displacement). The TCP goal is the
    TCP pose at first contact moved by that displacement: tcp_at_contact + (target - contact). If the TCP-at-contact
    is not known, it is the contact point itself (fingertip touching the surface)."""
    c = np.asarray(contact_w, float)
    t = c if tcp_at_contact_w is None else np.asarray(tcp_at_contact_w, float)
    return t + (np.asarray(target_w, float) - c)


def _rot_from_axes(a_w: np.ndarray, c_w: Optional[np.ndarray], close_idx: int, roll: float) -> np.ndarray:
    """Rotation matrix whose x axis = approach a_w and whose local axis `close_idx` (1=y, 2=z) is the
    closing axis. If c_w is None the closing axis is rotated by `roll` about a_w starting from an
    arbitrary perpendicular."""
    a = _unit(a_w)
    if c_w is None:
        ref = np.array([0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        c0 = _unit(np.cross(a, ref))
        c = math.cos(roll) * c0 + math.sin(roll) * np.cross(a, c0)
    else:
        c = c_w - a * float(np.dot(c_w, a))
        if np.linalg.norm(c) < 1e-6:  # closing axis parallel to approach: ignore it
            return _rot_from_axes(a_w, None, close_idx, roll)
        c = _unit(c)
    if close_idx == 1:
        y = c
        z = np.cross(a, y)
        return np.stack([a, y, z], axis=1)
    z = c
    y = np.cross(z, a)
    return np.stack([a, y, z], axis=1)


def _axis_rot(axis, deg: float) -> np.ndarray:
    """Rotation matrix about unit `axis` by `deg` degrees (Rodrigues)."""
    k = _unit(axis)
    t = math.radians(deg)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K


TILTS_DEG = (15.0, -15.0, 30.0, -30.0)
HOVER_OFFSETS = (0.03, 0.0)
HOVER_YAWS_DEG = (15.0, -15.0, 30.0, -30.0)


class PlannerExecutor(Executor):
    """P: plan to a pre-contact pose `back` metres behind the contact along approach_dir (gripper
    x axis = approach, finger-closing axis from the two contact points when masked in, else the
    feasible roll nearest RoboTwin's preferred grasp direction), straight-line in, actuate the
    gripper, then carry/lift to target_point. Not trained."""
    name = "P"
    needs_obs = False
    needs_render = False

    def __init__(self, back: float = 0.07, lift: float = 0.08, retreat: float = 0.05, open_pos: float = 1.0,
                 n_roll: int = 12, tcp_to_ee: float = 0.12, press_tcp_offset: float = 0.043, robust: bool = False):
        # robust (A2, 2026-11-30): after the original candidates fail, also try approaches tilted about the closing
        # axis and a shorter pre-contact standoff (grasp/press), lower hovers and small yaws about the held point
        # (place/move), and an unconstrained / two-step lower. Each fallback used is logged in self.notes.
        self.robust = robust
        self.notes = []
        self.back, self.lift, self.retreat = back, lift, retreat
        self.press_tcp_offset = press_tcp_offset  # TCP-to-contact distance along approach when the fingers touch
        # 0.043 m measured from one press_stapler label (TCP 4.3 cm behind the contact at stroke end, 2026-11-25);
        # 0 would drive the fingertips ~4 cm into the object. Refine as the median over generated press labels.
        self.open_pos, self.n_roll, self.tcp_to_ee = open_pos, n_roll, tcp_to_ee
        self._err = None
        self._finished = True

    # ---- interface ----
    def reset(self, env, plan):
        self.env, self.plan = env, plan
        if os.environ.get("L3D_P_DEBUG"):
            print(f"[P] reset: {len(plan)} events: " + "; ".join(
                f"{e.skill}/{e.arm} n_cp={len(e.contact_points)} mask={e.mask}" for e in plan), flush=True)
        self.fr = FrameAdapter(env)
        self.notes = []
        self._err = None
        self._finished = False
        self.held = {}  # arm -> dict(quat, grasp_centre_w, grasp_pose_w)
        self._close_idx = {}
        self._gen = self._run_all()

    def step(self, obs=None):
        if self._finished:
            return None
        try:
            next(self._gen)
        except StopIteration:
            self._finished = True
        if self._err:
            self._finished = True
        return None

    @property
    def done(self):
        return self._finished

    @property
    def error(self):
        return self._err

    # ---- internals ----
    def _run_all(self) -> Iterator[None]:
        for k in range(len(self.plan)):
            yield from self.event_segments(k, "all")

    def _arm(self, ev):
        from envs.utils import ArmTag
        return ArmTag(ev.arm)

    def _do(self, ev, actions, label) -> bool:
        ok = self.env.move((self._arm(ev), actions))
        if os.environ.get("L3D_P_DEBUG"):
            print(f"[P] {label} {ev.skill}/{ev.arm} ok={ok} plan_success={self.env.plan_success}", flush=True)
        if not ok or not self.env.plan_success:
            self._err = f"plan_fail:{label}"
            return False
        return True

    def _act(self, ev, kind, **kw):
        from envs.utils import Action
        return Action(self._arm(ev), kind, **kw)

    def _tcp_pose_now(self, arm: str) -> np.ndarray:
        return np.asarray(self.env.get_arm_pose(arm), float)  # [x,y,z,qw,qx,qy,qz] world, "gripper pose" convention

    def _plan_ok(self, arm: str, pose) -> bool:
        f = self.env.robot.left_plan_path if arm == "left" else self.env.robot.right_plan_path
        try:
            return f(list(pose))["status"] == "Success"
        except Exception:
            return False

    def _closing_local_index(self, arm: str) -> int:
        """Which gripper-frame axis (1=y, 2=z) the fingers close along, measured from the two finger
        links in the sim (not assumed)."""
        if arm in self._close_idx:
            return self._close_idx[arm]
        import transforms3d as t3d
        grip = self.env.robot.left_gripper if arm == "left" else self.env.robot.right_gripper
        p = [np.asarray(j[0].child_link.get_pose().p, float) for j in grip[:2]]
        pose = self._tcp_pose_now(arm)
        R = t3d.quaternions.quat2mat(pose[3:])
        d = R.T @ (p[0] - p[1])
        idx = 1 if abs(d[1]) >= abs(d[2]) else 2
        self._close_idx[arm] = idx
        return idx

    def _choose_quat(self, ev, a_w: np.ndarray, c_w: Optional[np.ndarray], pre_pos: np.ndarray):
        """Pick a gripper orientation: closing axis fixed if given (two sign choices), else roll
        sweep; order by RoboTwin's preferred grasp direction; first one with a feasible pre-contact plan."""
        import transforms3d as t3d
        from envs._GLOBAL_CONFIGS import GRASP_DIRECTION_DIC
        from envs.utils.transforms import cal_quat_dis
        idx = self._closing_local_index(ev.arm)
        if c_w is not None:
            cands = [_rot_from_axes(a_w, c_w, idx, 0.0), _rot_from_axes(a_w, -c_w, idx, 0.0)]
        else:
            cands = [_rot_from_axes(a_w, None, idx, 2 * math.pi * i / self.n_roll) for i in range(self.n_roll)]
        pref = [GRASP_DIRECTION_DIC[self.env.robot.get_grasp_perfect_direction(ev.arm)],
                GRASP_DIRECTION_DIC["top_down_little_left" if ev.arm == "right" else "top_down_little_right"]]
        qs = [t3d.quaternions.mat2quat(R) for R in cands]
        order = sorted(range(len(qs)), key=lambda i: min(cal_quat_dis(qs[i], p) for p in pref))
        for i in order:
            if self._plan_ok(ev.arm, list(pre_pos) + list(qs[i])):
                return qs[i]
        return None

    def _contact_geometry(self, ev: ContactEvent):
        """World-frame contact centre, approach and (optional) closing axis, honouring the mask."""
        pts = [self.fr.pt(ev.arm, p) for p in ev.contact_points]
        centre = np.mean(pts, axis=0)
        a_w = _unit(self.fr.vec(ev.arm, ev.approach_dir)) if ev.mask.get("approach_dir") else None
        c_w = None
        if ev.mask.get("closing_axis") and len(pts) == 2 and np.linalg.norm(pts[0] - pts[1]) > 1e-4:
            c_w = _unit(pts[0] - pts[1])
        return centre, a_w, c_w

    def event_segments(self, k: int, part: str = "all") -> Iterator[None]:
        """Yield after each executed segment. part: 'all' | 'free' (free-space motion up to just before
        contact) | 'contact' (everything after). Used by H to hand over to L."""
        ev = self.plan[k]
        if ev.skill in ("grasp", "press"):
            yield from self._grasp_or_press(ev, k, part)
        elif ev.skill in ("place", "move"):
            yield from self._place_or_move(ev, k, part)

    # finger gap (m) ~= GAP_K * gripper_value + GAP_B, fitted on 1052 recorded frames (labels_smoke, 2026-11-25;
    # fingertips FK verified against sim links). Fully open ~= 9 cm.
    GAP_K, GAP_B, PREGRASP_MARGIN = 0.0863, 0.0041, 0.04

    def _pregrasp_open(self, ev) -> float:
        """Open only as wide as the spec's two finger contacts plus a margin; fully open without a closing axis.
        Fully open fingers knocked the cup over in place_empty_cup (A40 job 24484160: P 0/4 vs expert 3/4);
        the expert pre-closes to 0.6 there. Derived from the spec, not from the task name."""
        if not (ev.mask.get("closing_axis") and len(ev.contact_points) == 2):
            return self.open_pos
        gap = float(np.linalg.norm(np.subtract(ev.contact_points[0], ev.contact_points[1])))
        return float(np.clip((gap + self.PREGRASP_MARGIN - self.GAP_B) / self.GAP_K, 0.3, self.open_pos))

    def _grasp_or_press(self, ev, k, part):
        arm = ev.arm
        centre, a_w, c_w = self._contact_geometry(ev)
        if a_w is None:  # approach not given: default top-down for press, from the robot side otherwise
            a_w = np.array([0.0, 0.0, -1.0])
        pre_pos = centre - (self.tcp_to_ee + self.back) * a_w
        quat = self._choose_quat(ev, a_w, c_w, pre_pos)
        if quat is None and self.robust:
            # tilt the approach about the closing axis (the fingers still close along the same line), and/or
            # use a shorter standoff
            axis = c_w if c_w is not None else _unit(np.cross(a_w, [0.0, 0.0, 1.0]) if abs(a_w[2]) < 0.9
                                                     else np.cross(a_w, [1.0, 0.0, 0.0]))
            for back in (self.back, 0.04):
                for tilt in ((0.0,) if back != self.back else ()) + TILTS_DEG:
                    a_t = _unit(_axis_rot(axis, tilt) @ a_w)
                    pp = centre - (self.tcp_to_ee + back) * a_t
                    q = self._choose_quat(ev, a_t, c_w, pp)
                    if q is not None:
                        a_w, pre_pos, quat = a_t, pp, q
                        self.notes.append(f"grasp{k}:tilt{tilt:+.0f}:back{back:.2f}")
                        break
                if quat is not None:
                    break
        if quat is None:
            self._err = f"plan_fail:no_feasible_orientation:{k}"
            return
        pre = list(pre_pos) + list(quat)
        if part in ("all", "free"):
            if ev.skill == "grasp":
                if not self._do(ev, [self._act(ev, "open", target_gripper_pos=self._pregrasp_open(ev))], "open"):
                    return
                yield
            else:  # press: fingers closed (a poking finger pair), as the expert does
                if not self._do(ev, [self._act(ev, "close", target_gripper_pos=0.0)], "close_for_press"):
                    return
                yield
            if not self._do(ev, [self._act(ev, "move", target_pose=pre)], f"pre_contact:{k}"):
                return
            yield
        if part == "free":
            self.held[arm] = dict(quat=quat, centre_w=centre, k=k)
            return
        if ev.skill == "grasp":
            end = list(centre - self.tcp_to_ee * a_w) + list(quat)
            if not self._do(ev, [self._act(ev, "move", target_pose=end, constraint_pose=[1, 1, 1, 0, 0, 0])],
                            f"approach:{k}"):
                return
            yield
            if not self._do(ev, [self._act(ev, "close", target_gripper_pos=0.0)], "close"):
                return
            yield
            self.held[arm] = dict(quat=quat, centre_w=centre, k=k, tcp_close=self._tcp_world(arm)[:3].copy())
            # A's grasp segment = reach, close, lift: lift the held object straight up
            cur = self._tcp_pose_now(arm)
            up = list(cur[:3] + np.array([0, 0, self.lift])) + list(quat)
            if not self._do(ev, [self._act(ev, "move", target_pose=up)], f"lift:{k}"):
                return
            yield
        else:  # press: stroke to target_point if given, else to the contact centre
            # target_point = where the pressed surface ends up; TCP touches the surface `press_tcp_offset` m before
            # the contact point along the approach, then follows the surface by (target - contact)
            tgt = press_tcp_goal(centre, self.fr.pt(arm, ev.target_point), centre - self.press_tcp_offset * a_w) \
                if (ev.mask.get("target_point") and ev.target_point is not None) else centre
            end = list(tgt - self.tcp_to_ee * a_w) + list(quat)
            if not self._do(ev, [self._act(ev, "move", target_pose=end, constraint_pose=[1, 1, 1, 0, 0, 0])],
                            f"press:{k}"):
                return
            yield
            if not self._do(ev, [self._act(ev, "move", target_pose=pre)], f"release:{k}"):
                return
            yield

    def _tcp_world(self, arm):
        return np.asarray(self.env.robot.get_left_tcp_pose() if arm == "left" else self.env.robot.get_right_tcp_pose(),
                          float)

    def _place_or_move(self, ev, k, part):
        """Event contact_points = the held-object point (as of event start, i.e. after the grasp lift);
        target_point = where that point must end up. The object is rigid in the gripper, so the TCP moves by
        (target - object point)."""
        arm = ev.arm
        if not (ev.mask.get("target_point") and ev.target_point is not None):
            self._err = f"plan_fail:no_target:{k}"  # cannot place without a target (field-ablation case)
            return
        tgt = self.fr.pt(arm, ev.target_point)
        obj_pt = np.mean([self.fr.pt(arm, p) for p in ev.contact_points], axis=0)
        cur = self._tcp_world(arm)
        if self.robust and "tcp_close" in self.held.get(arm, {}):
            # spec point is at rest (grasp time); the object has moved with the TCP since the fingers closed
            obj_pt = obj_pt + (cur[:3] - self.held[arm]["tcp_close"])
            self.notes.append(f"place{k}:tracked")
        quat = cur[3:]
        goal_tcp = cur[:3] + (tgt - obj_pt)
        a_w = _unit(self.fr.vec(arm, ev.approach_dir)) if ev.mask.get("approach_dir") else np.array([0.0, 0, -1])
        if np.linalg.norm(a_w) < 0.5:
            a_w = np.array([0.0, 0, -1])
        z_up = np.array([0.0, 0, 1])
        ee = lambda tcp: list(np.asarray(tcp) - self.tcp_to_ee * _unit(_rot_x(quat))) + list(quat)  # noqa: E731
        hover = goal_tcp - 0.05 * a_w  # default (part == "contact" skips the hover search below)
        if part in ("all", "free"):
            for wi, wp in enumerate(ev.waypoints if ev.mask.get("waypoints") else []):
                w = self.fr.pt(arm, wp) - (obj_pt - cur[:3])
                if not self._do(ev, [self._act(ev, "move", target_pose=ee(w))], f"wp{wi}:{k}"):
                    return
                yield
            hover = goal_tcp - 0.05 * a_w
            if self.robust and not self._plan_ok(arm, ee(hover)):
                found = False
                for off in HOVER_OFFSETS:  # lower hover along the approach
                    h = goal_tcp - off * a_w
                    if self._plan_ok(arm, ee(h)):
                        hover, found = h, True
                        self.notes.append(f"hover{k}:offset{off:.2f}")
                        break
                if not found:  # small yaw about the vertical through the target (held object turns with it)
                    for yaw in HOVER_YAWS_DEG:
                        Rz = _axis_rot(z_up, yaw)
                        q2 = _rot_quat(Rz, quat)
                        g2 = tgt + Rz @ (goal_tcp - tgt)
                        ee2 = lambda tcp, q2=q2: list(np.asarray(tcp) - self.tcp_to_ee * _unit(_rot_x(q2))) + list(q2)  # noqa: E731
                        if self._plan_ok(arm, ee2(g2 - 0.05 * a_w)):
                            quat, goal_tcp, ee, hover = q2, g2, ee2, g2 - 0.05 * a_w
                            self.notes.append(f"hover{k}:yaw{yaw:+.0f}")
                            break
            if not self._do(ev, [self._act(ev, "move", target_pose=ee(hover))], f"hover:{k}"):
                return
            yield
        if part == "free":
            return
        lowered = False
        if self.robust:
            ok = self.env.move((self._arm(ev), [self._act(ev, "move", target_pose=ee(goal_tcp),
                                                          constraint_pose=[1, 1, 1, 0, 0, 0])]))
            if ok and self.env.plan_success:
                lowered = True
            else:
                self.env.plan_success = True  # retry below; a failed plan does not move the arm
                for label, steps in (("free", [goal_tcp]), ("two_step", [0.5 * (goal_tcp + hover), goal_tcp])):
                    good = True
                    for g in steps:
                        ok = self.env.move((self._arm(ev), [self._act(ev, "move", target_pose=ee(g))]))
                        if not ok or not self.env.plan_success:
                            good = False
                            self.env.plan_success = True
                            break
                    if good:
                        lowered = True
                        self.notes.append(f"lower{k}:{label}")
                        break
            if not lowered:
                self.env.plan_success = False
                self._err = f"plan_fail:lower:{k}"
                return
            yield
        if not lowered:
            if not self._do(ev, [self._act(ev, "move", target_pose=ee(goal_tcp), constraint_pose=[1, 1, 1, 0, 0, 0])],
                            f"lower:{k}"):
                return
            yield
        if ev.skill == "place":
            if not self._do(ev, [self._act(ev, "open", target_gripper_pos=1.0)], "release"):
                return
            yield
            if not self._do(ev, [self._act(ev, "move", target_pose=ee(goal_tcp + self.retreat * z_up))],
                            f"retreat:{k}"):
                return
            yield
            self.held.pop(arm, None)


def _rot_quat(R: np.ndarray, quat_wxyz) -> np.ndarray:
    """Quaternion (wxyz) of R @ rot(quat)."""
    import transforms3d as t3d
    return np.asarray(t3d.quaternions.mat2quat(R @ t3d.quaternions.quat2mat(quat_wxyz)), float)


def _rot_x(quat_wxyz) -> np.ndarray:
    from l3d import frames
    return frames.quat_to_mat(quat_wxyz)[:, 0]


# --------------------------------------------------------------------------------------
# L: learned executor (Track B policy)
# --------------------------------------------------------------------------------------

class LearnedExecutor(Executor):
    """Wraps l3d.policy.runtime.LearnedExecutorPolicy: reset(plan), act(obs) -> action chunk,
    event_index. `variant` is only used for naming; geometry use is decided by the checkpoint."""
    needs_obs = False  # obs are built inside (l3d.obs.live_obs)

    def __init__(self, ckpt: str, device: str = "cuda", variant: str = "geom", max_chunks: int = 400):
        from l3d.policy.runtime import LearnedExecutorPolicy
        self.policy = LearnedExecutorPolicy(ckpt, device)
        self.name = f"L-{variant}"
        self.needs_render = True  # take_action refreshes wrist cameras every step
        self.max_chunks = max_chunks
        self.obs_flags = {"qpos": True, "endpose": True, "depth": variant != "blind", "rgb": False}
        self._finished = True

    def reset(self, env, plan):
        self.env, self.plan = env, plan
        self.policy.reset(plan)
        self._n = 0
        self._finished = False

    def _obs(self):
        from l3d.obs import live_obs
        return live_obs(self.env, self.policy.pcd_arm or self.plan[-1].arm, bool(self.policy.use_pcd))

    def step(self, obs=None):
        chunk = np.asarray(self.policy.act(self._obs()), dtype=np.float64)
        self._n += 1
        if self.policy.finished or self._n >= self.max_chunks:
            self._finished = True
        return chunk

    @property
    def done(self):
        return self._finished


# --------------------------------------------------------------------------------------
# H: P in free space, L-geom for the last ~8 cm of each event
# --------------------------------------------------------------------------------------

class HybridExecutor(Executor):
    """For each event: P's free-space segments (arrive within `handover` m of contact: pre-contact
    offset = 0.08), then L-geom (reset on the remaining plan) until it reports the event done."""
    name = "H"
    needs_obs = False
    needs_render = True

    def __init__(self, ckpt: str, device: str = "cuda", handover: float = 0.08, max_chunks_per_event: int = 150):
        from l3d.policy.runtime import LearnedExecutorPolicy
        self.policy = LearnedExecutorPolicy(ckpt, device)
        self.p = PlannerExecutor(back=handover)
        self.max_chunks = max_chunks_per_event
        self.obs_flags = {"qpos": True, "endpose": True, "depth": True, "rgb": False}
        self._finished = True

    def reset(self, env, plan):
        self.env, self.plan = env, plan
        self.p.reset(env, plan)
        self.k = 0
        self.mode = "free"
        self._gen = None
        self._finished = False
        self._n = 0

    def _obs(self):
        from l3d.obs import live_obs
        return live_obs(self.env, self.policy.pcd_arm or self.plan[self.k].arm, bool(self.policy.use_pcd))

    def step(self, obs=None):
        if self.p.error:
            self._finished = True
            return None
        if self.k >= len(self.plan):
            self._finished = True
            return None
        if self.mode == "free":
            if self._gen is None:
                self._gen = self.p.event_segments(self.k, "free")
            try:
                next(self._gen)
            except StopIteration:
                self._gen = None
                if self.p.error:
                    self._finished = True
                    return None
                self.mode = "learned"
                self.policy.reset(self.plan[self.k:])
                self._n = 0
            return None
        chunk = np.asarray(self.policy.act(self._obs()), dtype=np.float64)
        self._n += 1
        # event k is the first event of its arm's queue (policy was reset on plan[k:]); its pointer moving on = done
        if self.policy.event_index[("left", "right").index(self.plan[self.k].arm)] >= 1 or self._n >= self.max_chunks:
            self.k += 1
            self.mode = "free"
        return chunk

    @property
    def done(self):
        return self._finished

    @property
    def error(self):
        return self.p.error


class ExpertExecutor(Executor):
    """Reference: RoboTwin's scripted expert (env.play_once). For the P-vs-expert comparison only."""
    name = "E"

    def reset(self, env, plan):
        self.env = env
        self._finished = False
        self._err = None

    def step(self, obs=None):
        try:
            self.env.play_once()
        except Exception as e:  # noqa: BLE001
            self._err = f"expert_error:{type(e).__name__}:{e}"
        if not self.env.plan_success:
            self._err = self._err or "expert_plan_fail"
        self._finished = True
        return None

    @property
    def done(self):
        return self._finished

    @property
    def error(self):
        return self._err
