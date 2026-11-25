"""Route A: instrument the RoboTwin expert by wrapping manipulation-API calls on the env instance.

Nothing in RoboTwin is modified. We wrap `grasp_actor/place_actor/move_to_pose/move_by_displacement/
open_gripper/close_gripper/back_to_origin` (to remember what each Action list means) and `move` (to know the
frame range each call occupied), and override `_take_picture` (called every `save_freq` sim steps while moving)
to record proprio + wrist depth. Events are assembled after the expert finishes.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import numpy as np
import yaml

from l3d import frames as F
from l3d.events import ContactEvent
from l3d.labels.oracle import press_target, tcp_contact_frame_heuristic

ARMS = ("left", "right")
API = ["grasp_actor", "place_actor", "move_to_pose", "move_by_displacement", "open_gripper", "close_gripper",
       "back_to_origin"]


def load_task_cfg(task: str) -> Dict[str, Any]:
    p = os.path.join(os.path.dirname(__file__), "..", "..", "configs", "tasks.yaml")
    with open(p) as f:
        d = yaml.safe_load(f)
    return d["tasks"][task]


def _pose_list(p):
    if hasattr(p, "p") and hasattr(p, "q"):
        return list(map(float, p.p)) + list(map(float, p.q))
    return [float(x) for x in p]


class Recorder:

    def __init__(self, env, task: str, depth: bool = True):
        self.env, self.task, self.depth = env, task, depth
        self.cfg = load_task_cfg(task)
        self.frames: List[Dict[str, Any]] = []
        self.calls: List[Dict[str, Any]] = []
        self.pending: Dict[int, Any] = {}
        self.held = {"left": None, "right": None}
        self.active_arms: List[str] = []
        self.T_wb = F.T_world_base(env)
        self.objects = self._find_objects()
        self._install()

    # ------------------------------------------------------------ discovery
    def _find_objects(self):
        from envs.utils.actor_utils import Actor
        objs = []
        for k, v in vars(self.env).items():
            if isinstance(v, Actor) and v.get_name() not in ("table", "wall", "ground", ""):
                objs.append((k, v))
            elif isinstance(v, list) and v and all(isinstance(x, Actor) for x in v):
                objs += [(f"{k}[{i}]", x) for i, x in enumerate(v)]
        return objs

    # ------------------------------------------------------------ install hooks
    def _install(self):
        env = self.env
        env._take_picture = self.capture
        for name in API:
            self._wrap(name)
        orig_move = env.move

        def move(a1, a2=None, save_freq=-1):
            items = [a for a in (a1, a2) if a is not None and a[1] is not None]
            if not items or env.plan_success is False:
                return orig_move(a1, a2, save_freq=save_freq)
            calls = []
            for a in items:
                c = self.pending.pop(id(a[1]), None)
                if c is None:
                    c = {"api": "raw", "arm": str(a[0]), "actions": a[1], "ref": a[1]}
                calls.append(c)
            self.active_arms = sorted({c["arm"] for c in calls})
            s = len(self.frames)
            for c in calls:
                self._pre(c)
            self.capture()
            ok = orig_move(a1, a2, save_freq=save_freq)
            self.capture(force=True)
            e = len(self.frames)
            for c in calls:
                c.update(start=s, end=e, ok=bool(ok))
                self._post(c)
                self.calls.append(c)
            self.active_arms = []
            return ok

        env.move = move

    def _wrap(self, name):
        env = self.env
        orig = getattr(env, name)

        def f(*a, **k):
            res = orig(*a, **k)
            if res is None or res[1] is None or len(res[1]) == 0:
                return res
            arm, acts = res
            info = {"api": name, "arm": str(arm), "ref": acts, "actions": acts, "kw": k, "args": a}
            if name in ("grasp_actor", "place_actor"):
                info["actor"] = a[0] if a else k.get("actor")
            self.pending[id(acts)] = info
            return res

        setattr(env, name, f)

    # ------------------------------------------------------------ per-call pre/post
    def _pre(self, c):
        env = self.env
        c["tcp_pre"] = [np.array(env.robot.get_left_tcp_pose()), np.array(env.robot.get_right_tcp_pose())]
        if c["api"] == "place_actor":
            actor, k = c["actor"], c["kw"]
            fp = k.get("functional_point_id")
            c["obj_point_pre"] = (np.array(actor.get_functional_point(fp)[:3]) if fp is not None
                                  else np.array(actor.get_pose().p))
            c["target_world"] = np.array(_pose_list(k.get("target_pose", c["args"][2] if len(c["args"]) > 2 else None)))
        elif c["api"] == "move_to_pose":
            h = self.held[c["arm"]]
            if h is not None:
                c["actor"] = h
                c["obj_point_pre"] = np.array(h.get_pose().p)

    def _post(self, c):
        env = self.env
        c["tcp_post"] = [np.array(env.robot.get_left_tcp_pose()), np.array(env.robot.get_right_tcp_pose())]
        if c["api"] == "grasp_actor":
            actor = c["actor"]
            c["contacts"] = self.finger_contacts(actor.get_name(), c["arm"])
            c["obj_pose_post"] = np.array(_pose_list(actor.get_pose()))
            self.held[c["arm"]] = actor
        elif c["api"] in ("place_actor", "move_to_pose") and "actor" in c:
            actor = c["actor"]
            fp = c["kw"].get("functional_point_id") if c["api"] == "place_actor" else None
            c["obj_point_post"] = (np.array(actor.get_functional_point(fp)[:3]) if fp is not None
                                   else np.array(actor.get_pose().p))
            if c["api"] == "place_actor" and c["kw"].get("is_open", True):
                self.held[c["arm"]] = None

    def finger_contacts(self, actor_name: str, arm: str) -> Dict[int, np.ndarray]:
        """World contact points between the arm's finger links and the named object, per finger index."""
        names = [l.get_name() for l in F.finger_links(self.env, arm)]
        out: Dict[int, list] = {}
        for ct in self.env.scene.get_contacts():
            b0, b1 = ct.bodies[0].entity.name, ct.bodies[1].entity.name
            for fi, fn in enumerate(names):
                if (b0 == fn and b1 == actor_name) or (b1 == fn and b0 == actor_name):
                    for pt in ct.points:
                        if abs(np.linalg.norm(pt.impulse)) > 0:
                            out.setdefault(fi, []).append(np.array(pt.position))
        return {k: np.array(v) for k, v in out.items()}

    # ------------------------------------------------------------ frame capture
    def capture(self, force: bool = False, **_):
        env, r = self.env, self.env.robot
        qpos = np.array(r.get_left_arm_jointState() + r.get_right_arm_jointState(), dtype=np.float64)
        real = np.array(r.get_left_arm_real_jointState() + r.get_right_arm_real_jointState(), dtype=np.float64)
        if self.frames and not force and np.array_equal(qpos, self.frames[-1]["qpos"]) and \
                np.allclose(real, self.frames[-1]["qpos_real"], atol=1e-9):
            return
        fr = {
            "qpos": qpos, "qpos_real": real,
            "full_qpos": np.array(r.left_entity.get_qpos(), dtype=np.float64),
            "ee_w": np.stack([r.get_left_ee_pose(), r.get_right_ee_pose()]),
            "tcp_w": np.stack([r.get_left_tcp_pose(), r.get_right_tcp_pose()]),
            "grip": np.array([r.get_left_gripper_val(), r.get_right_gripper_val()], dtype=np.float64),
            "obj": np.stack([np.array(_pose_list(o.get_pose())) for _, o in self.objects]) if self.objects
            else np.zeros((0, 7)),
            "arms": list(self.active_arms),
        }
        if self.cfg.get("kind") == "press":
            o = getattr(env, self.cfg["object_attr"])
            pts = env.get_gripper_actor_contact_position(o.get_name())
            fr["press_contacts"] = np.array(pts).reshape(-1, 3)
        if self.depth and self.active_arms:
            fr["depth"] = self._wrist_depth()
        self.frames.append(fr)

    def _wrist_depth(self):
        env = self.env
        env._update_render()
        out = {}
        for arm in self.active_arms:
            cam = env.cameras.left_camera if arm == "left" else env.cameras.right_camera
            cam.take_picture()
            pos = cam.get_picture("Position")
            d = -pos[..., 2]
            d = np.where(pos[..., 3] < 1, d, 0.0)  # alpha==1 -> background
            K, T_wc = F.sapien_cam_to_cv_world(cam)
            out[arm] = (np.clip(d * 1000.0, 0, 65535).astype(np.uint16), K, T_wc)
        return out

    def head_depth(self):
        env = self.env
        env._update_render()
        cam = env.cameras.static_camera_list[env.cameras.head_camera_id]
        cam.take_picture()
        pos = cam.get_picture("Position")
        d = np.where(pos[..., 3] < 1, -pos[..., 2], 0.0)
        K, T_wc = F.sapien_cam_to_cv_world(cam)
        return np.clip(d * 1000.0, 0, 65535).astype(np.uint16), K, F.inv_T(self.T_wb) @ T_wc

    # ------------------------------------------------------------ event assembly
    def _b(self, p):
        return F.world_to_base_points(np.asarray(p, dtype=np.float64), self.T_wb)

    def _bd(self, d):
        d = F.world_to_base_dirs(np.asarray(d, dtype=np.float64), self.T_wb)
        return d / max(np.linalg.norm(d), 1e-9)

    def _meta(self, **kw):
        return {"task": self.task, "source": "oracle", **kw}

    def build_events(self):
        """-> (events [ContactEvent], info [dict]) sorted by start frame."""
        if self.cfg.get("kind") == "press":
            return self._press_events()
        evs = []
        for arm in ARMS:
            calls = [c for c in self.calls if c["arm"] == arm and c.get("ok", True)]
            groups, pre = [], []
            for c in calls:
                if c["api"] in ("grasp_actor", "place_actor") or (c["api"] == "move_to_pose" and "actor" in c):
                    start = min([c["start"]] + [p["start"] for p in pre])
                    groups.append({"call": c, "start": start, "end": c["end"]})
                    pre = []
                elif groups:
                    groups[-1]["end"] = c["end"]
                else:
                    pre.append(c)
            if groups and pre:
                groups[-1]["end"] = max(groups[-1]["end"], pre[-1]["end"])
            for g in groups:
                ev = self._event_from_call(g["call"], arm)
                if ev is None:
                    continue
                e, meta = ev
                evs.append((g["start"], g["call"]["end"] - 1, g["end"], arm, e, meta))
        evs.sort(key=lambda x: (x[0], x[3]))
        events, info = [], []
        for s, d, en, arm, e, meta in evs:
            e.meta.update(start=int(s), done=int(d), end=int(en))
            events.append(e.validate())
            info.append({"arm": arm, "skill": e.skill, "start": int(s), "done": int(d), "end": int(en), **meta})
        return events, info

    def _approach_world(self, c):
        moves = [a for a in c["actions"] if a.action == "move"]
        if not moves:
            return np.array([0, 0, -1.0])
        pose = _pose_list(moves[-1].target_pose)
        return F.quat_to_mat(pose[3:])[:, 0]

    def _event_from_call(self, c, arm):
        mask = dict(closing_axis=False, approach_dir=True, target_point=False, waypoints=False)
        if c["api"] == "grasp_actor":
            cont = c["contacts"]
            src = "sim_contact"
            pts = [self._b(cont[i].mean(0)) for i in (0, 1) if i in cont and len(cont[i])]
            if len(pts) < 2:  # fall back to fingertip FK at closure
                fr = self.frames[c["end"] - 1]
                tips = F.fingertips_fk(self.env, arm, fr["full_qpos"])
                pts = [tips[0], tips[1]]
                src = "fingertip_fk"
            mask["closing_axis"] = True
            e = ContactEvent("grasp", arm, [list(map(float, p)) for p in pts],
                             list(map(float, self._bd(self._approach_world(c)))), mask,
                             meta=self._meta(object=c["actor"].get_name(), contact_source=src))
            return e, {"object": c["actor"].get_name()}
        if c["api"] == "place_actor":
            mask["target_point"] = True
            tw = c["target_world"][:3]
            moves = [a for a in c["actions"] if a.action == "move"]
            d = np.array([0, 0, -1.0])
            if len(moves) >= 2:
                v = np.array(_pose_list(moves[1].target_pose)[:3]) - np.array(_pose_list(moves[0].target_pose)[:3])
                if np.linalg.norm(v) > 1e-3:
                    d = v
            # Orchestrator 2026-11-24: transport without release is skill "move" (place = ends with release),
            # so executors (P) know whether to open the gripper without reading meta.
            skill = "place" if c["kw"].get("is_open", True) else "move"
            e = ContactEvent(skill, arm, [list(map(float, self._b(c["obj_point_pre"])))],
                             list(map(float, self._bd(d))), mask, target_point=list(map(float, self._b(tw))),
                             meta=self._meta(object=c["actor"].get_name(),
                                             functional_point_id=c["kw"].get("functional_point_id")))
            return e, {"object": c["actor"].get_name()}
        if c["api"] == "move_to_pose":
            mask["target_point"] = True
            d = c["tcp_post"][ARMS.index(arm)][:3] - c["tcp_pre"][ARMS.index(arm)][:3]
            if np.linalg.norm(d) < 1e-3:
                d = np.array([0, 0, -1.0])
            e = ContactEvent("move", arm, [list(map(float, self._b(c["obj_point_pre"])))],
                             list(map(float, self._bd(d))), mask,
                             target_point=list(map(float, self._b(c["obj_point_post"]))),
                             meta=self._meta(object=c["actor"].get_name(), via="move_to_pose"))
            return e, {"object": c["actor"].get_name()}
        return None

    def _press_events(self):
        env, cfg = self.env, self.cfg
        obj = getattr(env, cfg["object_attr"])
        events, info = [], []
        for ai, arm in enumerate(ARMS):
            idx = [i for i, f in enumerate(self.frames) if arm in f["arms"]]
            calls = [c for c in self.calls if c["arm"] == arm]
            if not idx or not calls:
                continue
            s, en = calls[0]["start"], len(self.frames)
            z = [self.frames[i]["tcp_w"][ai][2] for i in range(s, en)]
            d = s + int(np.argmin(z))
            tcp_end = self.frames[d]["tcp_w"][ai][:3]
            tcp_w_all = np.array([self.frames[i]["tcp_w"][ai][:3] for i in range(len(self.frames))])
            cp = np.array(obj.get_contact_point(cfg["contact_id"])[:3])
            src = "annotated"
            pc = self.frames[d].get("press_contacts")
            if pc is not None and len(pc):
                near = pc[np.linalg.norm(pc[:, :2] - cp[:2], axis=1) < 0.03]
                if len(near):
                    cp, src = near.mean(0), "sim_contact"
            first_move = next((a for a in calls[0]["actions"] if a.action == "move"), None)
            appr = F.quat_to_mat(_pose_list(first_move.target_pose)[3:])[:, 0] if first_move is not None \
                and np.linalg.norm(_pose_list(first_move.target_pose)[3:]) > 0.5 else np.array([0, 0, -1.0])
            # first frame with a gripper-object contact near the pressed point (fallback: TCP-path heuristic)
            fc = None
            for i in range(s, d + 1):
                pcs = self.frames[i].get("press_contacts")
                if pcs is not None and len(pcs) and np.any(np.linalg.norm(pcs[:, :2] - cp[:2], axis=1) < 0.03):
                    fc = i
                    break
            if fc is None:
                fc = tcp_contact_frame_heuristic(tcp_w_all[:, :], s, d, appr)
                fc_src = "tcp_heuristic"
            else:
                fc_src = "sim_contact"
            # target = where the pressed surface ends up = contact + (tcp_end - tcp_at_first_contact)
            tgt_w = press_target(cp, tcp_w_all[fc], tcp_end)
            mask = dict(closing_axis=False, approach_dir=True, target_point=True, waypoints=False)
            e = ContactEvent("press", arm, [list(map(float, self._b(cp)))], list(map(float, self._bd(appr))), mask,
                             target_point=list(map(float, self._b(tgt_w))),
                             meta=self._meta(object=obj.get_name(), contact_source=src,
                                             annotated_contact_id=cfg["contact_id"], start=s, done=d, end=en,
                                             press_target_def="surface_displaced", press_contact_frame=int(fc),
                                             press_contact_src=fc_src))
            events.append(e.validate())
            info.append({"arm": arm, "skill": "press", "start": s, "done": d, "end": en, "object": obj.get_name()})
        order = np.argsort([i["start"] for i in info]) if info else []
        return [events[i] for i in order], [info[i] for i in order]

    # ------------------------------------------------------------ arrays
    def arrays(self, info) -> Dict[str, np.ndarray]:
        T = len(self.frames)
        W = self.T_wb
        out: Dict[str, Any] = {}
        out["qpos"] = np.stack([f["qpos"] for f in self.frames])
        out["qpos_real"] = np.stack([f["qpos_real"] for f in self.frames])
        ee_w = np.stack([f["ee_w"] for f in self.frames])
        tcp_w = np.stack([f["tcp_w"] for f in self.frames])
        tob = lambda a: np.stack([[F.world_to_base_pose(p, W) for p in fr] for fr in a])  # noqa: E731
        out["ee_pose"], out["tcp_pose"] = tob(ee_w), tob(tcp_w)
        out["gripper_width"] = np.stack([f["grip"] for f in self.frames])
        out["fingertips"] = np.stack([[F.fingertips_fk(self.env, a, f["full_qpos"]) for a in ARMS]
                                      for f in self.frames])
        nxt = np.concatenate([out["qpos"][1:], out["qpos"][-1:]], 0)
        out["action_qpos"] = nxt
        ee_next = np.concatenate([ee_w[1:], ee_w[-1:]], 0)
        gn = nxt[:, [6, 13]]
        out["action_ee"] = np.concatenate([ee_next[:, 0], gn[:, :1], ee_next[:, 1], gn[:, 1:]], 1)
        ei = -np.ones((T, 2), dtype=np.int16)
        ed = np.zeros((T, 2), dtype=np.int8)
        for k, i in enumerate(info):
            a = ARMS.index(i["arm"])
            ei[i["start"]:i["end"], a] = k
            ed[i["done"]:i["end"], a] = 1
        out["event_idx"], out["event_done"] = ei, ed
        if self.objects:
            out["obj_pose"] = np.stack([f["obj"] for f in self.frames])
        if self.depth:
            h, w = next(f["depth"][a][0].shape for f in self.frames if "depth" in f for a in f["depth"])
            wd = np.zeros((T, 2, h, w), dtype=np.uint16)
            wc = np.tile(np.eye(4), (T, 2, 1, 1))
            wa = -np.ones(T, dtype=np.int8)
            Kw = None
            for t, f in enumerate(self.frames):
                for a, (d, K, T_wc) in f.get("depth", {}).items():
                    ai = ARMS.index(a)
                    wd[t, ai] = d
                    wc[t, ai] = F.inv_T(W) @ T_wc
                    wa[t] = ai
                    Kw = K
            out["wrist_depth"], out["wrist_cam2base"], out["wrist_arm"] = wd, wc, wa
            out["intrinsic_wrist"] = Kw if Kw is not None else np.eye(3)
        return out
