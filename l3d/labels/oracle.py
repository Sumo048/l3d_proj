"""Oracle event plans per episode seed (used by track C eval and for P-replay in the label test)."""
from __future__ import annotations

import json
import os
from typing import List, Optional

import numpy as np

from l3d.events import ContactEvent

L3D_DATA = os.environ.get("L3D_DATA", "/work/hdd/bjmd/sbhattacharya5/l3d")
DEFAULT_ROOT = os.path.join(L3D_DATA, "data", "labels")


def plan_path(task: str, seed: int, level: str, root: str = DEFAULT_ROOT) -> str:
    return os.path.join(root, task, level, f"ep_{seed:07d}.json")


def rest_frame_events(events: List[dict], tcp_pose: np.ndarray) -> List[dict]:
    """place/move contact points re-expressed at REST: the label records the held-object point at the start of the
    place event, i.e. after the expert's own post-grasp motion (move_can_pot: the expert pulls the can back ~10 cm
    before the place starts). Subtract the expert's TCP displacement between closing on the object (the preceding
    grasp of the same arm, meta 'done') and the place start (rigid translation; rotation in that interval is small
    except for place_shoe). This is the VLM plans' convention (the pointer marks the object in the first frame), and
    the robust planner tracks the held point from its own motion since closing. Targets are unchanged."""
    out = [dict(e) for e in events]
    for i, e in enumerate(out):
        if e["skill"] not in ("place", "move"):
            continue
        g = next((x for x in reversed(out[:i]) if x["skill"] == "grasp" and x["arm"] == e["arm"]), None)
        m, gm = e.get("meta") or {}, (g or {}).get("meta") or {}
        if g is None or "start" not in m or "done" not in gm:
            continue
        ai = 0 if e["arm"] == "left" else 1
        T = len(tcp_pose)
        shift = tcp_pose[min(int(m["start"]), T - 1), ai, :3] - tcp_pose[min(int(gm["done"]), T - 1), ai, :3]
        e["contact_points"] = [list(np.asarray(p, float) - shift) for p in e["contact_points"]]
        e["meta"] = dict(m, place_ref="rest", rest_shift=[float(x) for x in shift])
    return out


def get_plan(task: str, seed: int, level: str, root: str = DEFAULT_ROOT, generate: bool = True,
             want_instance_filter: bool = True, place_ref: str = "start") -> List[ContactEvent]:
    """Ordered oracle ContactEvents (base frame, meta kept; call l3d.events.strip_meta before executing).

    Reads the cached label sidecar; if missing and `generate`, runs the expert once for this seed
    (needs the robotwin env and a GPU; no depth, ~tens of seconds) and caches it. Raises if the seed is not
    a valid episode for `level` (expert failed / wrong instance level)."""
    p = plan_path(task, seed, level, root)
    if not os.path.exists(p):
        if not generate:
            raise FileNotFoundError(p)
        from l3d.labels.generate import run_episode, save_episode
        side, res = run_episode(task, seed, level, depth=False, want_instance_filter=want_instance_filter)
        if side is None:
            raise RuntimeError(f"no oracle plan for {task} seed {seed} level {level}: {str(res)[:200]}")
        save_episode(os.path.dirname(p), seed, side, res)
    with open(p) as f:
        side = json.load(f)
    events = side["events"]
    if place_ref == "rest":
        npz = p[:-5] + ".npz"
        if not os.path.exists(npz):
            raise FileNotFoundError(f"place_ref=rest needs {npz}")
        events = rest_frame_events(events, np.load(npz)["tcp_pose"])
    return [ContactEvent.from_dict(e) for e in events]


# ------------------------------------------------------------------ press target (single definition)
def press_target(contact, tcp_at_contact, tcp_end) -> list:
    """press `target_point` = where the contacted surface ends up = contact + (tcp_end - tcp_at_first_contact).
    All three points in the same frame (base). The displacement is what the surface moved during the stroke."""
    c, a, e = (np.asarray(x, float).reshape(3) for x in (contact, tcp_at_contact, tcp_end))
    return (c + (e - a)).tolist()


def tcp_contact_frame_heuristic(tcp_xyz: np.ndarray, start: int, done: int, approach) -> int:
    """Offline estimate of the first-contact frame of a press stroke from the TCP path only (the simulator contact
    list is not saved in the npz). Along the approach axis the TCP descends fast, then slows when the pressed part
    resists; contact = first frame after the peak approach speed where the speed drops below 30% of the peak.
    If no slowdown is found, returns `done` (displacement 0). Event_info may carry an exact 'contact' frame, which
    always wins (see recompute_press_targets)."""
    a = np.asarray(approach, float)
    a = a / max(np.linalg.norm(a), 1e-9)
    done = min(done, len(tcp_xyz) - 1)
    if done - start < 3:
        return done
    s = (tcp_xyz[start:done + 1] @ a)
    v = np.diff(s)  # per-frame travel along the approach
    k = int(np.argmax(v))
    if v[k] <= 1e-6:
        return done
    for i in range(k + 1, len(v)):
        if v[i] < 0.3 * v[k]:
            return start + i
    return done


def recompute_press_targets(side: dict, tcp_pose_base: np.ndarray) -> List[dict]:
    """Return the sidecar's events with press target_point recomputed under the new definition, from the saved
    npz `tcp_pose` (T,2,7 base frame) and `event_info`. Does not modify `side`. Events that are not presses, or
    already carrying meta.press_target_def == 'surface_displaced', are returned unchanged."""
    out = []
    for ev, info in zip(side["events"], side["event_info"]):
        ev = json.loads(json.dumps(ev))
        if ev["skill"] == "press" and ev.get("meta", {}).get("press_target_def") != "surface_displaced":
            ai = 0 if info["arm"] == "left" else 1
            tcp = np.asarray(tcp_pose_base)[:, ai, :3]
            done = min(int(info["done"]), len(tcp) - 1)
            fc = info.get("contact")
            if fc is None:
                fc = tcp_contact_frame_heuristic(tcp, int(info["start"]), done, ev["approach_dir"])
            old_end = tcp[done]
            ev["target_point"] = press_target(ev["contact_points"][0], tcp[int(fc)], old_end)
            ev["meta"] = dict(ev.get("meta", {}), press_target_def="surface_displaced", press_contact_frame=int(fc))
        out.append(ev)
    return out


def recompute_press_targets_file(json_path: str, write: bool = False) -> List[dict]:
    """Migration for an already saved episode (`ep_*.json` + `ep_*.npz`). write=True rewrites the sidecar (atomic)."""
    with open(json_path) as f:
        side = json.load(f)
    tcp = np.load(json_path[:-5] + ".npz")["tcp_pose"]
    evs = recompute_press_targets(side, tcp)
    if write and evs != side["events"]:
        side["events"] = evs
        tmp = json_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(side, f)
        os.replace(tmp, json_path)
    return evs
