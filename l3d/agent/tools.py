"""Tools the reactive reasoner can call. Plain python; each tool has a JSON schema + short description.

Tools see ONLY: the head-camera RGB, depth, camera parameters and the robot's own state (gripper opening),
all through a `Backend` (l3d/agent/sim_backend.py in the sim, a fake in tests/test_agent.py). They never read
simulator ground truth (object poses, success flags) -- the single exception is `check_success`, an explicit,
logged oracle check that is OFF by default.

All 2D<->3D geometry goes through l3d.vlm.lift (which uses l3d.frames).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence

import numpy as np

from l3d.events import ARMS, SKILLS, ContactEvent
from l3d.vlm import lift, prompts


@dataclass
class Frame:
    rgb: np.ndarray            # HxWx3 uint8
    depth: np.ndarray          # HxW float32, metres along camera +z, 0/NaN invalid
    K: np.ndarray              # 3x3 pixel intrinsics
    cam_to_world: np.ndarray   # 4x4, OpenCV camera -> world


class Backend(Protocol):
    """Everything the tools may touch. Anything else on the environment is off limits."""

    def head_frame(self) -> Frame: ...
    def world_to_base(self, arm: str) -> np.ndarray: ...
    def gripper_state(self) -> Dict[str, float]: ...
    def run_event(self, event: ContactEvent, executor: str) -> str: ...   # "done" | "failed:<why>" | "timeout"
    def success_flag(self) -> bool: ...                                    # ORACLE; only via check_success


@dataclass
class ToolResult:
    text: str
    image: Optional[np.ndarray] = None
    ok: bool = True
    oracle: bool = False


def _j(x) -> str:
    return json.dumps(x, separators=(",", ":"))


APPROACH_NAMES = [a for a in lift.APPROACH_OPTIONS if a != "surface_normal"]

_PIX = {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}
_P3 = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}

SCHEMAS: Dict[str, dict] = {
    "look": dict(
        description="Take a fresh head-camera picture of the scene NOW. Returns the image. Call it after every "
                    "skill to see what happened. Pixel coordinates in later calls refer to the latest look().",
        parameters={"type": "object", "properties": {}, "required": []}),
    "point": dict(
        description="Ask the pointing model to locate something in the current image. query: short description of the "
                    "region, e.g. 'the handle of the blue cup' or 'the centre of the plate'. Returns pixel points [u,v].",
        parameters={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}),
    "lift": dict(
        description="Convert pixel points [[u,v],...] of the latest look() into 3D points in the robot base frame "
                    "(metres) using depth. Returns null for pixels without valid depth.",
        parameters={"type": "object", "properties": {"pixels": {"type": "array", "items": _PIX, "minItems": 1}},
                    "required": ["pixels"]}),
    "surface_normal": dict(
        description="Surface normal at pixel [u,v] (base frame) and the matching approach_dir for pushing into the "
                    "surface (use for press).",
        parameters={"type": "object", "properties": {"pixel": _PIX}, "required": ["pixel"]}),
    "execute_skill": dict(
        description=("Run ONE motion skill with the robot until it finishes, fails or times out. skill: grasp (close "
                     "gripper on the object at contact_points and lift it), place (carry the held object and put it "
                     "down so its contact point reaches target_point), press, move. arm: 'left' or 'right' (robot's "
                     "own arm; the left arm works on the image's left side). contact_points: 1 or 2 base-frame points "
                     "from lift() (2 = the two finger landing points of a grasp; for place/move: a point on the held "
                     "object). approach_dir: gripper travel direction, one of " + _j(APPROACH_NAMES) +
                     " or a unit vector in the base frame (e.g. from surface_normal). target_point: base-frame "
                     "point from lift(); required for place and move. Returns done / failed:<reason> / timeout and "
                     "the gripper openings (0 closed .. 1 open)."),
        parameters={"type": "object", "properties": {
            "skill": {"type": "string", "enum": list(SKILLS)}, "arm": {"type": "string", "enum": list(ARMS)},
            "contact_points": {"type": "array", "items": _P3, "minItems": 1, "maxItems": 2},
            "approach_dir": {"oneOf": [{"type": "string", "enum": APPROACH_NAMES}, _P3]},
            "target_point": _P3}, "required": ["skill", "arm", "contact_points", "approach_dir"]}),
    "check_success": dict(
        description="ORACLE CHECK (evaluation aid): ask the environment whether the task is complete.",
        parameters={"type": "object", "properties": {}, "required": []}),
    "done": dict(
        description="End the episode. Call it when the task is finished, or when you give up. reason: one sentence.",
        parameters={"type": "object", "properties": {"reason": {"type": "string"}}, "required": ["reason"]}),
}


DEPTH_TOOLS = ("lift", "surface_normal")   # removed in the no-depth arm (depth=False)


def _nodepth_schema(name: str, s: dict) -> dict:
    """No-depth arm: execute_skill's description must not point at the removed tools; the points come from the
    reasoner itself (camera description in the first user turn). Parameters are unchanged."""
    if name != "execute_skill":
        return s
    d = (s["description"].replace("base-frame points from lift()", "base-frame points you compute from the camera "
                                  "description (metres)")
         .replace("base-frame point from lift()", "base-frame point you compute from the camera description")
         .replace(" (e.g. from surface_normal)", ""))
    return dict(s, description=d)


def tool_specs(allow_success_check: bool = False, depth: bool = True) -> List[dict]:
    """Qwen/OpenAI function specs shown to the reasoner. check_success is listed only when enabled; lift and
    surface_normal only when depth is available."""
    return [{"type": "function", "function": dict(name=n, **(s if depth else _nodepth_schema(n, s)))}
            for n, s in SCHEMAS.items()
            if (n != "check_success" or allow_success_check) and (depth or n not in DEPTH_TOOLS)]


class Toolbox:
    def __init__(self, backend: Backend, pointer, executor: str = "H", allow_success_check: bool = False,
                 log: Callable[[str], None] = lambda s: None, depth: bool = True):
        self.b, self.pointer, self.executor = backend, pointer, executor
        self.allow_success_check = allow_success_check
        self.depth = depth           # False: no lift / surface_normal; the reasoner writes base-frame points itself
        self.log = log
        self.frame: Optional[Frame] = None
        self.stale = True            # True after a skill ran: pixels of an older look() no longer match the scene
        self.finished = False
        self.done_reason: Optional[str] = None
        self.n_skill_calls = 0
        self.oracle_uses = 0
        self.counts: Dict[str, int] = {}

    # ------------------------------------------------------------------ dispatch
    def call(self, name: str, args: Optional[dict]) -> ToolResult:
        args = args if isinstance(args, dict) else {}
        self.counts[name] = self.counts.get(name, 0) + 1
        fn = getattr(self, "t_" + name, None) if name in SCHEMAS and (self.depth or name not in DEPTH_TOOLS) else None
        if fn is None:
            return ToolResult(f"error: unknown tool {name!r}; available: {[s['function']['name'] for s in tool_specs(self.allow_success_check, self.depth)]}", ok=False)
        try:
            return fn(**args)
        except TypeError as e:
            return ToolResult(f"error: bad arguments for {name}: {e}", ok=False)
        except (ValueError, KeyError) as e:
            return ToolResult(f"error: {type(e).__name__}: {e}", ok=False)

    # ------------------------------------------------------------------ tools
    def _refresh(self) -> Frame:
        self.frame = self.b.head_frame()
        self.stale = False
        return self.frame

    def t_look(self) -> ToolResult:
        fr = self._refresh()
        H, W = fr.rgb.shape[:2]
        return ToolResult(f"image {W}x{H} (pixel [u,v]: u right, v down)", image=fr.rgb)

    def t_point(self, query: str) -> ToolResult:
        if not isinstance(query, str) or not query.strip():
            return ToolResult("error: query must be a non-empty string", ok=False)
        fr = self._refresh() if (self.frame is None or self.stale) else self.frame
        prompt = ("Provide one or more points coordinate of objects region this sentence describes: "
                  f"{query.strip().rstrip('.')}." + prompts._FMT)
        H, W = fr.rgb.shape[:2]
        txt = self.pointer.chat(fr.rgb, prompt, max_tokens=512, temperature=0.0)
        pts = [[round(u, 1), round(v, 1)] for u, v in prompts.parse_points(txt, W, H)]
        if not pts:
            return ToolResult("no points found (object may be out of view or the query unclear)", ok=False)
        return ToolResult(f"points {_j(pts)}")

    def _pix_list(self, pixels) -> List[List[float]]:
        if pixels and not isinstance(pixels[0], (list, tuple)):
            pixels = [pixels]
        out = []
        for p in pixels:
            if len(p) != 2 or not all(isinstance(x, (int, float)) for x in p):
                raise ValueError(f"pixel must be [u,v], got {p!r}")
            out.append([float(p[0]), float(p[1])])
        if not out:
            raise ValueError("no pixels")
        return out

    def _need_fresh(self) -> Optional[ToolResult]:
        if self.frame is None or self.stale:
            return ToolResult("error: the scene changed since the last look(); call look() first, then use pixels from it", ok=False)
        return None

    def t_lift(self, pixels, arm: str = "left") -> ToolResult:
        err = self._need_fresh()
        if err:
            return err
        fr, w2b = self.frame, self.b.world_to_base(arm)
        H, W = fr.depth.shape
        res = []
        for u, v in self._pix_list(pixels):
            p = lift.lift_pixel(fr.depth, fr.K, fr.cam_to_world, w2b, u, v) if (0 <= u < W and 0 <= v < H) else None
            res.append(None if p is None else [round(x, 4) for x in p])
        return ToolResult(f"points_base {_j(res)}", ok=any(r is not None for r in res))

    def t_surface_normal(self, pixel, arm: str = "left") -> ToolResult:
        err = self._need_fresh()
        if err:
            return err
        (u, v), = self._pix_list(pixel)
        fr = self.frame
        n_cam = lift.surface_normal_cam(fr.depth, fr.K, u, v)
        if n_cam is None:
            return ToolResult("error: not enough valid depth around that pixel", ok=False)
        w2b = self.b.world_to_base(arm)
        app = lift.to_base_dir(lift.approach_dir_world("surface_normal", fr.cam_to_world, n_cam), w2b)
        return ToolResult(_j(dict(normal_base=[round(-x, 4) for x in app], approach_dir=[round(x, 4) for x in app])))

    def _resolve_approach(self, approach, arm: str) -> List[float]:
        if isinstance(approach, str):
            if approach not in APPROACH_NAMES:
                raise ValueError(f"approach_dir must be one of {APPROACH_NAMES} or a 3-vector, got {approach!r}")
            if self.frame is None:
                raise ValueError("call look() first (named approach directions are defined relative to the camera)")
            d = lift.approach_dir_world(approach, self.frame.cam_to_world)
            return lift.to_base_dir(d, self.b.world_to_base(arm))
        v = np.asarray(approach, float).reshape(3)
        n = np.linalg.norm(v)
        if not np.isfinite(n) or n < 1e-6:
            raise ValueError("approach_dir vector is zero")
        return (v / n).tolist()

    def t_execute_skill(self, skill: str, arm: str, contact_points, approach_dir, target_point=None) -> ToolResult:
        if skill not in SKILLS or arm not in ARMS:
            return ToolResult(f"error: skill must be in {list(SKILLS)} and arm in {list(ARMS)}", ok=False)
        if contact_points and not isinstance(contact_points[0], (list, tuple)):
            contact_points = [contact_points]
        ad = self._resolve_approach(approach_dir, arm)
        tp = None if target_point is None else [float(x) for x in target_point]
        if skill in ("place", "move") and tp is None:
            return ToolResult(f"error: {skill} needs target_point (" + ("lift the target pixel first" if self.depth else
                              "a base-frame point [x,y,z] in metres") + ")", ok=False)
        if skill == "press" and tp is None:  # same convention as the one-shot VLM path: contact + assumed stroke
            tp = (np.asarray(contact_points[0], float) + prompts.PRESS_STROKE_M * np.asarray(ad)).tolist()
        mask = dict(closing_axis=len(contact_points) == 2 and skill == "grasp", approach_dir=True,
                    target_point=tp is not None, waypoints=False)
        ev = ContactEvent(skill=skill, arm=arm, contact_points=[list(map(float, p)) for p in contact_points],
                          approach_dir=ad, mask=mask, target_point=tp, meta=dict(source="reactive")).validate()
        self.n_skill_calls += 1
        status = self.b.run_event(ev, self.executor)
        self.stale = True
        g = self.b.gripper_state()
        return ToolResult(f"{status}; gripper " + " ".join(f"{k}={v:.2f}" for k, v in g.items()) +
                          ". Call look() to see the result.", ok=status == "done")

    def t_check_success(self) -> ToolResult:
        if not self.allow_success_check:
            return ToolResult("error: check_success is disabled; judge success from look()", ok=False)
        self.oracle_uses += 1
        self.log("ORACLE check_success used")
        return ToolResult(f"success={bool(self.b.success_flag())}", oracle=True)

    def t_done(self, reason: str = "") -> ToolResult:
        self.finished, self.done_reason = True, str(reason)[:300]
        return ToolResult("episode ended")
