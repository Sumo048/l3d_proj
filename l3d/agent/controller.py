"""Reactive loop: reasoner sees the CURRENT frame, emits ONE tool call per turn (Qwen <tool_call> JSON), the controller
executes it and appends the result (text, plus the new image for `look`). Bounded context: only the latest image is
ever sent (older ones become one-line text summaries) and old tool results are truncated.

Trace: one JSON line per step (tool, args, result, wall time ...) -> trace_path, for GIFs and analysis.
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from l3d.agent.tools import Toolbox, ToolResult, tool_specs
from l3d.vlm import lift, prompts

SYSTEM = (
    "You are the controller of a dual-arm tabletop robot with two parallel-jaw grippers (left and right arm; the camera "
    "looks forward over the robot, so its left arm works on the image's left side). You complete the task by calling tools, one tool "
    "call per turn. After each skill, call look() and check what actually happened before deciding the next step; if a "
    "skill failed or the object moved, re-locate things and try again (different arm or approach if needed). "
    "Judge success from the images. Call done(reason) when the task is finished or hopeless.\n\n"
    "# Tools\nYou may call one function per turn. Function signatures are in <tools></tools>:\n<tools>\n{tools}\n</tools>\n\n"
    "For the function call, return a JSON object with the function name and arguments inside <tool_call></tool_call> tags:\n"
    "<tool_call>\n{{\"name\": <function-name>, \"arguments\": <args-json-object>}}\n</tool_call>\n"
    "{order} "
    "Keep any reasoning to one or two sentences before the tool call."
)
ORDER_DEPTH = "Typical order: look -> point (object, then target) -> lift (pixels) -> execute_skill -> look."
# no-depth arm: no lift / surface_normal; the reasoner turns pixels into base-frame metres itself
ORDER_NODEPTH = ("Typical order: look -> point (object, then target) -> work out the 3D points from the camera "
                 "description -> execute_skill -> look.")


def nodepth_camera_text(tb: Toolbox) -> str:
    """The one-shot nolift arm's camera text (prompts.camera_description, same meta keys and table height as
    l3d.vlm.arms.nolift_prompt_for), built from the initial look() and the robot's base poses. No depth is read."""
    fr = tb.frame
    H, W = fr.rgb.shape[:2]
    meta = dict(K=fr.K.tolist(), cam_to_world=fr.cam_to_world.tolist(), image_size=[int(W), int(H)],
                world_to_base={a: tb.b.world_to_base(a).tolist() for a in ("left", "right")})
    cam = prompts.camera_description(meta, lift.table_height(meta))
    return ("Camera (you do NOT get a depth image; use the geometry below to turn what you see into 3D numbers):\n"
            + cam + "\nAll 3D points you pass to execute_skill (contact_points, target_point, a vector approach_dir) "
            "are in metres in the base frame of the arm named in \"arm\" (use that arm's camera description above).")

_TC = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def parse_tool_call(text: str) -> Tuple[str, dict]:
    """Qwen tool-call format; falls back to the first JSON object with a name key. Raises ValueError."""
    t = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    m = _TC.search(t)
    cands = [m.group(1)] if m else re.findall(r"\{.*\}", t, flags=re.S)
    for c in cands:
        try:
            d = json.loads(c)
        except json.JSONDecodeError:
            continue
        name = d.get("name") or d.get("tool")
        if isinstance(d, dict) and isinstance(name, str):
            args = d.get("arguments", d.get("args", {}))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    raise ValueError("arguments is not valid JSON")
            return name, args or {}
    raise ValueError("no valid <tool_call>{\"name\":...,\"arguments\":{...}}</tool_call> found")


def _short(x: Any, n: int = 160) -> str:
    s = x if isinstance(x, str) else json.dumps(x)
    return s if len(s) <= n else s[: n - 3] + "..."


class Context:
    """Conversation with bounded images: at most `max_images` image parts (the newest), older ones -> text."""

    def __init__(self, system: str, max_images: int = 1, old_result_chars: int = 220):
        self.system, self.max_images, self.old = system, max_images, old_result_chars
        self.items: List[dict] = []   # dict(role, text, image, turn)

    def add(self, role: str, text: str, image=None, turn: int = 0):
        self.items.append(dict(role=role, text=text, image=image, turn=turn))

    def messages(self) -> List[dict]:
        img_idx = [i for i, it in enumerate(self.items) if it["image"] is not None][-self.max_images:]
        last = len(self.items) - 1
        msgs = [dict(role="system", content=self.system)]
        for i, it in enumerate(self.items):
            text = it["text"]
            if it["role"] == "user" and i != last and i != 0 and len(text) > self.old and it["image"] is None:
                text = text[: self.old] + " ..."
            if it["image"] is not None and i not in img_idx:
                text += f"\n[image of turn {it['turn']} omitted to save context]"
            if i in img_idx:
                content = [dict(type="image", image=it["image"]), dict(type="text", text=text)]
            else:
                content = text
            msgs.append(dict(role=it["role"], content=content))
        return msgs


class Controller:
    def __init__(self, reasoner, toolbox: Toolbox, instruction: str, max_turns: int = 12, max_wall_s: float = 900,
                 trace_path: Optional[str] = None, on_step: Optional[Callable[[dict, Optional[Any]], None]] = None,
                 on_start: Optional[Callable[[int, str, dict], None]] = None,
                 max_tokens: int = 700, meta: Optional[dict] = None, log: Callable[[str], None] = lambda s: None):
        self.r, self.tb, self.instruction = reasoner, toolbox, instruction
        self.max_turns, self.max_wall_s = max_turns, max_wall_s
        self.trace_path, self.on_step, self.on_start, self.max_tokens = trace_path, on_step, on_start, max_tokens
        self.meta, self.log = meta or {}, log
        self.ctx = Context(SYSTEM.format(
            tools="\n".join(json.dumps(s) for s in tool_specs(toolbox.allow_success_check, toolbox.depth)),
            order=ORDER_DEPTH if toolbox.depth else ORDER_NODEPTH))
        self.trace: List[dict] = []
        self.t0 = time.time()
        if trace_path:
            os.makedirs(os.path.dirname(os.path.abspath(trace_path)), exist_ok=True)
            open(trace_path, "w").close()

    def _emit(self, rec: dict, image=None):
        rec = dict(rec, **self.meta)
        self.trace.append(rec)
        if self.trace_path:
            with open(self.trace_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
        if self.on_step:
            self.on_step(rec, image)

    def _tool(self, turn: int, name: str, args: dict, raw: str, t_llm: float) -> ToolResult:
        t = time.time()
        if self.on_start:
            self.on_start(turn, name, args)
        res = self.tb.call(name, args)
        self._emit(dict(turn=turn, tool=name, args=args, result=res.text, ok=res.ok, oracle=res.oracle,
                        wall_s=round(time.time() - t, 3), llm_s=round(t_llm, 3), t=round(time.time() - self.t0, 2),
                        reasoner_text=_short(raw, 400)), res.image)
        return res

    def run(self) -> dict:
        res = self._tool(0, "look", {}, "(initial observation)", 0.0)   # turn 0: not a reasoner turn
        cam = "\n" if self.tb.depth else "\n\n" + nodepth_camera_text(self.tb) + "\n\n"
        self.ctx.add("user", f"Task: {self.instruction}{cam}Current head-camera image attached. Choose your first tool call.",
                     res.image, 0)
        stop, turn = "max_turns", 0
        for turn in range(1, self.max_turns + 1):
            if time.time() - self.t0 > self.max_wall_s:
                stop = "max_wall"
                turn -= 1
                break
            t = time.time()
            try:
                raw = self.r.chat_messages(self.ctx.messages(), max_tokens=self.max_tokens, temperature=0.0, seed=turn)
            except Exception as e:  # noqa: BLE001  (server hiccup: record and stop; episode result still evaluated)
                self._emit(dict(turn=turn, tool=None, args=None, result=f"reasoner_error:{type(e).__name__}:{e}", ok=False,
                                oracle=False, wall_s=round(time.time() - t, 3), t=round(time.time() - self.t0, 2)))
                stop = "reasoner_error"
                break
            t_llm = time.time() - t
            self.ctx.add("assistant", raw if len(raw) < 1500 else raw[:1500], None, turn)
            try:
                name, args = parse_tool_call(raw)
            except ValueError as e:
                self._emit(dict(turn=turn, tool=None, args=None, result=f"parse_error: {e}", ok=False, oracle=False,
                                wall_s=0.0, llm_s=round(t_llm, 3), t=round(time.time() - self.t0, 2),
                                reasoner_text=_short(raw, 400)))
                self.ctx.add("user", f"<tool_response>parse error: {e}. Reply with exactly one <tool_call>.</tool_response>", None, turn)
                continue
            res = self._tool(turn, name, args, raw, t_llm)
            self.ctx.add("user", f"<tool_response>\n{name} -> {res.text}\n</tool_response>"
                         + (f"\n(turn {turn}/{self.max_turns})" if turn >= self.max_turns - 2 else ""), res.image, turn)
            if self.tb.finished:
                stop = "done"
                break
        return dict(n_turns=turn, n_skill_calls=self.tb.n_skill_calls,
                    tool_counts=dict(self.tb.counts), stop_reason=stop, done_reason=self.tb.done_reason,
                    oracle_uses=self.tb.oracle_uses, trace_path=self.trace_path, wall_s=round(time.time() - self.t0, 2))
