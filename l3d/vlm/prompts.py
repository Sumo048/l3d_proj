"""Prompts and parsers for the reasoner and pointer. Inputs are only RGB + instruction (+ tool list).

Reasoner -> JSON skeleton:
  {"events":[{"skill":"grasp","arm":"left","object":"red mug","part":"handle",
              "target":null,"approach":"from_above","two_fingers":true}, ...]}
Pointer  -> pixel points. Embodied-R1.5 answers `[{"point_2d":[x,y]}]` with x,y normalised to [0,1000].
           F2 (second pointer model): L3D_POINTER=rynnbrain switches to RynnBrain-8B's own prompt formats (its
           cookbooks, rynnbrain1.0 branch: `<affordance> (x, y) </affordance>`, `<area> (x1, y1), ... </area>`,
           x,y normalised to [0,1000]). Different prompt text = different raw-cache keys, so the two models' answers
           never mix even in one raw cache.
"""
from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

from l3d.events import ARMS, SKILLS
from l3d.vlm.lift import APPROACH_OPTIONS

# press target_point = contact + PRESS_STROKE_M along the approach: where the contacted surface ends up
# (same definition as the oracle: contact + stroke displacement; contracts/episode_format.md). Assumed stroke depth.
PRESS_STROKE_M = 0.02

SKILL_DOCS: Dict[str, str] = {
    "grasp": "close the parallel-jaw gripper on a part of an object and hold it (needs: object, part to hold, approach direction)",
    "place": "carry the held object and put it down at a target location (needs: object held, target description)",
    "press": "push a button / pad / lever with a closed gripper (needs: object, part to press, approach direction)",
    "move": "move the held object or gripper to a target without releasing (needs: target description)",
}

APPROACH_DOCS = {
    "from_above": "gripper comes down from above",
    "from_image_left": "gripper comes in horizontally from the left side of the image",
    "from_image_right": "gripper comes in horizontally from the right side of the image",
    "from_camera_side": "gripper comes in horizontally from the side nearest the camera",
    "from_far_side": "gripper comes in horizontally from the side farthest from the camera",
    "surface_normal": "gripper pushes straight into the local surface (use for pressing)",
}

REASONER_SYSTEM = (
    "You are the high-level planner of a dual-arm tabletop robot with two parallel-jaw grippers (a left arm and a "
    "right arm; left/right refer to the robot's own arms; the camera looks forward over the robot, so the robot's "
    "left arm works on the image's left side). You see one image of the scene and a task instruction. You output a short ordered "
    "plan as JSON that calls the available skills. Answer with JSON only."
)


def reasoner_prompt(instruction: str, skills: Sequence[str] = SKILLS) -> str:
    sk = "\n".join(f'- "{s}": {SKILL_DOCS[s]}' for s in skills)
    ap = "\n".join(f'- "{a}": {APPROACH_DOCS[a]}' for a in APPROACH_OPTIONS)
    return f"""Task instruction: {instruction}

Available skills:
{sk}

Approach options:
{ap}

Write the plan as an ordered list of events. Each event is an object with keys:
  "skill": one of {list(skills)}
  "arm": "left" or "right" (the robot arm that acts; pick the arm closest to the object, robot's left = image left)
  "object": short noun phrase naming the object this event acts on, as visible in the image (e.g. "red mug")
  "part": the part of the object to contact (e.g. "handle", "body", "top button", "rim"); for place/move use "body"
  "target": for place/move: a phrase describing the spot where the object should end up (e.g. "the centre of the plate"); otherwise null
  "approach": one of {list(APPROACH_OPTIONS)}
  "two_fingers": true if the two gripper fingers must land on specific opposite points (e.g. thin handle, rim), else false

Use as few events as needed (typically 1-4). A pick-and-place is a grasp event followed by a place event with the same arm.
Output exactly: {{"events":[...]}}"""


def parse_reasoner(text: str, skills: Sequence[str] = SKILLS) -> List[dict]:
    """Extract and sanitise the event list. Raises ValueError if nothing usable."""
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = re.search(r"\{.*\}", t, flags=re.S)
    if not m:
        raise ValueError("no JSON in reasoner output")
    d = json.loads(m.group(0))
    evs = d["events"] if isinstance(d, dict) else d
    out = []
    for e in evs:
        if e.get("skill") not in skills:
            raise ValueError(f"bad skill {e.get('skill')}")
        if e.get("arm") not in ARMS:
            raise ValueError(f"bad arm {e.get('arm')}")
        ap = e.get("approach") or ("surface_normal" if e["skill"] == "press" else "from_above")
        if ap not in APPROACH_OPTIONS:
            ap = "from_above"
        out.append(dict(skill=e["skill"], arm=e["arm"], object=str(e.get("object") or ""),
                        part=str(e.get("part") or "body"), target=e.get("target") or None,
                        approach=ap, two_fingers=bool(e.get("two_fingers", False))))
    if not out:
        raise ValueError("empty plan")
    return out


# ------------------------------ pointer ------------------------------
POINTER = os.environ.get("L3D_POINTER", "embodied")  # embodied (Embodied-R1.5) | rynnbrain (RynnBrain-8B, F2)
_FMT = ' The answer should be presented in JSON format as follows: [{"point_2d": [x, y]}].'
# RynnBrain-8B formats, verbatim from its cookbooks (6_affordance_location, 5_area_location, single-image cells)
_RB_POINT = ("\nIdentify one affordance point and provide its normalized pixel coordinates. The x and y values must be "
             "between 0 and 1000. Output format: <affordance> (x, y) </affordance>.")
_RB_AREA = ("\nExpress the coordinates as a tuple sequence in the format <area> (x1, y1), (x2, y2), ... </area> with all "
            "coordinate values normalized to the standardized pixel coordinate system spanning 0 to 1000.")


def point_prompt_centre(obj: str, part: str, skill: str = "grasp") -> str:
    if POINTER == "rynnbrain":
        return f"{'Press' if skill == 'press' else 'Grasp'} the {part} of the {obj}." + _RB_POINT
    if skill == "press":
        return f"Provide one or more points coordinate of objects region this sentence describes: you need to press the {part} of the {obj}." + _FMT
    return (f"Provide one or more points coordinate of objects region this sentence describes: "
            f"you need to grasp the {part} of the {obj}." + _FMT)


def point_prompt_fingers(obj: str, part: str) -> str:
    if POINTER == "rynnbrain":
        return (f"Find the two landing points of the fingers of a parallel-jaw gripper that grasps the {part} of the "
                f"{obj}, one finger on each opposite side of the {part}." + _RB_AREA)
    return ("Provide two points coordinate: the landing points of the two fingers of a parallel-jaw gripper that "
            f"grasps the {part} of the {obj}, one finger on each opposite side of the {part}." + _FMT)


def point_prompt_target(target: str) -> str:
    if POINTER == "rynnbrain":
        return f"Find several locations {target}." + _RB_AREA
    return f"Provide one or more points coordinate of objects region this sentence describes: the location {target}." + _FMT


def parse_points(text: str, w: int, h: int) -> List[Tuple[float, float]]:
    """Pointer output (normalised [0,1000]) -> pixel (u,v) list. Embodied-R1.5: JSON point_2d, inside <answer> if
    present. RynnBrain-8B (L3D_POINTER=rynnbrain): every "(x, y)" pair, the cookbooks' own regex."""
    if POINTER == "rynnbrain":
        pts = [(float(a), float(b)) for a, b in re.findall(r"\((\d+(?:\.\d+)?),\s*(\d+(?:\.\d+)?)\)", text)]
        return [(x / 1000.0 * (w - 1), y / 1000.0 * (h - 1)) for x, y in pts if 0 <= x <= 1000 and 0 <= y <= 1000]
    m = re.search(r"<answer>(.*?)</answer>", text, flags=re.S)
    body = m.group(1) if m else text
    pts: List[Tuple[float, float]] = []
    body = re.sub(r"```(?:json)?", "", body)
    try:
        data = json.loads(body.strip())
        for d in data if isinstance(data, list) else [data]:
            p = d["point_2d"] if isinstance(d, dict) else d
            while p and isinstance(p[0], (list, tuple)):
                p = p[0]
            pts.append((float(p[0]), float(p[1])))
    except Exception:
        pts = [(float(a), float(b)) for a, b in re.findall(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]", body)]
    return [(x / 1000.0 * (w - 1), y / 1000.0 * (h - 1)) for x, y in pts if 0 <= x <= 1000 and 0 <= y <= 1000]


# ------------------------------ arm "nolift": the VLM writes 3D points directly ------------------------------
# No depth map, no pointer, no lift. The reasoner (Qwen3.6-27B, the more capable generalist; the pointer model is
# grounding-tuned for 2D points and not trained to emit metric 3D coordinates) gets the image, the instruction and
# a plain-text camera description, and answers with base-frame metres.
NOLIFT_SYSTEM = (
    REASONER_SYSTEM.replace("You output a short ordered plan as JSON that calls the available skills.",
                            "You output a short ordered plan as JSON that calls the available skills, with every "
                            "3D point written directly in metres in the acting arm's base frame.")
)


def camera_description(meta: dict, table_z_world: float) -> str:
    """Plain-text camera + table description in each arm's base frame (l3d.frames transforms; no depth)."""
    import numpy as np
    from l3d import frames as F
    K = np.asarray(meta["K"], float)
    c2w = np.asarray(meta["cam_to_world"], float)
    W, H = meta.get("image_size", [None, None])
    lines = [f"Image: {W}x{H} px. Pinhole intrinsics: fx={K[0, 0]:.1f}, fy={K[1, 1]:.1f}, cx={K[0, 2]:.1f}, cy={K[1, 2]:.1f} "
             "(pixel u to the right, v downward; camera looks along its +z axis)."]
    for arm in ARMS:
        T_wb = F.inv_T(np.asarray(meta["world_to_base"][arm], float))   # base pose in world
        pos = F.world_to_base_points(c2w[:3, 3], T_wb)
        ax = [F.world_to_base_dirs(c2w[:3, i], T_wb) for i in range(3)]
        up_b = F.world_to_base_dirs(np.array([0.0, 0.0, 1.0]), T_wb)
        zt = float(F.world_to_base_points(np.array([0.0, 0.0, table_z_world]), T_wb)[2])
        f = lambda v: "[" + ", ".join(f"{x:+.3f}" for x in v) + "]"
        lines.append(
            f"{arm} arm base frame (metres; x,y,z axes of the base): camera position {f(pos)}; camera optical axis "
            f"(viewing direction) {f(ax[2])}; image-right direction {f(ax[0])}; image-down direction {f(ax[1])}; "
            f"world-up direction {f(up_b)}; the table surface is the horizontal plane z = {zt:+.3f}.")
    return "\n".join(lines)


def nolift_prompt(instruction: str, skills: Sequence[str], cam_text: str) -> str:
    sk = "\n".join(f'- "{s}": {SKILL_DOCS[s]}' for s in skills)
    ap = "\n".join(f'- "{a}": {APPROACH_DOCS[a]}' for a in APPROACH_OPTIONS)
    return f"""Task instruction: {instruction}

Camera (you do NOT get a depth image; use the geometry below to turn what you see into 3D numbers):
{cam_text}

Available skills:
{sk}

Approach options:
{ap}

Write the plan as an ordered list of events. Each event is an object with keys:
  "skill": one of {list(skills)}
  "arm": "left" or "right" (the robot arm that acts; pick the arm closest to the object, robot's left = image left)
  "object": short noun phrase naming the object this event acts on
  "part": the part of the object to contact (e.g. "handle", "body", "top button")
  "approach": one of {list(APPROACH_OPTIONS)}
  "contact_points": for grasp/press: a list of 1 point [x,y,z], or 2 points when two fingers must land on opposite sides of a thin part. For place/move: [] (the held object's grasp point is reused)
  "target_point": for place/move: [x,y,z] where the held object should end up; otherwise null
All coordinates are in metres in the base frame of the arm named in "arm" (use that arm's camera description above).
Use as few events as needed (typically 1-4). A pick-and-place is a grasp event followed by a place event with the same arm.
Output exactly: {{"events":[...]}}"""


def _pt3(v, name):
    if not isinstance(v, (list, tuple)) or len(v) != 3:
        raise ValueError(f"{name} must be [x,y,z], got {v!r}")
    return [float(x) for x in v]


def parse_nolift(text: str, skills: Sequence[str] = SKILLS) -> List[dict]:
    """Event dicts with 3D points. Raises ValueError if nothing usable (validation of geometry is done by
    ContactEvent in l3d.vlm.arms)."""
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = re.search(r"\{.*\}", t, flags=re.S)
    if not m:
        raise ValueError("no JSON in nolift output")
    d = json.loads(m.group(0))
    evs = d["events"] if isinstance(d, dict) else d
    out = []
    for e in evs:
        if e.get("skill") not in skills:
            raise ValueError(f"bad skill {e.get('skill')}")
        if e.get("arm") not in ARMS:
            raise ValueError(f"bad arm {e.get('arm')}")
        ap = e.get("approach") or ("surface_normal" if e["skill"] == "press" else "from_above")
        if ap not in APPROACH_OPTIONS:
            ap = "from_above"
        cps = [_pt3(p, "contact_point") for p in (e.get("contact_points") or [])]
        tp = _pt3(e["target_point"], "target_point") if e.get("target_point") else None
        out.append(dict(skill=e["skill"], arm=e["arm"], object=str(e.get("object") or ""),
                        part=str(e.get("part") or "body"), approach=ap, contact_points=cps, target_point=tp))
    if not out:
        raise ValueError("empty plan")
    return out
