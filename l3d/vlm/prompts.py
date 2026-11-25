"""Prompts and parsers for the reasoner and pointer. Inputs are only RGB + instruction (+ tool list).

Reasoner -> JSON skeleton:
  {"events":[{"skill":"grasp","arm":"left","object":"red mug","part":"handle",
              "target":null,"approach":"from_above","two_fingers":true}, ...]}
Pointer  -> pixel points. Embodied-R1.5 answers `[{"point_2d":[x,y]}]` with x,y normalised to [0,1000].
"""
from __future__ import annotations

import json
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
    "right arm; left/right refer to the robot's own arms, the robot faces the camera so the robot's left arm is on "
    "the image's right side). You see one image of the scene and a task instruction. You output a short ordered "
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
  "arm": "left" or "right" (the robot arm that acts; pick the arm closest to the object, robot's left = image right)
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
_FMT = ' The answer should be presented in JSON format as follows: [{"point_2d": [x, y]}].'


def point_prompt_centre(obj: str, part: str, skill: str = "grasp") -> str:
    if skill == "press":
        return f"Provide one or more points coordinate of objects region this sentence describes: you need to press the {part} of the {obj}." + _FMT
    return (f"Provide one or more points coordinate of objects region this sentence describes: "
            f"you need to grasp the {part} of the {obj}." + _FMT)


def point_prompt_fingers(obj: str, part: str) -> str:
    return ("Provide two points coordinate: the landing points of the two fingers of a parallel-jaw gripper that "
            f"grasps the {part} of the {obj}, one finger on each opposite side of the {part}." + _FMT)


def point_prompt_target(target: str) -> str:
    return f"Provide one or more points coordinate of objects region this sentence describes: the location {target}." + _FMT


def parse_points(text: str, w: int, h: int) -> List[Tuple[float, float]]:
    """Embodied-R1.5 output (normalised [0,1000], inside <answer> if present) -> pixel (u,v) list."""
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
