"""Contact-event contract (mirrors contracts/event_schema.json, v1). Owner: orchestrator.

Pure-python, no heavy deps. Every track constructs and validates events through this module.
All coordinates are in the robot base frame, metres (see l3d/frames.py, owned by track A).
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

SKILLS = ("grasp", "place", "press", "move")
ARMS = ("left", "right")
MASK_KEYS = ("closing_axis", "approach_dir", "target_point", "waypoints")
MAX_WAYPOINTS = 4
SCHEMA_VERSION = 1

Vec3 = List[float]


def _vec3(v, name):
    if v is None or len(v) != 3 or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in v):
        raise ValueError(f"{name} must be 3 finite numbers, got {v!r}")
    return [float(x) for x in v]


@dataclass
class ContactEvent:
    skill: str
    arm: str
    contact_points: List[Vec3]
    approach_dir: Vec3
    mask: Dict[str, bool]
    target_point: Optional[Vec3] = None
    waypoints: List[Vec3] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)  # provenance only; executors must not read
    version: int = SCHEMA_VERSION

    def validate(self) -> "ContactEvent":
        if self.skill not in SKILLS:
            raise ValueError(f"bad skill {self.skill}")
        if self.arm not in ARMS:
            raise ValueError(f"bad arm {self.arm}")
        if not 1 <= len(self.contact_points) <= 2:
            raise ValueError("contact_points needs 1 or 2 points")
        self.contact_points = [_vec3(p, "contact_point") for p in self.contact_points]
        self.approach_dir = _vec3(self.approach_dir, "approach_dir")
        n = math.sqrt(sum(x * x for x in self.approach_dir))
        if self.mask.get("approach_dir", True):
            if abs(n - 1.0) > 1e-3:
                raise ValueError(f"approach_dir must be unit, norm={n:.4f}")
        if set(self.mask) != set(MASK_KEYS):
            raise ValueError(f"mask keys must be {MASK_KEYS}")
        if self.mask["closing_axis"] and len(self.contact_points) != 2:
            raise ValueError("closing_axis mask requires 2 contact points")
        if self.target_point is not None:
            self.target_point = _vec3(self.target_point, "target_point")
        if self.mask["target_point"] and self.target_point is None:
            raise ValueError("mask.target_point set but target_point is None")
        if len(self.waypoints) > MAX_WAYPOINTS:
            raise ValueError("at most 4 waypoints")
        self.waypoints = [_vec3(w, "waypoint") for w in self.waypoints]
        if self.mask["waypoints"] and not self.waypoints:
            raise ValueError("mask.waypoints set but no waypoints")
        return self

    @property
    def centre(self) -> Vec3:
        pts = self.contact_points
        return [sum(p[i] for p in pts) / len(pts) for i in range(3)]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ContactEvent":
        d = dict(d)
        d.setdefault("waypoints", [])
        d.setdefault("target_point", None)
        d.setdefault("meta", {})
        d.setdefault("version", SCHEMA_VERSION)
        return cls(**d).validate()


def dump_plan(events: List[ContactEvent]) -> str:
    return json.dumps([e.to_dict() for e in events])


def load_plan(s: str) -> List[ContactEvent]:
    return [ContactEvent.from_dict(d) for d in json.loads(s)]


def strip_meta(events: List[ContactEvent]) -> List[ContactEvent]:
    """Copy of the plan with meta removed: call before handing a plan to any executor."""
    return [ContactEvent.from_dict({**e.to_dict(), "meta": {}}) for e in events]
