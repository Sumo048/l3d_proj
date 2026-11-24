"""Instance split (L0 seen / L1 held-out instances). Deterministic (sha1 rank), no RNG state.

Ids are the `model_id` values the RoboTwin task code samples from (read from envs/<task>.py load_actors).
Held-out ids are chosen PER CATEGORY (shared by every train task using that category).
Primary categories = the object the arm grasps/presses; secondary = targets (stand, pot, basket, plate).
L1 episode := any primary object id is held out. Train episode := no primary AND no secondary id held out.
Run `python -m l3d.labels.instances` to (re)write configs/instance_split.yaml.
"""
from __future__ import annotations

import hashlib
import os
from typing import Dict, List

R = lambda *a: list(range(*a))  # noqa: E731

# task -> {"primary": {category: ids}, "secondary": {category: ids}}
TASK_OBJECTS: Dict[str, Dict[str, Dict[str, List[int]]]] = {
    "pick_diverse_bottles": {"primary": {"001_bottle": R(20)}, "secondary": {}},
    "place_empty_cup": {"primary": {"021_cup": [0]}, "secondary": {"019_coaster": [0]}},
    "place_container_plate": {"primary": {"002_bowl": [1, 2, 3, 5], "021_cup": R(1, 8)}, "secondary": {"003_plate": [0]}},
    "place_object_stand": {
        "primary": {"047_mouse": R(3), "048_stapler": R(7), "050_bell": R(2), "073_rubikscube": R(3),
                    "057_toycar": R(6), "079_remotecontrol": R(7)},
        "secondary": {"074_displaystand": R(5)}},
    "place_shoe": {"primary": {"041_shoe": R(10)}, "secondary": {}},
    "move_can_pot": {"primary": {"105_sauce-can": [0, 2, 4, 5, 6]}, "secondary": {"060_kitchenpot": R(7)}},
    "place_bread_basket": {"primary": {"075_bread": [0, 1, 3, 5, 6]}, "secondary": {"076_breadbasket": R(5)}},
    "click_bell": {"primary": {"050_bell": [0, 1]}, "secondary": {}},
    "press_stapler": {"primary": {"048_stapler": R(7)}, "secondary": {}},
    "beat_block_hammer": {"primary": {"020_hammer": [0]}, "secondary": {}},
}


def _rank(cat: str, i: int) -> str:
    return hashlib.sha1(f"l3d-instance-split-v1:{cat}:{i}".encode()).hexdigest()


def build_split(frac: float = 0.25) -> Dict[str, Dict[str, List[int]]]:
    cats: Dict[str, set] = {}
    pinned: Dict[str, set] = {}  # ids a task uses as its only instance of a category: never held out
    for t in TASK_OBJECTS.values():
        for grp in ("primary", "secondary"):
            for c, ids in t[grp].items():
                if len(ids) == 1:
                    pinned.setdefault(c, set()).update(ids)
    for t in TASK_OBJECTS.values():
        for grp in ("primary", "secondary"):
            for c, ids in t[grp].items():
                cats.setdefault(c, set()).update(ids)
    out = {}
    for c, ids in sorted(cats.items()):
        ids = sorted(ids)
        n = len(ids)
        k = 0 if n < 2 else max(1, int(round(frac * n)))
        if n == 2:
            k = 1  # 050_bell: one of two ids
        ranked = sorted([i for i in ids if i not in pinned.get(c, ())], key=lambda i: _rank(c, i))
        held = sorted(ranked[:k])
        out[c] = {"train": [i for i in ids if i not in held], "heldout": held}
    return out


_SPLIT = None


def split() -> Dict[str, Dict[str, List[int]]]:
    global _SPLIT
    if _SPLIT is None:
        _SPLIT = build_split()
    return _SPLIT


def episode_level(task: str, used: Dict[str, List[int]]) -> str:
    """used: {category: [ids used this episode]} (all objects). Returns 'L1' (primary held out),
    'L0' (all train), or 'excluded' (secondary-only held out: neither train nor L1)."""
    sp, spec = split(), TASK_OBJECTS[task]
    for c, ids in used.items():
        if c in spec["primary"] and any(i in sp[c]["heldout"] for i in ids):
            return "L1"
    for c, ids in used.items():
        if c in sp and any(i in sp[c]["heldout"] for i in ids):
            return "excluded"
    return "L0"


def write_yaml(path: str) -> None:
    import yaml
    sp = split()
    doc = {"version": 1, "frac": 0.25, "method": "sha1 rank per category, see l3d/labels/instances.py",
           "categories": sp,
           "tasks": {t: {"primary": list(v["primary"]), "secondary": list(v["secondary"]),
                         "l1_available": any(len(sp[c]["heldout"]) > 0 and len(sp[c]["train"]) > 0
                                             and len(v["primary"][c]) > 1 for c in v["primary"])}
                     for t, v in TASK_OBJECTS.items()}}
    with open(path, "w") as f:
        yaml.safe_dump(doc, f, sort_keys=False)


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    write_yaml(os.path.join(root, "configs", "instance_split.yaml"))
    for c, v in split().items():
        print(c, v)
