"""Oracle event plans per episode seed (used by track C eval and for P-replay in the label test)."""
from __future__ import annotations

import json
import os
from typing import List

from l3d.events import ContactEvent

L3D_DATA = os.environ.get("L3D_DATA", "/work/hdd/bjmd/sbhattacharya5/l3d")
DEFAULT_ROOT = os.path.join(L3D_DATA, "data", "labels")


def plan_path(task: str, seed: int, level: str, root: str = DEFAULT_ROOT) -> str:
    return os.path.join(root, task, level, f"ep_{seed:07d}.json")


def get_plan(task: str, seed: int, level: str, root: str = DEFAULT_ROOT, generate: bool = True) -> List[ContactEvent]:
    """Ordered oracle ContactEvents (base frame, meta kept; call l3d.events.strip_meta before executing).

    Reads the cached label sidecar; if missing and `generate`, runs the expert once for this seed
    (needs the robotwin env and a GPU; no depth, ~tens of seconds) and caches it. Raises if the seed is not
    a valid episode for `level` (expert failed / wrong instance level)."""
    p = plan_path(task, seed, level, root)
    if not os.path.exists(p):
        if not generate:
            raise FileNotFoundError(p)
        from l3d.labels.generate import run_episode, save_episode
        side, res = run_episode(task, seed, level, depth=False)
        if side is None:
            raise RuntimeError(f"no oracle plan for {task} seed {seed} level {level}: {str(res)[:200]}")
        save_episode(os.path.dirname(p), seed, side, res)
    with open(p) as f:
        side = json.load(f)
    return [ContactEvent.from_dict(e) for e in side["events"]]
