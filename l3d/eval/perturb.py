"""Plan perturbation (contact noise) and field ablation. Track C.

Pure numpy/python. Deterministic: the perturbed plan depends only on (plan, seed, noise_cm,
fields), never on the executor, so every executor sees the identical perturbed plan.

Noise model: for every grasp/press event, ONE offset vector with uniformly random direction and
exactly `noise_cm` centimetres of length is added to all of that event's contact points (so the
contact-centre error is exactly `noise_cm`; finger separation / closing axis is unchanged).
place/move events carry no landing contact (their contact_points are the held-object point), and
target_point/approach_dir are never perturbed here (optional `target_noise_cm`).
"""
from __future__ import annotations

import math
from typing import List, Optional

import numpy as np

from l3d.events import ContactEvent, MASK_KEYS

NOISY_SKILLS = ("grasp", "press")

# cumulative field ablation levels (BRIEF §9); "all" = nothing removed (incl. waypoints)
FIELD_LEVELS = ("centre", "approach", "closing", "target", "all")


def _rng(seed: int, noise_cm: float, event_index: int, salt: int) -> np.random.Generator:
    return np.random.default_rng([int(seed), int(round(noise_cm * 1000)), int(event_index), salt, 0xC0DE])


def random_unit(rng: np.random.Generator) -> np.ndarray:
    v = rng.normal(size=3)
    n = np.linalg.norm(v)
    while n < 1e-8:
        v = rng.normal(size=3)
        n = np.linalg.norm(v)
    return v / n


def perturb_plan(plan: List[ContactEvent], seed: int, noise_cm: float,
                 target_noise_cm: float = 0.0) -> List[ContactEvent]:
    """Return a new plan with contact noise applied. noise_cm == 0 returns an equal copy."""
    out = []
    for i, ev in enumerate(plan):
        d = ev.to_dict()
        if noise_cm > 0 and ev.skill in NOISY_SKILLS:
            off = random_unit(_rng(seed, noise_cm, i, 1)) * (noise_cm / 100.0)
            d["contact_points"] = [[float(p[k] + off[k]) for k in range(3)] for p in ev.contact_points]
        if target_noise_cm > 0 and ev.target_point is not None:
            off = random_unit(_rng(seed, target_noise_cm, i, 2)) * (target_noise_cm / 100.0)
            d["target_point"] = [float(ev.target_point[k] + off[k]) for k in range(3)]
        out.append(ContactEvent.from_dict(d))
    return out


def apply_fields(plan: List[ContactEvent], fields: str = "all") -> List[ContactEvent]:
    """Field ablation by mask. fields in FIELD_LEVELS (cumulative):
    centre  -> contact centre only; approach -> +approach_dir; closing -> +closing axis (2 pts);
    target  -> +target_point; all -> unchanged (also keeps waypoints).
    Masked-out values are physically removed (not just flagged) so executors cannot leak them."""
    if fields not in FIELD_LEVELS:
        raise ValueError(f"fields must be one of {FIELD_LEVELS}, got {fields!r}")
    if fields == "all":
        return [ContactEvent.from_dict(e.to_dict()) for e in plan]
    lvl = FIELD_LEVELS.index(fields)
    out = []
    for ev in plan:
        d = ev.to_dict()
        mask = {k: False for k in MASK_KEYS}
        has_close = bool(ev.mask.get("closing_axis")) and len(ev.contact_points) == 2
        if lvl >= 1 and ev.mask.get("approach_dir", True):
            mask["approach_dir"] = True
        else:
            d["approach_dir"] = [0.0, 0.0, 0.0]
        if lvl >= 2 and has_close:
            mask["closing_axis"] = True
        else:
            d["contact_points"] = [list(map(float, ev.centre))]
        if lvl >= 3 and ev.target_point is not None and ev.mask.get("target_point", False):
            mask["target_point"] = True
        else:
            d["target_point"] = None
        d["waypoints"] = []
        d["mask"] = mask
        out.append(ContactEvent.from_dict(d))
    return out


def make_eval_plan(plan: List[ContactEvent], seed: int, noise_cm: float = 0.0, fields: str = "all",
                   target_noise_cm: float = 0.0) -> List[ContactEvent]:
    """Order: noise first (on the full oracle plan), then field mask. meta stripped by caller via
    l3d.events.strip_meta (rollout does this last, right before handing to an executor)."""
    return apply_fields(perturb_plan(plan, seed, noise_cm, target_noise_cm), fields)
