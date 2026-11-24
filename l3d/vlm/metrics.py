"""3D error of VLM plans vs oracle plans, per spec field. Both are lists of ContactEvent in the same base frame.

  python -m l3d.vlm.metrics --pred plans.jsonl --oracle oracle.jsonl   (oracle jsonl: {"frame_id":..,"events":[..]})

Events are matched by order within a frame; a pair is "matched" only if skill and arm agree (else counted as a
structure error: skill/arm mismatch or different event count).
Errors: centre (m), fingers (m; best of the two assignments, mean of the two), closing-axis angle (deg, undirected
axis), approach angle (deg), target (m).
"""
from __future__ import annotations

import argparse
import json
import math
from typing import Dict, List, Sequence

import numpy as np

from l3d.events import ContactEvent


def _ang(a, b, undirected=False) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    if undirected:
        c = abs(c)
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def event_errors(p: ContactEvent, g: ContactEvent) -> Dict[str, float]:
    e: Dict[str, float] = {}
    e["centre"] = float(np.linalg.norm(np.array(p.centre) - np.array(g.centre)))
    if len(p.contact_points) == 2 and len(g.contact_points) == 2:
        P, G = np.array(p.contact_points), np.array(g.contact_points)
        d1 = np.linalg.norm(P - G, axis=1).mean()
        d2 = np.linalg.norm(P - G[::-1], axis=1).mean()
        e["fingers"] = float(min(d1, d2))
        e["closing_axis_deg"] = _ang(P[1] - P[0], G[1] - G[0], undirected=True)
    if p.mask.get("approach_dir") and g.mask.get("approach_dir"):
        e["approach_deg"] = _ang(p.approach_dir, g.approach_dir)
    if p.target_point is not None and g.target_point is not None:
        e["target"] = float(np.linalg.norm(np.array(p.target_point) - np.array(g.target_point)))
    return e


def plan_errors(pred: Sequence[ContactEvent], gt: Sequence[ContactEvent]) -> Dict[str, object]:
    out: Dict[str, object] = dict(n_pred=len(pred), n_gt=len(gt), structure_ok=len(pred) == len(gt), pairs=[])
    for p, g in zip(pred, gt):
        match = p.skill == g.skill and p.arm == g.arm
        rec = dict(skill_gt=g.skill, skill_pred=p.skill, arm_ok=p.arm == g.arm, match=match)
        if match:
            rec.update(event_errors(p, g))
        out["pairs"].append(rec)
    return out


def aggregate(per_plan: List[Dict[str, object]]) -> Dict[str, Dict[str, float]]:
    vals: Dict[str, List[float]] = {}
    n_pairs = n_match = 0
    for pe in per_plan:
        for r in pe["pairs"]:
            n_pairs += 1
            n_match += bool(r["match"])
            for k, v in r.items():
                if k.endswith(("deg",)) or k in ("centre", "fingers", "target"):
                    vals.setdefault(k, []).append(v)
    agg = {k: dict(n=len(v), median=float(np.median(v)), mean=float(np.mean(v)), p90=float(np.percentile(v, 90)))
           for k, v in vals.items()}
    if "centre" in vals:
        c = np.array(vals["centre"])
        agg["centre"].update({f"frac_le_{int(t * 1000)}mm": float((c <= t).mean()) for t in (0.01, 0.02, 0.04)})
    agg["_structure"] = dict(pairs=n_pairs, matched=n_match, plans=len(per_plan),
                             count_ok=sum(bool(p["structure_ok"]) for p in per_plan))
    return agg


def _load(path: str) -> Dict[str, List[ContactEvent]]:
    d = {}
    for l in open(path):
        if l.strip():
            r = json.loads(l)
            d[r["frame_id"]] = [ContactEvent.from_dict(e) for e in r["events"]]
    return d


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--oracle", required=True)
    a = ap.parse_args(argv)
    P, G = _load(a.pred), _load(a.oracle)
    per = [plan_errors(P[k], G[k]) for k in P if k in G]
    print(json.dumps(aggregate(per), indent=1))


if __name__ == "__main__":
    main()
