"""C3: 3D error of VLM contact specs per arm (full = pointer + depth lift, nolift = VLM writes 3D, 2d = pointer pixels
on the table plane) vs oracle events, per field, with paired bootstrap CIs over frames.

  python -m l3d.vlm.spec_error --level L0 --out $L3D_DATA/results/c3

Frames: every first frame with a VLM plan in all three arms AND an oracle label (env seed = SEED_BASE[level] + s).
Plans: the arm-corrected copies (<task>_<level>_armfix*, see l3d.vlm.armfix); the raw arm accuracy of the
original plans is reported too. Events are matched by order within a frame; geometric errors are computed wherever
the skill agrees (all points are in the one shared robot base frame, so the arm choice is scored separately). Reported per arm: plan coverage, event-count agreement, arm-choice accuracy, skill agreement, and per
field (centre, fingers, target, approach) median / mean / fraction within 2 and 5 cm.
Paired comparison (full vs nolift, full vs 2d): per field, frames where both arms have a matched event at the same
index; the statistic is the difference of per-frame mean errors (other - full, so > 0 means the lift helps);
95% CI by bootstrap over frames (2000 resamples, seed 0). The "success" proxy: a spec is "executable-close" when
every matched event's centre (and target, if any) is within 2 cm of the oracle and arm/skill/count all agree.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Dict, List, Optional

import numpy as np

from l3d.events import ContactEvent
from l3d.vlm.metrics import event_errors

L3D_DATA = os.environ.get("L3D_DATA", "/work/hdd/bjmd/sbhattacharya5/l3d")
SEED_BASE = {"L0": 100000, "L1": 200000, "L2": 300000}
ARMS = {"full": "", "nolift": "_nolift", "2d": "_2d"}
FIELDS = ("centre", "fingers", "target", "approach_deg")
CLOSE_M = 0.02


def load_plans(path: str) -> Dict[str, dict]:
    out = {}
    if os.path.exists(path):
        for l in open(path):
            if l.strip():
                r = json.loads(l)
                out[r["frame_id"]] = r  # last record wins (same as the rollout)
    return out


def oracle_events(task: str, level: str, s: int) -> Optional[List[ContactEvent]]:
    p = os.path.join(L3D_DATA, "data", "labels", task, level, f"ep_{SEED_BASE[level] + s:07d}.json")
    if not os.path.exists(p):
        return None
    return [ContactEvent.from_dict(e) for e in json.load(open(p))["events"]]


def frame_record(task: str, fid: str, rec: Optional[dict], gt: List[ContactEvent]) -> dict:
    """Per-frame summary for one arm."""
    if rec is None or rec.get("status") != "ok":
        return dict(task=task, frame=fid, ok=False)
    pred = [ContactEvent.from_dict(e) for e in rec["events"]]
    pairs = []
    for p, g in zip(pred, gt):
        pr = dict(skill_gt=g.skill, skill_pred=p.skill, arm_ok=p.arm == g.arm, match=p.skill == g.skill)
        if pr["match"]:
            pr.update(event_errors(p, g))
        pairs.append(pr)
    out = dict(task=task, frame=fid, ok=True, count_ok=len(pred) == len(gt),
               arm_ok=all(p["arm_ok"] for p in pairs) and bool(pairs),
               skill_ok=all(p["skill_gt"] == p["skill_pred"] for p in pairs) and bool(pairs),
               pairs=pairs)
    for f in FIELDS:
        v = [p[f] for p in pairs if p.get("match") and f in p]
        out[f] = float(np.mean(v)) if v else None
    close = out["count_ok"] and out["arm_ok"] and out["skill_ok"] and all(
        p.get("centre", 1) <= CLOSE_M and p.get("target", 0) <= CLOSE_M for p in pairs)
    out["close"] = bool(close)
    return out


def boot_ci(d: np.ndarray, n: int = 2000, seed: int = 0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    m = d[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def summarise(recs: List[dict]) -> dict:
    ok = [r for r in recs if r["ok"]]
    s = dict(frames=len(recs), plan_ok=len(ok),
             count_ok=float(np.mean([r["count_ok"] for r in ok])) if ok else None,
             arm_ok=float(np.mean([r["arm_ok"] for r in ok])) if ok else None,
             skill_ok=float(np.mean([r["skill_ok"] for r in ok])) if ok else None,
             close_2cm=float(np.mean([r["close"] for r in recs])) if recs else None)
    for f in FIELDS:
        v = np.array([p[f] for r in ok for p in r["pairs"] if p.get("match") and f in p], float)
        if len(v):
            d = dict(n=int(len(v)), median=float(np.median(v)), mean=float(v.mean()))
            if f != "approach_deg":
                d.update(le_2cm=float((v <= 0.02).mean()), le_5cm=float((v <= 0.05).mean()))
            s[f] = d
    return s


def paired(a: List[dict], b: List[dict], field: str) -> Optional[dict]:
    """b - a per frame (a = full); frames where both have the field."""
    bm = {(r["task"], r["frame"]): r for r in b}
    d = []
    for r in a:
        o = bm.get((r["task"], r["frame"]))
        if r.get(field) is not None and o is not None and o.get(field) is not None:
            d.append(o[field] - r[field])
    if len(d) < 3:
        return None
    d = np.array(d)
    lo, hi = boot_ci(d)
    return dict(n=len(d), mean_diff=float(d.mean()), median_diff=float(np.median(d)), ci95=[lo, hi])


def paired_rate(a: List[dict], b: List[dict], key: str) -> Optional[dict]:
    bm = {(r["task"], r["frame"]): r for r in b}
    d = np.array([float(bool(bm[(r["task"], r["frame"])].get(key))) - float(bool(r.get(key)))
                  for r in a if (r["task"], r["frame"]) in bm])
    if not len(d):
        return None
    lo, hi = boot_ci(d)
    return dict(n=len(d), mean_diff=float(d.mean()), ci95=[lo, hi])


def raw_arm_accuracy(level: str, tasks) -> Dict[str, float]:
    """First-event arm agreement of the ORIGINAL (uncorrected) plans."""
    out = {}
    for a, suf in ARMS.items():
        n = k = 0
        for t in tasks:
            for fid, r in load_plans(os.path.join(L3D_DATA, "cache", "vlm_plans", f"{t}_{level}{suf}.jsonl")).items():
                gt = oracle_events(t, level, int(fid.split("_s")[1]))
                if gt and r.get("status") == "ok" and r["events"]:
                    n += 1
                    k += r["events"][0]["arm"] == gt[0].arm
        out[a] = k / n if n else None
    return out


def run(level: str):
    per_arm: Dict[str, List[dict]] = {a: [] for a in ARMS}
    tasks = sorted(os.listdir(os.path.join(L3D_DATA, "cache", "first_frames")))
    for t in tasks:
        plans = {a: load_plans(os.path.join(L3D_DATA, "cache", "vlm_plans", f"{t}_{level}_armfix{suf}.jsonl"))
                 for a, suf in ARMS.items()}
        for fd in sorted(glob.glob(os.path.join(L3D_DATA, "cache", "first_frames", t, level, f"{level}_s*"))):
            fid = os.path.basename(fd)
            gt = oracle_events(t, level, int(fid.split("_s")[1]))
            if gt is None:
                continue
            for a in ARMS:
                per_arm[a].append(frame_record(t, fid, plans[a].get(fid), gt))
    summary = {a: summarise(r) for a, r in per_arm.items()}
    for a, v in raw_arm_accuracy(level, tasks).items():
        summary[a]["arm_ok_raw"] = v
    per_task = {a: {t: summarise([r for r in per_arm[a] if r["task"] == t]) for t in tasks} for a in ARMS}
    comp = {}
    for other in ("nolift", "2d"):
        c = {f: paired(per_arm["full"], per_arm[other], f) for f in FIELDS}
        c["close_2cm"] = paired_rate(per_arm["full"], per_arm[other], "close")
        c["arm_ok"] = paired_rate(per_arm["full"], per_arm[other], "arm_ok")
        comp[f"{other}_minus_full"] = c
    return per_arm, summary, per_task, comp


def fmt_cm(d):
    return "-" if not d else f"{100 * d['median']:.1f} / {100 * d['mean']:.1f} ({100 * d['le_2cm']:.0f}%)"


def markdown(summary, per_task, comp, level) -> str:
    L = [f"## C3: VLM contact-spec 3D error vs oracle ({level}, screening)", "",
         "Median / mean error in cm (share within 2 cm). Errors on events whose skill matches the oracle (one shared base frame; arm scored separately). Arm-corrected plans (l3d.vlm.armfix).", "",
         "| arm | frames | event count ok | arm choice ok (raw → corrected) | skill ok | centre | fingers | target | approach (deg, median) | spec within 2 cm |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for a, s in summary.items():
        ap = s.get("approach_deg")
        L.append(f"| {a} | {s['frames']} | {100 * s['count_ok']:.0f}% | {100 * s['arm_ok_raw']:.0f}% → {100 * s['arm_ok']:.0f}% | "
                 f"{100 * s['skill_ok']:.0f}% | {fmt_cm(s.get('centre'))} | {fmt_cm(s.get('fingers'))} | "
                 f"{fmt_cm(s.get('target'))} | {ap['median']:.0f} | {100 * s['close_2cm']:.0f}% |"
                 if ap else f"| {a} | {s['frames']} | ... |")
    L += ["", "Paired difference, other arm minus full (> 0: the depth lift is more accurate), mean over frames, 95% bootstrap CI:", "",
          "| comparison | centre (cm) | fingers (cm) | target (cm) | approach (deg) | spec within 2 cm (pts) | arm choice (pts) |",
          "|---|---|---|---|---|---|---|"]
    for k, c in comp.items():
        def cell(x, scale, unit=""):
            if not x:
                return "-"
            lo, hi = sorted((scale * x['ci95'][0], scale * x['ci95'][1]))
            return f"{scale * x['mean_diff']:+.1f} [{lo:+.1f}, {hi:+.1f}] (n={x['n']})"
        L.append(f"| {k.replace('_minus_full', '')} − full | {cell(c['centre'], 100)} | {cell(c['fingers'], 100)} | "
                 f"{cell(c['target'], 100)} | {cell(c['approach_deg'], 1)} | {cell(c['close_2cm'], -100)} | {cell(c['arm_ok'], -100)} |")
    L += ["", "(For the last two columns the sign is flipped: > 0 means full is better.)", "",
          "Per task, centre error median cm (full / nolift / 2d):", "", "| task | full | nolift | 2d |", "|---|---|---|---|"]
    for t in per_task["full"]:
        cells = []
        for a in ARMS:
            c = per_task[a][t].get("centre")
            cells.append("-" if not c else f"{100 * c['median']:.1f}")
        L.append(f"| {t} | " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="L0")
    ap.add_argument("--out", default=os.path.join(L3D_DATA, "results", "c3"))
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    per_arm, summary, per_task, comp = run(a.level)
    with open(os.path.join(a.out, f"spec_error_{a.level}_frames.jsonl"), "w") as f:
        for arm, recs in per_arm.items():
            for r in recs:
                f.write(json.dumps(dict(arm=arm, **r)) + "\n")
    json.dump(dict(summary=summary, per_task=per_task, paired=comp),
              open(os.path.join(a.out, f"spec_error_{a.level}.json"), "w"), indent=1)
    md = markdown(summary, per_task, comp, a.level)
    open(os.path.join(a.out, f"spec_error_{a.level}.md"), "w").write(md)
    print(md)


if __name__ == "__main__":
    main()
