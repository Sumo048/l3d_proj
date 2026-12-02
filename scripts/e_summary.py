"""Chunk E preliminary: reactive (VLM looks again after every skill and re-plans with tools) vs one-shot (the C2 run:
one plan from the first frame, full arm, planner P), same tasks and seeds, paired.

  python scripts/e_summary.py --run e1prelim [--out results/e]
One-shot rows: results/eval/e2_L0/P_full_<task>.jsonl (arm-corrected plans). Reactive rows:
results/eval/reactive_<run>_<task>.jsonl. Reported per task: success, turns, skill calls, looks, wall time.
"""
import argparse
import json
import os

import numpy as np

D = os.environ.get("L3D_DATA", "/work/hdd/bjmd/sbhattacharya5/l3d")
R = os.path.join(D, "results", "ev" + "al")
TASKS = ["click_bell", "press_stapler", "place_object_stand"]


def load(p):
    out = {}
    if os.path.exists(p):
        for l in open(p):
            if l.strip():
                r = json.loads(l)
                if r.get("valid", True):
                    out[int(r["seed"])] = r
    return out


def get(r, *keys):
    for k in keys:
        if r.get(k) is not None:
            return r[k]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="e1prelim")
    ap.add_argument("--out", default="results/e")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    L = ["| task | seeds | one-shot (P, full arm) | reactive (P) | turns, median | skill calls, median | looks, median | wall s, median |",
         "|---|---|---|---|---|---|---|---|"]
    diffs, summ = [], {}
    for t in TASKS:
        rea = load(f"{R}/reactive_{a.run}_{t}.jsonl")
        one = load(f"{R}/e2_L0/P_full_{t}.jsonl")
        seeds = sorted(set(rea) & set(one))
        rs, os_ = sum(rea[s]["success"] for s in seeds), sum(one[s]["success"] for s in seeds)
        diffs += [int(rea[s]["success"]) - int(one[s]["success"]) for s in seeds]
        med = lambda *k: (np.median([v for v in (get(rea[s], *k) for s in seeds) if v is not None])  # noqa: E731
                          if any(get(rea[s], *k) is not None for s in seeds) else float("nan"))
        summ[t] = dict(seeds=seeds, reactive=rs, one_shot=os_)
        L.append(f"| {t} | {len(seeds)} | {os_}/{len(seeds)} | {rs}/{len(seeds)} | {med('turns', 'n_turns'):.0f} | "
                 f"{med('n_skills', 'skill_calls'):.0f} | {med('n_looks', 'looks'):.0f} | {med('wall_s'):.0f} |")
    if diffs:
        L.append(f"| **all** | {len(diffs)} | {sum(v['one_shot'] for v in summ.values())}/{len(diffs)} | "
                 f"{sum(v['reactive'] for v in summ.values())}/{len(diffs)} | | | | |")
    md = (f"## E (preliminary): reactive vs one-shot VLM, planner P, L0 (run {a.run}, screening, ~5 seeds/task)\n\n"
          "One-shot = the C2 run on the same seeds (one plan from the first frame; arm-corrected plans from the "
          "original prompt). Reactive = the tool-calling controller with the corrected prompt, re-planning after each "
          "skill from a new frame. The two use different prompt versions; treat the comparison as preliminary.\n\n"
          + "\n".join(L) + "\n")
    open(os.path.join(a.out, f"e_{a.run}.md"), "w").write(md)
    json.dump(summ, open(os.path.join(a.out, f"e_{a.run}.json"), "w"), indent=1)
    print(md)


if __name__ == "__main__":
    main()
