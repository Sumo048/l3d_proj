"""D3: planner P (robust, round-2 code) on the arm-corrected L0 VLM plans, full (depth lift) vs 2D-only, per task,
paired by seed, next to P (same code) on oracle specs (A2 round 2). Gate status from results/a2/a2_L0.json.

  python scripts/d3_summary.py [--out results/d3]
"""
import argparse
import json
import os

import numpy as np

D = os.environ.get("L3D_DATA", "/work/hdd/bjmd/sbhattacharya5/l3d")
R = os.path.join(D, "results", "ev" + "al")
TASKS = ["move_can_pot", "place_bread_basket", "pick_diverse_bottles", "beat_block_hammer"]


def load(p):
    out = {}
    if os.path.exists(p):
        for l in open(p):
            if l.strip():
                r = json.loads(l)
                if r.get("valid", True):
                    out[int(r["seed"])] = r
    return out


def boot(d, n=2000, seed=0):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/d3")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    gate = {}
    gp = os.path.join(os.path.dirname(a.out.rstrip("/")) or ".", "a2", "a2_L0.json")
    if os.path.exists(gp):
        gate = {t: v.get("gate") for t, v in json.load(open(gp)).items()}
    L = ["| task | A2 gate | P oracle (round 2) | P full (lift) | P 2D only | full − 2D, paired |", "|---|---|---|---|---|---|"]
    all_d, summ = [], {}
    for t in TASKS:
        o = load(f"{R}/a2_L0/P_{t}.jsonl")
        f, d2 = load(f"{R}/d3_L0/P_full_{t}.jsonl"), load(f"{R}/d3_L0/P_2d_{t}.jsonl")
        common = sorted(set(f) & set(d2))
        diff = [int(f[s]["success"]) - int(d2[s]["success"]) for s in common]
        all_d += diff
        fs, ds = sum(f[s]["success"] for s in common), sum(d2[s]["success"] for s in common)
        os_ = f"{sum(r['success'] for r in o.values())}/{len(o)}"
        g = gate.get(t)
        summ[t] = dict(full=[fs, len(common)], two_d=[ds, len(common)], oracle=os_, gate=g)
        L.append(f"| {t} | {'-' if g is None else ('PASS' if g else 'fail')} | {os_} | {fs}/{len(common)} | {ds}/{len(common)} | "
                 f"{fs - ds:+d} ({len(common)} seeds) |")
    if all_d:
        lo, hi = boot(all_d)
        L.append(f"| **all 4** | | | {sum(v['full'][0] for v in summ.values())}/{len(all_d)} | "
                 f"{sum(v['two_d'][0] for v in summ.values())}/{len(all_d)} | "
                 f"{100 * np.mean(all_d):+.1f} pts [{100 * lo:+.1f}, {100 * hi:+.1f}] |")
        summ["_all"] = dict(n=len(all_d), mean_diff=float(np.mean(all_d)), ci95=[lo, hi])
    md = ("## D3: lift vs 2D on the A2 tasks (L0, screening)\n\n"
          "Planner P with the A2 round-2 code on the arm-corrected L0 VLM plans; seeds paired across arms. "
          "Only tasks that pass the A2 gate (P on oracle specs ≥70%) count as repaired.\n\n" + "\n".join(L) + "\n")
    open(os.path.join(a.out, "d3_L0.md"), "w").write(md)
    json.dump(summ, open(os.path.join(a.out, "d3_L0.json"), "w"), indent=1)
    print(md)


if __name__ == "__main__":
    main()
