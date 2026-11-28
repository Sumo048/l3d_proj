"""B1: success vs contact noise, paired across noise levels on the same (task, seed) units.

  python scripts/b1_degradation.py $L3D_DATA/results/eval/b1/*.jsonl --out_prefix results/eval/b1/b1_degradation

For each (level, executor): success at every noise level and the paired drop vs 0 cm (bootstrap over units),
restricted to units valid at every noise level that executor ran. If several executors are present, also the
paired difference of their drops (H2: L-geom degrades more slowly than P / L-blind). Pooled over tasks.
Uses l3d.eval.aggregate's loader, dedup and bootstrap so the numbers match its conventions.
"""
from __future__ import annotations

import argparse
from collections import defaultdict

import numpy as np

from l3d.eval.aggregate import bootstrap_ci, dedup, load_rows, paired_diff_ci, write_csv


def _fmt(p, lo, hi):
    return f"{100 * p:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out_prefix", default=None)
    ap.add_argument("--n_boot", type=int, default=10000)
    a = ap.parse_args(argv)
    rows = [r for r in dedup(load_rows(a.files)) if r.get("fields", "all") == "all" and r["executor"] != "E"]
    # succ[level][executor][noise][(task, seed)] = 0/1 ; invalid[level][(task, seed)] if invalid at any noise/executor
    succ = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    invalid = defaultdict(set)
    for r in rows:
        u = (r["task"], int(r["seed"]))
        if not r.get("valid", True):
            invalid[r["level"]].add(u)
            continue
        succ[r["level"]][r["executor"]][float(r.get("noise_cm", 0))][u] = float(bool(r["success"]))
    rate_rows, drop_rows, dd_rows = [], [], []
    for lv in sorted(succ):
        drops = {}
        for ex in sorted(succ[lv]):
            by_n = succ[lv][ex]
            noises = sorted(by_n)
            units = set.intersection(*(set(by_n[n]) for n in noises)) - invalid[lv]
            units = sorted(units)
            if not units or 0.0 not in by_n:
                continue
            base = np.array([by_n[0.0][u] for u in units])
            drops[ex] = {}
            for n in noises:
                v = np.array([by_n[n][u] for u in units])
                p, lo, hi = bootstrap_ci(v, a.n_boot)
                rate_rows.append(dict(level=lv, executor=ex, noise_cm=n, n=len(units),
                                      n_tasks=len({u[0] for u in units}), success=p, ci_lo=lo, ci_hi=hi))
                if n > 0:
                    d, dlo, dhi = paired_diff_ci(v, base, a.n_boot)
                    drop_rows.append(dict(level=lv, executor=ex, noise_cm=n, n=len(units), diff_vs_0=d,
                                          ci_lo=dlo, ci_hi=dhi, excludes_zero=bool(dlo > 0 or dhi < 0)))
                    drops[ex][n] = {u: by_n[n][u] - by_n[0.0][u] for u in units}
        exs = sorted(drops)
        for i in range(len(exs)):
            for j in range(i + 1, len(exs)):
                ea, eb = exs[i], exs[j]
                for n in sorted(set(drops[ea]) & set(drops[eb])):
                    shared = sorted(set(drops[ea][n]) & set(drops[eb][n]))
                    if not shared:
                        continue
                    d, lo, hi = paired_diff_ci(np.array([drops[ea][n][u] for u in shared]),
                                               np.array([drops[eb][n][u] for u in shared]), a.n_boot)
                    dd_rows.append(dict(level=lv, a=ea, b=eb, noise_cm=n, n_paired=len(shared),
                                        drop_a_minus_drop_b=d, ci_lo=lo, ci_hi=hi,
                                        excludes_zero=bool(lo > 0 or hi < 0)))
    md = ["### Success % vs contact noise [95% bootstrap CI], units valid at every noise level\n",
          "| level | executor | noise_cm | n | n_tasks | success |", "|---|---|---|---|---|---|"]
    md += [f"| {r['level']} | {r['executor']} | {r['noise_cm']} | {r['n']} | {r['n_tasks']} | "
           f"{_fmt(r['success'], r['ci_lo'], r['ci_hi'])} |" for r in rate_rows]
    md += ["\n### Paired change vs 0 cm, percentage points [95% CI]\n",
           "| level | executor | noise_cm | n | change | CI excludes 0 |", "|---|---|---|---|---|---|"]
    md += [f"| {r['level']} | {r['executor']} | {r['noise_cm']} | {r['n']} | "
           f"{_fmt(r['diff_vs_0'], r['ci_lo'], r['ci_hi'])} | {'yes' if r['excludes_zero'] else 'no'} |"
           for r in drop_rows]
    if dd_rows:
        md += ["\n### Difference of changes (a - b), percentage points [95% CI]\n",
               "| level | a | b | noise_cm | n_paired | diff | CI excludes 0 |", "|---|---|---|---|---|---|---|"]
        md += [f"| {r['level']} | {r['a']} | {r['b']} | {r['noise_cm']} | {r['n_paired']} | "
               f"{_fmt(r['drop_a_minus_drop_b'], r['ci_lo'], r['ci_hi'])} | {'yes' if r['excludes_zero'] else 'no'} |"
               for r in dd_rows]
    text = "\n".join(md) + "\n"
    if a.out_prefix:
        write_csv(a.out_prefix + "_rates.csv", rate_rows)
        write_csv(a.out_prefix + "_drops.csv", drop_rows)
        write_csv(a.out_prefix + "_dd.csv", dd_rows)
        with open(a.out_prefix + ".md", "w") as f:
            f.write(text)
    print(text)


if __name__ == "__main__":
    main()
