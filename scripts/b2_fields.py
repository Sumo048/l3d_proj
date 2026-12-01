"""B2: field ablation of one executor, paired across field levels on the same (task, seed) units.

  python scripts/b2_fields.py $L3D_DATA/results/eval/b2/*.jsonl $L3D_DATA/results/eval/b1/L0_*_L-geom_n0.jsonl \
      --executor L-geom --out_prefix results/eval/b2/b2_fields

Levels are cumulative (l3d.eval.perturb.FIELD_LEVELS): centre, +approach, +closing, +target, all (= the B1 0 cm cell).
Each level is treated as its own "executor" so l3d.eval.aggregate pairs them on shared units; a unit invalid at
any level is dropped from every level. Reports success per level and the paired gain of each step over the previous.
"""
from __future__ import annotations

import argparse

from l3d.eval.aggregate import _fmt, build_tables, load_rows, write_csv
from l3d.eval.perturb import FIELD_LEVELS


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--executor", default="L-geom")
    ap.add_argument("--level", default="L0")
    ap.add_argument("--out_prefix", default=None)
    ap.add_argument("--n_boot", type=int, default=10000)
    a = ap.parse_args(argv)
    rows = []
    for r in load_rows(a.files):
        if (r["executor"] != a.executor or r["level"] != a.level or float(r.get("noise_cm", 0)) != 0.0
                or r.get("plan_source", "oracle") != "oracle"):
            continue
        r = dict(r, executor=f"{a.executor}|{r.get('fields', 'all')}", fields="all")
        rows.append(r)
    lvl = {f"{a.executor}|{f}": i for i, f in enumerate(FIELD_LEVELS)}
    out_rates, out_steps, md = [], [], []
    for per_task in (False, True):
        rr, dr = build_tables(rows, ("level",), a.n_boot, per_task)
        rr.sort(key=lambda r: (r.get("task", ""), lvl[r["executor"]]))
        steps = []
        for d in dr:
            ia, ib = lvl[d["a"]], lvl[d["b"]]
            if abs(ia - ib) != 1:
                continue
            sign = 1 if ia > ib else -1  # report (next level) - (previous level)
            lo, hi = sorted((sign * d["ci_lo"], sign * d["ci_hi"]))
            steps.append(dict({k: d[k] for k in d if k in ("level", "task")},
                              step=f"{d['b' if sign == 1 else 'a'].split('|')[1]} -> {d['a' if sign == 1 else 'b'].split('|')[1]}",
                              n_paired=d["n_paired"], gain=sign * d["diff"], ci_lo=lo, ci_hi=hi,
                              excludes_zero=d["excludes_zero"]))
        steps.sort(key=lambda s: (s.get("task", ""), FIELD_LEVELS.index(s["step"].split(" -> ")[1])))
        out_rates += [dict(r, task=r.get("task", "ALL")) for r in rr]
        out_steps += [dict(st, task=st.get("task", "ALL")) for st in steps]
        title = "per task" if per_task else "pooled over tasks"
        md.append(f"### {a.executor} success % by field level, {a.level}, 0 cm, oracle ({title}) [95% CI]\n")
        md.append("| " + ("task | " if per_task else "") + "fields | n | success |")
        md.append("|" + "---|" * (4 if per_task else 3))
        for r in rr:
            md.append("| " + (f"{r['task']} | " if per_task else "") + f"{r['executor'].split('|')[1]} | {r['n']} | "
                      + _fmt(r["success"], r["ci_lo"], r["ci_hi"]) + " |")
        md.append(f"\n### Paired gain of each added field, percentage points ({title}) [95% CI]\n")
        md.append("| " + ("task | " if per_task else "") + "step | n | gain | CI excludes 0 |")
        md.append("|" + "---|" * (5 if per_task else 4))
        for s in steps:
            md.append("| " + (f"{s['task']} | " if per_task else "") + f"{s['step']} | {s['n_paired']} | "
                      + _fmt(s["gain"], s["ci_lo"], s["ci_hi"]) + f" | {'yes' if s['excludes_zero'] else 'no'} |")
        md.append("")
    text = "\n".join(md) + "\n"
    if a.out_prefix:
        write_csv(a.out_prefix + "_rates.csv", out_rates)
        write_csv(a.out_prefix + "_steps.csv", out_steps)
        with open(a.out_prefix + ".md", "w") as f:
            f.write(text)
    print(text)


if __name__ == "__main__":
    main()
