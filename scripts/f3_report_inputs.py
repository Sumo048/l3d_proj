"""F3: build the CSVs l3d/report/build.py renders (table1-4, fig1) from the results committed in the repo, so the report
can be rebuilt anywhere without $L3D_DATA:

  python scripts/f3_report_inputs.py --out results/report_agg
  python -m l3d.report.build --agg results/report_agg --out results/report.md

Every row carries `numbers` (screening = 20 seed indices per task, final = 100) and `source` (experiment, who ran it,
where). Sources:
  table1  B3 finals (P, L-geom over 3 training seeds) and B1 at 0 cm (P, L-geom s0, L-blind s0, E): chunk B, Lucky, trinity
  fig1    B1 noise sweep (L0): chunk B, Lucky, trinity
  table2  B2 cumulative field ablation (L-geom s0, L0): chunk B, Lucky, trinity
  table3  C3 attribution + spec error (L0, VLM arms full / 2d / nolift; P and H): chunk C, Delta (results/c3)
  table4  F1 held-out tasks (L3, P, oracle / VLM full / VLM 2d): chunk F, Lucky, trinity (results/eval/f1)
Results that live only on Delta (A1, A2 round 2, D3) are not in the repo and are not in these tables.
"""
from __future__ import annotations

import argparse
import csv
import json
import os

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
B = "Lucky (chunk B, trinity)"


def rd(path):
    with open(os.path.join(REPO, path), newline="") as f:
        return list(csv.DictReader(f))


def pct(x):
    return "" if x in (None, "") else f"{100 * float(x):.1f}"


def wr(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print("wrote", path, len(rows), "rows")


def table1(out):
    rows = []
    for r in rd("results/eval/b3/b3_final_rates.csv"):
        rows.append([r["executor"] + (" (3 training seeds)" if r["executor"] == "L-geom" else ""), "L0", "oracle", r["n"],
                     pct(r["success"]), pct(r["ci_lo"]), pct(r["ci_hi"]), "final", "B3, " + B])
    for r in rd("results/eval/b1/b1_degradation_rates.csv"):
        if r["level"] == "L0" and float(r["noise_cm"]) == 0:
            rows.append([r["executor"] + (" (seed 0)" if r["executor"].startswith("L-") else ""), "L0", "oracle", r["n"],
                         pct(r["success"]), pct(r["ci_lo"]), pct(r["ci_hi"]), "screening", "B1 0 cm, " + B])
    e = [r for r in rd("results/eval/b1/b1_agg_rates.csv") if r["executor"] == "E" and float(r["noise_cm"]) == 0
         and r["level"] == "L0"]
    if e:
        n = sum(int(r["n"]) for r in e)
        k = sum(float(r["success"]) * int(r["n"]) for r in e)
        rows.append(["E (expert replay)", "L0", "oracle", n, f"{100 * k / n:.1f}", "", "", "screening",
                     "B1 0 cm, own valid units, no CI, " + B])
    wr(os.path.join(out, "table1.csv"),
       ["executor", "level", "specs", "n units", "success %", "CI lo", "CI hi", "numbers", "source"], rows)


def fig1(out):
    rows = [[r["executor"], r["noise_cm"], r["success"], r["ci_lo"], r["ci_hi"]]
            for r in rd("results/eval/b1/b1_degradation_rates.csv") if r["level"] == "L0"]
    wr(os.path.join(out, "fig1.csv"), ["executor", "noise", "success", "lo", "hi"], rows)


def table2(out):
    rows = [[r["executor"].split("|")[1], r["n"], pct(r["success"]), pct(r["ci_lo"]), pct(r["ci_hi"]), "screening",
             "B2 (L-geom s0, L0, cumulative fields), " + B]
            for r in rd("results/eval/b2/b2_fields_rates.csv") if r["task"] == "ALL"]
    wr(os.path.join(out, "table2.csv"), ["fields (cumulative)", "n units", "success %", "CI lo", "CI hi", "numbers", "source"], rows)


def table3(out):
    att = json.load(open(os.path.join(REPO, "results/c3/attribution_L0.json")))["summary"]
    se = json.load(open(os.path.join(REPO, "results/c3/spec_error_L0.json")))["summary"]
    rows = []
    for k in sorted(att):
        ex, arm = k.split("/")
        a, s = att[k], se.get(arm, {})
        cm = lambda f: "" if not s.get(f) else f"{100 * s[f]['median']:.1f}"
        rows.append([ex, arm, a["n"], f"{100 * a['rate']:.1f}", a["spec_failure"], a["execution_failure"],
                     a["target_not_visible"], cm("centre"), cm("target"),
                     "" if s.get("close_2cm") is None else f"{100 * s['close_2cm']:.0f}", "screening", "C3, Delta"])
    wr(os.path.join(out, "table3.csv"),
       ["executor", "VLM arm", "episodes", "success %", "spec failure", "execution failure", "target not visible",
        "centre err median cm", "target err median cm", "spec within 2 cm %", "numbers", "source"], rows)


def table4(out):
    src = os.path.join(REPO, "results/eval/f1/f1_heldout_table4.csv")
    rows = []
    for r in csv.DictReader(open(src, newline="")):
        rows.append([r["task"], r["arm"], r["n"], r["success_pct"], r["ci_lo"], r["ci_hi"], r["numbers"],
                     "F1 (L3 held-out, planner P), Lucky (chunk F, trinity)"])
    wr(os.path.join(out, "table4.csv"), ["task", "arm", "n units", "success %", "CI lo", "CI hi", "numbers", "source"], rows)


NOTES = """Built for chunk F3 by Lucky via Claude on 2026-12-01 (branch exp/f-lucky) from the results committed in the repo:
chunk B and F on trinity (Lucky), chunk A2 round 1 and C3 on Delta. Every row is marked screening (20 seed indices per
task) or final (100) and names its source. Tables 1, 2, 4 and Figure 1 are trinity; Table 3 is Delta; no table mixes the
two. Results that were only on Delta when this was built (A1 tables, A2 round 2, D3) are not included; rebuild with
`python scripts/f3_report_inputs.py && python -m l3d.report.build --agg results/report_agg` once they are committed."""
FIG1_CAPTION = ("B1 (Lucky, trinity), L0, oracle events with the grasp and press contact points shifted by exactly the given distance in a "
                "random 3D direction (l3d/eval/perturb.py), screening, 150 units valid at every noise level; L-blind and "
                "L-geom = trained seed 0. Shaded: 95% bootstrap CI.")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "results", "report_agg"))
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    for f in (table1, fig1, table2, table3, table4):
        f(a.out)
    open(os.path.join(a.out, "notes.md"), "w").write(NOTES + "\n")
    open(os.path.join(a.out, "fig1_caption.txt"), "w").write(FIG1_CAPTION + "\n")


if __name__ == "__main__":
    main()
