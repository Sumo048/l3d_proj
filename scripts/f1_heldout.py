"""F1: planner P on the four held-out tasks (L3), oracle vs full vs 2d VLM specs, plain and robust P. Screening (20 seed
indices per task; place_bread_skillet 80 because the expert fails on most of its seeds).

  PYTHONPATH=. python scripts/f1_heldout.py $L3D_DATA/results/eval/f1/*.jsonl --out_prefix results/eval/f1/f1_heldout

Arms = (P variant) x (plan source): "P oracle", "P vlm", "P vlm_2d", "P-robust oracle", ... Each arm is relabelled as its own
executor with a common plan_source so l3d.eval.aggregate pairs them on (task, seed).
  Table A: all arms, units valid in every arm (the oracle arm needs an expert label, so seeds where the expert failed drop).
  Table B: VLM arms only (full vs 2d), units valid in both: includes seeds without an oracle label.
Also written: <prefix>_table4.csv (pooled + per task, Table A rates) for l3d/report/build.py.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter

from l3d.eval.aggregate import _fmt, build_tables, load_rows, write_csv

PLAN_NAME = {"oracle": "oracle", "vlm": "VLM full (lift)", "vlm_2d": "VLM 2d (table plane)"}
ORDER = ["P oracle", "P vlm", "P vlm_2d", "P-robust oracle", "P-robust vlm", "P-robust vlm_2d"]
PAIRS = [("P vlm", "P vlm_2d"), ("P oracle", "P vlm"), ("P-robust vlm", "P-robust vlm_2d"),
         ("P-robust oracle", "P-robust vlm"), ("P-robust oracle", "P oracle"), ("P-robust vlm", "P vlm")]


def arm(r):
    v = "P-robust" if "p_robust" in (r.get("model_tag") or "") else "P"
    return f"{v} {r.get('plan_source', 'oracle')}"


def relabel(rows, keep):
    """Rows of the `keep` arms, relabelled, restricted to (task, seed) units that have a VALID row in every kept arm."""
    out = []
    for r in rows:
        a = arm(r)
        if r.get("executor") != "P" or r.get("level") != "L3" or a not in keep:
            continue
        out.append(dict(r, executor=a, plan_source="all", model_tag="", model_seed=0))
    ok = None
    for a in keep:
        u = {(r["task"], int(r["seed"])) for r in out if r["executor"] == a and r.get("valid", True)}
        ok = u if ok is None else ok & u
    return [r for r in out if (r["task"], int(r["seed"])) in (ok or set())]


def fmt(p, lo, hi):
    return _fmt(p, lo, hi).replace("-0.0", "0.0")


def tables(rows, n_boot):
    res = {}
    for per_task in (False, True):
        rr, dr = build_tables(rows, ("level",), n_boot, per_task)
        res[per_task] = (rr, dr)
    return res


def diff_lookup(dr, a, b, task=None):
    for d in dr:
        if task is not None and d.get("task") != task:
            continue
        if (d["a"], d["b"]) == (a, b):
            return d["diff"], d["ci_lo"], d["ci_hi"], d["n_paired"]
        if (d["a"], d["b"]) == (b, a):
            return -d["diff"], -d["ci_hi"], -d["ci_lo"], d["n_paired"]
    return None


def md_rates(rr, arms, title):
    tasks = sorted({r.get("task", "ALL") for r in rr})
    out = [f"### {title}\n", "| task | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
    for t in (["ALL"] if any("task" not in r for r in rr) else []) + [x for x in tasks if x != "ALL"]:
        cells = []
        for a in arms:
            m = [r for r in rr if r["executor"] == a and r.get("task", "ALL") == t]
            cells.append(f"{fmt(m[0]['success'], m[0]['ci_lo'], m[0]['ci_hi'])} (n={m[0]['n']})" if m else "-")
        out.append(f"| {'pooled' if t == 'ALL' else t} | " + " | ".join(cells) + " |")
    return out


def md_diffs(res, pairs, title):
    out = [f"\n### {title}\n", "| comparison | pooled | " + " | ".join(sorted({r['task'] for r in res[True][0]})) + " |",
           "|---|---|" + "---|" * len({r['task'] for r in res[True][0]})]
    for a, b in pairs:
        cells = []
        for task, dr in [(None, res[False][1])] + [(t, res[True][1]) for t in sorted({r['task'] for r in res[True][0]})]:
            d = diff_lookup(dr, a, b, task)
            cells.append("-" if d is None else f"{fmt(d[0], d[1], d[2])} (n={d[3]})")
        if any(c != "-" for c in cells):
            out.append(f"| {a} − {b} | " + " | ".join(cells) + " |")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out_prefix", default=None)
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--numbers", default="screening", choices=["screening", "final"],
                    help="final = 100 seed indices per task (place_bread_skillet 200)")
    a = ap.parse_args(argv)
    raw = [r for r in load_rows(a.files) if r.get("level") == "L3" and r.get("executor") == "P"]
    present = [x for x in ORDER if any(arm(r) == x for r in raw)]
    md = [f"## F1: planner P on held-out tasks (L3, L0-style clean scenes), {a.numbers}\n",
          "Success % [95% paired-bootstrap CI] (n = units). P = planner as in A1/E2; P-robust = --p_robust "
          "(A2 fallbacks), oracle place points at rest. VLM plans: Qwen3.6-27B-FP8 reasoner + Embodied-R1.5 pointer, "
          "corrected arm prompt (no armfix), planned on trinity.\n"]
    # raw episode accounting (before pairing)
    md += ["### Episodes per arm (all rows): valid / successes / invalid reasons\n", "| task | arm | rows | valid | success | invalid: top reasons |",
           "|---|---|---|---|---|---|"]
    for t in sorted({r["task"] for r in raw}):
        for x in present:
            rs = [r for r in raw if r["task"] == t and arm(r) == x]
            if not rs:
                continue
            inv = Counter(str(r.get("error") or "")[:40] for r in rs if not r.get("valid", True))
            md.append(f"| {t} | {x} | {len(rs)} | {sum(bool(r.get('valid', True)) for r in rs)} | "
                      f"{sum(bool(r['success']) for r in rs if r.get('valid', True))} | "
                      + "; ".join(f"{k} ×{n}" for k, n in inv.most_common(2)) + " |")
    resA = tables(relabel(raw, set(present)), a.n_boot)
    md += [""] + md_rates(resA[False][0] + resA[True][0], present, "Table A: all arms, paired on units valid in every arm")
    md += md_diffs(resA, PAIRS, "Table A paired differences, percentage points [95% CI]")
    vlm_arms = [x for x in present if "vlm" in x]
    out_b = []
    if len(vlm_arms) >= 2:
        resB = tables(relabel(raw, set(vlm_arms)), a.n_boot)
        md += [""] + md_rates(resB[False][0] + resB[True][0], vlm_arms,
                              "Table B: VLM arms only, paired on units valid in both (includes seeds without an oracle label)")
        md += md_diffs(resB, [p for p in PAIRS if p[0] in vlm_arms and p[1] in vlm_arms], "Table B paired differences")
        out_b = [dict(r, table="B", task=r.get("task", "ALL")) for r in resB[False][0] + resB[True][0]]
    text = "\n".join(md) + "\n"
    if a.out_prefix:
        rates = [dict(r, table="A", task=r.get("task", "ALL")) for r in resA[False][0] + resA[True][0]] + out_b
        write_csv(a.out_prefix + "_rates.csv", rates)
        write_csv(a.out_prefix + "_diffs.csv", [dict(d, task=d.get("task", "ALL")) for d in resA[False][1] + resA[True][1]])
        with open(a.out_prefix + "_table4.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["task", "arm", "n", "success_pct", "ci_lo", "ci_hi", "numbers"])
            for r in sorted(resA[False][0] + resA[True][0], key=lambda r: (r.get("task", ""), ORDER.index(r["executor"]))):
                w.writerow([r.get("task", "pooled"), r["executor"], r["n"], round(100 * r["success"], 1),
                            round(100 * r["ci_lo"], 1), round(100 * r["ci_hi"], 1), a.numbers])
        with open(a.out_prefix + ".md", "w") as f:
            f.write(text)
    print(text)


if __name__ == "__main__":
    main()
