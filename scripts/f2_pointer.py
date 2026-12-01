"""F2: second pointer model. RynnBrain-8B vs Embodied-R1.5 as the pointer, on the same reasoner outputs (the RynnBrain
plans start from a copy of the Embodied plans' raw cache, so only the pointer answers differ). Subset of C1-C2: L0, the
10 training tasks, seed indices 0:20, screening. Run where the labels and plans are ($L3D_DATA on the trinity node):

  PYTHONPATH=. python scripts/f2_pointer.py --rollouts $L3D_DATA/results/eval/f2/*.jsonl \
      --oracle_rows $L3D_DATA/results/eval/b1/L0_*_P.jsonl --out_prefix $L3D_DATA/results/eval/f2/f2_pointer

Part 1, spec error vs the oracle labels (l3d.vlm.spec_error: frame_record / summarise / paired), per pointer, for the
full arm (depth lift) and the 2d arm (table plane). Plans: cache/vlm_plans/<task>_L0[_2d].jsonl (Embodied) and
<task>_L0_rynn[_2d].jsonl (RynnBrain). Paired differences are RynnBrain minus Embodied (> 0: RynnBrain is worse for
errors; for rates the sign is flipped so > 0 means RynnBrain is better).
Part 2, P success on the full-arm plans (rollout model_tag ptr_embodied / ptr_rynn), paired on (task, seed) with P on
oracle specs (chunk B's B1 rows: noise 0, fields all), l3d.eval.aggregate paired bootstrap.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

from l3d.eval.aggregate import _fmt, build_tables, load_rows, write_csv
from l3d.vlm import spec_error as SE

TRAIN_TASKS = ("beat_block_hammer", "click_bell", "move_can_pot", "pick_diverse_bottles", "place_bread_basket",
               "place_container_plate", "place_empty_cup", "place_object_stand", "place_shoe", "press_stapler")
POINTERS = {"Embodied-R1.5": "{t}_L0", "RynnBrain-8B": "{t}_L0_rynn"}
ARMS = {"full": "", "2d": "_2d"}


def spec_part(level="L0", seeds=range(20)):
    recs = {(p, a): [] for p in POINTERS for a in ARMS}
    for t in TRAIN_TASKS:
        plans = {(p, a): SE.load_plans(os.path.join(SE.L3D_DATA, "cache", "vlm_plans", n.format(t=t) + suf + ".jsonl"))
                 for p, n in POINTERS.items() for a, suf in ARMS.items()}
        for s in seeds:
            gt = SE.oracle_events(t, level, s)
            if gt is None:
                continue
            fid = f"{level}_s{s:06d}"
            for k in recs:
                recs[k].append(SE.frame_record(t, fid, plans[k].get(fid), gt))
    return recs


def fmt_cm(d):
    return "-" if not d else f"{100 * d['median']:.1f} / {100 * d['mean']:.1f} ({100 * d['le_2cm']:.0f}%)"


def fmt_pair(c, scale=100.0, unit=""):
    if not c:
        return "-"
    lo, hi = c["ci95"]
    return f"{scale * c['mean_diff']:+.1f}{unit} [{scale * lo:+.1f}, {scale * hi:+.1f}] (n={c['n']})"


def spec_md(recs):
    L = ["## F2 part 1: contact-spec 3D error vs oracle, by pointer (L0, 10 training tasks, seeds 0:20, screening)", "",
         "Median / mean error in cm (share within 2 cm), events whose skill matches the oracle. Both pointers read the "
         "same reasoner outputs, so event count, arm and skill agree by construction; only the points differ.", "",
         "| pointer | arm | frames | plan ok | centre | fingers | target | approach (deg, median) | spec within 2 cm |",
         "|---|---|---|---|---|---|---|---|---|"]
    summ = {}
    for (p, a), r in recs.items():
        s = SE.summarise(r)
        summ[f"{p}|{a}"] = s
        ap = s.get("approach_deg")
        close = "-" if s["close_2cm"] is None else f"{100 * s['close_2cm']:.0f}%"
        L.append(f"| {p} | {a} | {s['frames']} | {s['plan_ok']} | {fmt_cm(s.get('centre'))} | {fmt_cm(s.get('fingers'))} | "
                 f"{fmt_cm(s.get('target'))} | {'-' if not ap else round(ap['median'])} | {close} |")
    L += ["", "Paired, RynnBrain-8B minus Embodied-R1.5, mean over frames, 95% bootstrap CI (errors: > 0 = RynnBrain "
          "worse; 'within 2 cm' and 'plan ok': > 0 = RynnBrain better):", "",
          "| arm | centre (cm) | fingers (cm) | target (cm) | approach (deg) | within 2 cm (pts) | plan ok (pts) |",
          "|---|---|---|---|---|---|---|"]
    comp = {}
    for a in ARMS:
        e, r = recs[("Embodied-R1.5", a)], recs[("RynnBrain-8B", a)]
        c = {f: SE.paired(e, r, f) for f in SE.FIELDS}
        c["close_2cm"] = SE.paired_rate(e, r, "close")
        c["plan_ok"] = SE.paired_rate(e, r, "ok")
        comp[a] = c
        L.append(f"| {a} | {fmt_pair(c['centre'])} | {fmt_pair(c['fingers'])} | {fmt_pair(c['target'])} | "
                 f"{fmt_pair(c['approach_deg'], 1.0)} | {fmt_pair(c['close_2cm'])} | {fmt_pair(c['plan_ok'])} |")
    L += ["", "Per task, full arm, centre error median cm (Embodied / RynnBrain), plan ok:", "",
          "| task | frames | Embodied centre | RynnBrain centre | Embodied target | RynnBrain target | plan ok E / R |",
          "|---|---|---|---|---|---|---|"]
    per_task = {}
    for t in TRAIN_TASKS:
        se = SE.summarise([x for x in recs[("Embodied-R1.5", "full")] if x["task"] == t])
        sr = SE.summarise([x for x in recs[("RynnBrain-8B", "full")] if x["task"] == t])
        per_task[t] = {"Embodied-R1.5": se, "RynnBrain-8B": sr}
        m = lambda s, f: "-" if not s.get(f) else f"{100 * s[f]['median']:.1f}"
        L.append(f"| {t} | {se['frames']} | {m(se, 'centre')} | {m(sr, 'centre')} | {m(se, 'target')} | {m(sr, 'target')} | "
                 f"{se['plan_ok']} / {sr['plan_ok']} |")
    return L, dict(summary=summ, paired=comp, per_task=per_task)


def arm_of(r):
    if r.get("plan_source") == "oracle":
        return "P oracle"
    return {"ptr_embodied": "P Embodied-R1.5", "ptr_rynn": "P RynnBrain-8B"}.get(r.get("model_tag"), None)


def success_part(rollout_files, oracle_files, n_boot):
    rows = []
    for r in load_rows(rollout_files + oracle_files):
        if r.get("level") != "L0" or r.get("executor") != "P" or int(r["seed"]) >= 20:
            continue
        if r.get("plan_source") == "oracle" and (float(r.get("noise_cm", 0)) != 0 or r.get("fields", "all") != "all"
                                                 or r.get("model_tag")):
            continue
        a = arm_of(r)
        if a and r["task"] in TRAIN_TASKS:
            rows.append(dict(r, executor=a, plan_source="all", model_tag="", model_seed=0))
    out, L = {}, []
    for label, keep in (("A", ("P oracle", "P Embodied-R1.5", "P RynnBrain-8B")), ("B", ("P Embodied-R1.5", "P RynnBrain-8B"))):
        sets = [{(r["task"], int(r["seed"])) for r in rows if r["executor"] == a and r.get("valid", True)} for a in keep]
        ok = set.intersection(*sets) if all(sets) else set()
        rr_ = [r for r in rows if r["executor"] in keep and (r["task"], int(r["seed"])) in ok]
        if not rr_:
            continue
        pooled = build_tables(rr_, ("level",), n_boot, False)
        per = build_tables(rr_, ("level",), n_boot, True)
        out[label] = (pooled, per)
        title = ("Table A: P on oracle, Embodied and RynnBrain plans, units valid in all three" if label == "A"
                 else "Table B: the two pointers only, units valid in both (includes seeds without an oracle label)")
        L += ["", f"### {title}", "", "| task | " + " | ".join(keep) + " |", "|---|" + "---|" * len(keep)]
        tasks = ["ALL"] + sorted({r["task"] for r in per[0]})
        for t in tasks:
            src = pooled[0] if t == "ALL" else [r for r in per[0] if r["task"] == t]
            cells = []
            for a in keep:
                m = [r for r in src if r["executor"] == a]
                cells.append(f"{_fmt(m[0]['success'], m[0]['ci_lo'], m[0]['ci_hi'])} (n={m[0]['n']})" if m else "-")
            L.append(f"| {'pooled' if t == 'ALL' else t} | " + " | ".join(cells) + " |")
        L += ["", "Paired differences (pp), pooled: " + "; ".join(
            f"{d['a']} − {d['b']} {_fmt(d['diff'], d['ci_lo'], d['ci_hi'])} (n={d['n_paired']})" for d in pooled[1])]
    return L, out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", nargs="+", required=True)
    ap.add_argument("--oracle_rows", nargs="+", required=True)
    ap.add_argument("--out_prefix", required=True)
    ap.add_argument("--n_boot", type=int, default=10000)
    a = ap.parse_args(argv)
    recs = spec_part()
    L1, spec = spec_md(recs)
    L2, succ = success_part(a.rollouts, a.oracle_rows, a.n_boot)
    text = "\n".join(L1 + ["", "## F2 part 2: P success on the full-arm plans (L0, screening)"] + L2) + "\n"
    with open(a.out_prefix + ".md", "w") as f:
        f.write(text)
    with open(a.out_prefix + "_spec.json", "w") as f:
        json.dump(spec, f, indent=1)
    rates = []
    for label, (pooled, per) in succ.items():
        rates += [dict(r, table=label, task=r.get("task", "ALL")) for r in pooled[0] + per[0]]
        write_csv(a.out_prefix + f"_diffs_{label}.csv", [dict(d, task=d.get("task", "ALL")) for d in pooled[1] + per[1]])
    if rates:
        write_csv(a.out_prefix + "_rates.csv", rates)
    print(text)


if __name__ == "__main__":
    main()
