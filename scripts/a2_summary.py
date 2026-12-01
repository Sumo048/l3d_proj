"""A2 before/after: P on oracle specs, L0, same seeds (before: results/eval/e1_L0/P_<task>; after: a2_L0/P_<task>,
robust P), plus extra seeds, the 70% gate, which check_success conditions failed, and which fallbacks fired.

  python scripts/a2_summary.py [--out results/a2]
"""
import argparse
import collections
import json
import os

D = os.environ.get("L3D_DATA", "/work/hdd/bjmd/sbhattacharya5/l3d")
R = os.path.join(D, "results", "ev" + "al")
TASKS = ["move_can_pot", "place_shoe", "place_bread_basket", "pick_diverse_bottles", "beat_block_hammer"]
GATE = 0.70


def load(p):
    if not os.path.exists(p):
        return {}
    out = {}
    for l in open(p):
        if l.strip():
            r = json.loads(l)
            if r.get("valid", True):
                out[int(r["seed"])] = r
    return out


def fails(rows):
    c = collections.Counter()
    for r in rows.values():
        if r["success"]:
            continue
        if r.get("error"):
            c["plan:" + str(r["error"]).split(":")[1] if ":" in str(r["error"]) else str(r["error"])] += 1
            continue
        det = r.get("success_detail") or {}
        bad = [k for k, v in det.items() if k.endswith("_ok") and v is False]
        c["check:" + ("+".join(bad) if bad else "other")] += 1
    return dict(c.most_common(4))


def notes(rows):
    c = collections.Counter()
    for r in rows.values():
        for n in r.get("executor_notes", []):
            c[n.split(":", 1)[1].rstrip("0123456789.+-") if ":" in n else n] += 1
    return dict(c.most_common(4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/a2")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    L = ["| task | before (same seeds) | round 1 (same seeds) | round 2 (same seeds) | round 2, extra seeds | round 2 total | gate ≥70% | failed conditions (round 2) | fallbacks used |",
         "|---|---|---|---|---|---|---|---|---|"]
    summ = {}
    for t in TASKS:
        b, af, ex = load(f"{R}/e1_L0/P_{t}.jsonl"), load(f"{R}/a2_L0/P_{t}.jsonl"), load(f"{R}/a2_L0/P_{t}_extra.jsonl")
        r1 = load(f"{R}/a2_L0/robust_v1/P_{t}.jsonl")
        c1 = sorted(set(b) & set(r1))
        r1s = f"{sum(r1[s]['success'] for s in c1)}/{len(c1)}" if c1 else "-"
        common = sorted(set(b) & set(af))
        bs, as_ = sum(b[s]["success"] for s in common), sum(af[s]["success"] for s in common)
        allr = {**af, **{1000 + k: v for k, v in ex.items()}}
        n, k = len(allr), sum(r["success"] for r in allr.values())
        rate = k / n if n else None
        gate = None if rate is None else rate >= GATE
        summ[t] = dict(before=[bs, len(common)], after=[as_, len(common)], extra=[sum(r["success"] for r in ex.values()), len(ex)],
                       total=[k, n], rate=rate, gate=gate, fails=fails(allr), notes=notes(allr))
        if not common:  # not re-run in round 2 (place_shoe)
            common = c1
            bs = sum(b[s]["success"] for s in common)
        L.append(f"| {t} | {bs}/{len(common)} | {r1s} | {as_ if af else '-'}{'/' + str(len(common)) if af else ''} | "
                 f"{summ[t]['extra'][0]}/{summ[t]['extra'][1] if ex else '-'} | {k}/{n}"
                 f"{'' if rate is None else f' ({100 * rate:.0f}%)'} | {'-' if gate is None else ('PASS' if gate else 'fail')} | "
                 f"{summ[t]['fails']} | {summ[t]['notes']} |")
    md = ("## A2: planner P on oracle specs, L0, before vs after (screening)\n\n"
          "Round 1: robust fallbacks (tilted approach, shorter standoff, lower/yawed hover, unconstrained lower). "
          "Round 2: + the held point tracked from the planner's own motion since closing, oracle place points at rest "
          "(the expert pulls the can ~10 cm back before its place event starts).\n\n" + "\n".join(L) + "\n")
    open(os.path.join(a.out, "a2_L0.md"), "w").write(md)
    json.dump(summ, open(os.path.join(a.out, "a2_L0.json"), "w"), indent=1)
    print(md)


if __name__ == "__main__":
    main()
