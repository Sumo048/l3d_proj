"""Remove 'no_plan' rows whose oracle label now exists, so rerunning the same rollout command plays those seeds.

  python scripts/drop_stale_noplan.py $L3D_DATA/results/eval/f1/*_oracle_*.jsonl

The expert is not deterministic on every seed (F1, 2026-12-01: on place_bread_skillet and place_phone_stand a seed whose
first expert run failed, giving a no_plan row in the plain-P file, got a label when the robust-P run of the same shard ran
the expert again). A no_plan row is invalid, so leaving it only shrinks the paired set. Removed rows are appended to
<file>.stale_removed. Prints STALE_REMOVED <n>.
"""
import json
import os
import sys

from l3d.eval.rollout import SEED_BASE
from l3d.labels.oracle import plan_path


def main(paths):
    total = 0
    for p in paths:
        rows = [json.loads(line) for line in open(p) if line.strip()]
        keep, bad = [], []
        for r in rows:
            stale = False
            if str(r.get("error") or "").startswith("no_plan:"):
                lp = plan_path(r["task"], SEED_BASE[r["level"]] + int(r["seed"]), r["level"])
                stale = os.path.exists(lp) and os.path.exists(lp[:-5] + ".npz")
            (bad if stale else keep).append(r)
        if bad:
            with open(p + ".stale_removed", "a") as f:
                f.writelines(json.dumps(r) + "\n" for r in bad)
            tmp = p + ".tmp"
            with open(tmp, "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in keep)
            os.replace(tmp, p)
            print(f"{p}: removed {len(bad)} stale no_plan rows, kept {len(keep)}")
        total += len(bad)
    print(f"STALE_REMOVED {total}")


if __name__ == "__main__":
    main(sys.argv[1:])
