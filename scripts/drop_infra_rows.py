"""Remove infrastructure-failure rows from rollout JSONL files so a rerun of the same command redoes those episodes.

  python scripts/drop_infra_rows.py $L3D_DATA/results/eval/b1/*.jsonl

Infrastructure failure = the episode never got a fair run: CUDA out of memory, cuRobo planner missing because its
init failed ('Robot' object has no attribute 'left_planner'/'right_planner'), Warp/CUDA kernel build errors.
Such rows are often written with valid=True and success=False, which would bias success down. Removed rows are
appended to <file>.infra_removed (kept for the record). Prints the number removed (0 = clean).
"""
import json
import re
import sys

INFRA = re.compile(r"out of memory|OutOfMemoryError|_planner'|CUDA error|kernel build|CUBLAS|cuDNN", re.I)


def main(paths):
    total = 0
    for p in paths:
        if p.endswith(".infra_removed"):
            continue
        keep, bad = [], []
        for line in open(p):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue  # truncated last line of a killed run
            (bad if INFRA.search(str(r.get("error") or "")) else keep).append(line if line.endswith("\n") else line + "\n")
        if bad:
            with open(p + ".infra_removed", "a") as f:
                f.writelines(bad)
            with open(p + ".tmp", "w") as f:
                f.writelines(keep)
            import os
            os.replace(p + ".tmp", p)
            print(f"{p}: removed {len(bad)} infra rows, kept {len(keep)}")
        total += len(bad)
    print(f"INFRA_REMOVED {total}")


if __name__ == "__main__":
    main(sys.argv[1:])
