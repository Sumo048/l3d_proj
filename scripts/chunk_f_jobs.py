"""Chunk F1 job lists for scripts/slot_runner.sh: one call per line, "<name>\t<cmd>", highest priority first.

  python scripts/chunk_f_jobs.py oracle   # held-out tasks at L3: P on oracle specs (plain, then robust + rest), + first frames
  python scripts/chunk_f_jobs.py vlm      # P on the full and 2d VLM plans (cache/vlm_plans/<task>_L3[_2d].jsonl)
  python scripts/chunk_f_jobs.py oracle --tasks place_bread_skillet --seeds 20:80 --shards 4   # extra seeds

F1 = planner P only (no learned skill, no retraining) on the four held-out tasks (configs/tasks.yaml split heldout),
level L3 (demo_clean, simulator seed 400000 + index), screening seeds 0:20. Two planner variants on the same seeds:
  P        : the planner as in A1/E2 (C2/D1/D2 tables)
  P robust : --p_robust (A2 fallbacks); on oracle specs also --oracle_place_ref rest (A2 round 2; VLM plans already
             give the place point at rest)
Within a shard the plain run goes first and generates the oracle label cache for its seeds (expert run once per seed);
the robust run of the same shard follows in the same job, so two processes never write the same label file.
One output file per (task, variant, plan, shard): concurrent processes never append to the same file.
"""
import argparse
import os

D = os.environ.get("L3D_DATA", "/scratch/lnayak/l3d_data")
PYB = f"{D}/envs/robotwin/bin/python"
RO = f"{PYB} -m l3d.eval.rollout"
TASKS = ("click_alarmclock", "place_mouse_pad", "place_phone_stand", "place_bread_skillet")
LEVEL = "L3"
OUT = f"{D}/results/eval/f1"


def stem(seeds):  # extra seed ranges get their own files: "" for the screening seeds 0:20, else "_s20-80"
    return "" if seeds == "0:20" else "_s" + seeds.replace(":", "-")


def oracle(seeds="0:20", shards=2, tasks=TASKS):
    x = stem(seeds)
    for t in tasks:
        for sh in range(shards):
            base = f"{RO} --executor P --task {t} --level {LEVEL} --seeds {seeds} --shard {sh}/{shards} --plan_source oracle"
            yield (f"f1_{t}_oracle{x}_sh{sh}",
                   f"{base} --out {OUT}/{LEVEL}_{t}_P_oracle{x}_sh{sh}.jsonl; "
                   f"{base} --p_robust --oracle_place_ref rest --out {OUT}/{LEVEL}_{t}_Prob_oracle{x}_sh{sh}.jsonl")
    for t in tasks:
        yield (f"f1_{t}_frames{x}",
               f"{PYB} -m l3d.vlm.sim_frames --task {t} --level {LEVEL} --seeds {seeds} "
               f"--out {D}/cache/first_frames/{t}/{LEVEL}/")


def vlm(seeds="0:20", shards=1, tasks=TASKS):
    x = stem(seeds)
    for arm in ("full", "2d"):
        for t in tasks:
            for sh in range(shards):
                base = (f"{RO} --executor P --task {t} --level {LEVEL} --seeds {seeds} --shard {sh}/{shards} "
                        f"--plan_source vlm --vlm_arm {arm}")
                yield (f"f1_{t}_vlm-{arm}{x}_sh{sh}",
                       f"{base} --out {OUT}/{LEVEL}_{t}_P_vlm-{arm}{x}_sh{sh}.jsonl; "
                       f"{base} --p_robust --out {OUT}/{LEVEL}_{t}_Prob_vlm-{arm}{x}_sh{sh}.jsonl")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["oracle", "vlm"])
    ap.add_argument("--seeds", default="0:20")
    ap.add_argument("--shards", type=int, default=None, help="default 2 (oracle), 1 (vlm)")
    ap.add_argument("--tasks", default=",".join(TASKS))
    a = ap.parse_args()
    tasks = tuple(a.tasks.split(","))
    jobs = (oracle(a.seeds, a.shards or 2, tasks) if a.stage == "oracle" else vlm(a.seeds, a.shards or 1, tasks))
    for name, cmd in jobs:
        print(f"{name}\t{cmd}")
