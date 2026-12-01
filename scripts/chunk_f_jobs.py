"""Chunk F1 job lists for scripts/slot_runner.sh: one call per line, "<name>\t<cmd>", highest priority first.

  python scripts/chunk_f_jobs.py oracle   # held-out tasks at L3: P on oracle specs (plain, then robust + rest), + first frames
  python scripts/chunk_f_jobs.py vlm      # P on the full and 2d VLM plans (cache/vlm_plans/<task>_L3[_2d].jsonl)
  python scripts/chunk_f_jobs.py oracle --tasks place_bread_skillet --seeds 20:80 --shards 4   # extra seeds
  python scripts/chunk_f_jobs.py frames --level L0 --tasks train    # F2: first frames of the 10 training tasks at L0
  python scripts/chunk_f_jobs.py f2                                  # F2: P on the Embodied-R1.5 and RynnBrain-8B plans

F1 = planner P only (no learned skill, no retraining) on the four held-out tasks (configs/tasks.yaml split heldout),
level L3 (demo_clean, simulator seed 400000 + index), screening seeds 0:20. Two planner variants on the same seeds:
  P        : the planner as in A1/E2 (C2/D1/D2 tables)
  P robust : --p_robust (A2 fallbacks); on oracle specs also --oracle_place_ref rest (A2 round 2; VLM plans already
             give the place point at rest)
Within a shard the plain run goes first and generates the oracle label cache for its seeds (expert run once per seed);
the robust run of the same shard follows in the same job, so two processes never write the same label file.
One output file per (task, variant, plan, shard): concurrent processes never append to the same file.

F2 (second pointer model, subset of C1-C2): L0, the 10 training tasks, seed indices 0:20, full arm only, plain P.
Plans <task>_L0 (Embodied-R1.5) and <task>_L0_rynn (RynnBrain-8B), both from the same cached reasoner outputs, made
on trinity by scripts/vlm_arms_trinity.sh. model_tag ptr_embodied / ptr_rynn keeps the two apart in the episode key.
Output: results/eval/f2/.
"""
import argparse
import os

D = os.environ.get("L3D_DATA", "/scratch/lnayak/l3d_data")
PYB = f"{D}/envs/robotwin/bin/python"
RO = f"{PYB} -m l3d.eval.rollout"
TASKS = ("click_alarmclock", "place_mouse_pad", "place_phone_stand", "place_bread_skillet")
LEVEL = "L3"
OUT = f"{D}/results/eval/f1"
OUT2 = f"{D}/results/eval/f2"
TRAIN_TASKS = ("beat_block_hammer", "click_bell", "move_can_pot", "pick_diverse_bottles", "place_bread_basket",
               "place_container_plate", "place_empty_cup", "place_object_stand", "place_shoe", "press_stapler")
POINTERS = {"embodied": "{t}_L0", "rynn": "{t}_L0_rynn"}  # pointer -> plan name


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


def frames(seeds="0:20", tasks=TRAIN_TASKS, level="L0"):
    for t in tasks:
        yield (f"frames_{t}_{level}",
               f"{PYB} -m l3d.vlm.sim_frames --task {t} --level {level} --seeds {seeds} --out {D}/cache/first_frames/{t}/{level}/")


def f2(seeds="0:20", shards=1, tasks=TRAIN_TASKS):
    for ptr, name in POINTERS.items():
        for t in tasks:
            for sh in range(shards):
                yield (f"f2_{t}_{ptr}_sh{sh}",
                       f"{RO} --executor P --task {t} --level L0 --seeds {seeds} --shard {sh}/{shards} --plan_source vlm "
                       f"--vlm_arm full --vlm_plan_name {name.format(t=t)} --model_tag ptr_{ptr} "
                       f"--out {OUT2}/L0_{t}_P_{ptr}_sh{sh}.jsonl")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["oracle", "vlm", "frames", "f2"])
    ap.add_argument("--seeds", default="0:20")
    ap.add_argument("--shards", type=int, default=None, help="default 2 (oracle), 1 (vlm)")
    ap.add_argument("--tasks", default=None, help="comma list, 'train' (10 training tasks); default: held-out (F1) or "
                    "training tasks (frames, f2)")
    ap.add_argument("--level", default="L0", help="frames stage only")
    a = ap.parse_args()
    dflt = TRAIN_TASKS if a.stage in ("frames", "f2") else TASKS
    tasks = dflt if a.tasks is None else TRAIN_TASKS if a.tasks == "train" else tuple(a.tasks.split(","))
    jobs = {"oracle": lambda: oracle(a.seeds, a.shards or 2, tasks), "vlm": lambda: vlm(a.seeds, a.shards or 1, tasks),
            "frames": lambda: frames(a.seeds, tasks, a.level), "f2": lambda: f2(a.seeds, a.shards or 1, tasks)}[a.stage]()
    for name, cmd in jobs:
        print(f"{name}\t{cmd}")
