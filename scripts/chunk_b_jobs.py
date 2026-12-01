"""Chunk B job lists for scripts/slot_runner.sh: one rollout call per line, "<name>\t<cmd>", highest priority first.

  python scripts/chunk_b_jobs.py b1                 # L-blind + L-geom (seed-0 ckpts), L0 then L1; 0 cm first (= A1 / gate G1)
  python scripts/chunk_b_jobs.py b2 --best L-geom   # field ablation at L0, 0 cm (fields=all is the B1 0 cm cell)
  python scripts/chunk_b_jobs.py finals --best L-geom   # 100 seed indices at L0, 0 cm: P + best x training seeds 0-2

One output file per (cell, executor, noise/fields/seed, shard) so concurrent processes never append to the same file.
Seeds: screening 0:20 (click_bell 0:50 at L0, 0:35 at L1: many bell seeds draw the other bell and are invalid).
"""
import argparse
import os

D = os.environ.get("L3D_DATA", "/scratch/lnayak/l3d_data")
PY = f"{D}/envs/robotwin/bin/python -m l3d.eval.rollout"
TASKS = ("click_bell pick_diverse_bottles place_empty_cup place_container_plate place_object_stand place_shoe "
         "move_can_pot place_bread_basket press_stapler beat_block_hammer").split()
NO_L1 = {"place_empty_cup", "beat_block_hammer"}  # fixed object id: no held-out instance
CK = {"L-blind": "lblind", "L-geom": "lgeom"}


def ck(ex, s=0):
    return f"{D}/ckpt/{CK[ex]}_v2_s{s}/best.pt"


def seeds(task, level, n=20):
    if task == "click_bell":
        return {20: {"L0": "0:50", "L1": "0:35"}[level], 100: "0:250"}[n]
    return f"0:{n}"


def b1():
    for level in ("L0", "L1"):
        for noise in ("0", "0.5", "1", "2", "4"):
            for t in TASKS:
                if level == "L1" and t in NO_L1:
                    continue
                for ex in ("L-geom", "L-blind"):
                    out = f"{D}/results/eval/b1/{level}_{t}_{ex}_n{noise}.jsonl"
                    yield (f"b1_{level}_{t}_{ex}_n{noise}",
                           f"{PY} --executor {ex} --task {t} --level {level} --noise_cm {noise} --fields all "
                           f"--seeds {seeds(t, level)} --plan_source oracle --ckpt {ck(ex)} --out {out}")


def b2(best):
    for f in ("centre", "approach", "closing", "target"):
        for t in TASKS:
            out = f"{D}/results/eval/b2/L0_{t}_{best}_{f}.jsonl"
            yield (f"b2_{t}_{best}_{f}",
                   f"{PY} --executor {best} --task {t} --level L0 --fields {f} --seeds {seeds(t, 'L0')} "
                   f"--plan_source oracle --ckpt {ck(best)} --out {out}")


def finals(best, shards=4):
    for t in TASKS:
        for sh in range(shards):
            arms = [("P", "", "")] + [(best, f"--ckpt {ck(best, s)} --model_tag s{s}", f"_s{s}") for s in range(3)]
            for ex, extra, tag in arms:
                out = f"{D}/results/eval/b3/L0_{t}_{ex}{tag}_sh{sh}.jsonl"
                yield (f"b3_{t}_{ex}{tag}_sh{sh}",
                       f"{PY} --executor {ex} --task {t} --level L0 --seeds {seeds(t, 'L0', 100)} --shard {sh}/{shards} "
                       f"--plan_source oracle {extra} --out {out}".replace("  ", " "))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["b1", "b2", "finals"])
    ap.add_argument("--best", choices=list(CK), default=None)
    a = ap.parse_args()
    jobs = b1() if a.stage == "b1" else (b2(a.best) if a.stage == "b2" else finals(a.best))
    for name, cmd in jobs:
        print(f"{name}\t{cmd}")


if __name__ == "__main__":
    main()
