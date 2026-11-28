"""E2 comparison ladder with the planner executor P (user decision 2026-11-27, after gate G1 failed for the learned
skills). Writes manifest/e2_ladder_units.jsonl; add with `python3 -m l3d.manifest add manifest/e2_ladder_units.jsonl`.

  frames/e2/<task>/L0      x86 GPU (render): simulator first frames for the E1 L0 eval seeds (paired with oracle runs)
  vlm/e2/L0/<group>        aarch64 GPU (DeltaAI): VLM plans for arms full, nolift, 2d (slurm/deltaai/vlm_arms.sbatch)
  eval/e2/L0/P/<arm>/<task> x86 GPU (render): planner P on each arm's plans
"""
import json
import os

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = "/work/hdd/bjmd/sbhattacharya5/l3d"
PY = f"{D}/envs/robotwin/bin/python"
LEVEL = "L0"
tasks = [t for t, c in yaml.safe_load(open(os.path.join(ROOT, "configs", "tasks.yaml")))["tasks"].items()
         if c["split"] == "train"]
seeds = {t: ("0:50" if t == "click_bell" else "0:20") for t in tasks}
groups = [tasks[:5], tasks[5:]]
units = []
for t in tasks:
    units.append({"id": f"frames/e2/{t}/{LEVEL}", "kind": "vlm",
                  "cmd": f"{PY} -m l3d.vlm.sim_frames --task {t} --level {LEVEL} --seeds {seeds[t]} "
                         f"--out {D}/cache/first_frames/{t}/{LEVEL}/",
                  "deps": [], "res": {"gpus": 0, "render": True, "cpus": 4, "mem_gb": 12, "est_min": 30},
                  "max_attempts": 2})
for gi, g in enumerate(groups):
    fds = " ".join(f"{D}/cache/first_frames/{t}/{LEVEL}" for t in g)
    names = " ".join(f"{t}_{LEVEL}" for t in g)
    units.append({"id": f"vlm/e2/{LEVEL}/g{gi}", "kind": "vlm",
                  "cmd": f'FRAME_DIRS="{fds}" PLAN_NAMES="{names}" bash slurm/deltaai/vlm_arms.sbatch',
                  "deps": [f"frames/e2/{t}/{LEVEL}" for t in g],
                  "res": {"gpus": 1, "cpus": 16, "mem_gb": 100, "est_min": 105, "render": False, "arch": "aarch64"},
                  "max_attempts": 2})
for gi, g in enumerate(groups):
    for t in g:
        for arm in ("full", "nolift", "2d"):
            out = f"{D}/results/eval/e2_L0/P_{arm}_{t}.jsonl"
            units.append({"id": f"eval/e2/{LEVEL}/P/{arm}/{t}", "kind": "eval",
                          "cmd": f"mkdir -p {D}/results/eval/e2_L0 && {PY} -m l3d.eval.rollout --executor P --task {t} "
                                 f"--level {LEVEL} --seeds {seeds[t]} --plan_source vlm --vlm_arm {arm} "
                                 f"--wall_limit_s 300 --out {out}",
                          "deps": [f"vlm/e2/{LEVEL}/g{gi}"],
                          "res": {"gpus": 0, "render": True, "cpus": 4, "mem_gb": 12, "est_min": 25},
                          "max_attempts": 2})
path = os.path.join(ROOT, "manifest", "e2_ladder_units.jsonl")
with open(path, "w") as f:
    for u in units:
        f.write(json.dumps(u) + "\n")
print(len(units), "units ->", path)
