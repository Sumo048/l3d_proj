"""Write manifest/train_units.jsonl: convert/L0 (CPU, Delta) + train/{lblind,lgeom}/s0 (1 GPU each, DeltaAI).
NOT added to the live manifest here; add with: python3 -m l3d.manifest add manifest/train_units.jsonl

Timing (measured):
- convert: ~0.02 s per episode (150-frame sim episodes) + ~10 s imports; 600 episodes ~ 15 s -> est_min 10 (generous, Lustre).
- train: ~16 steps/s at batch 256 on one GH200 (mock data, workers=0) => 100 min = 96k steps. Configured max_steps=100000
  (~104 min), so a unit normally spans 2 windows: at window end the worker gets SIGTERM, releases the unit (no attempt
  counted), the next DeltaAI worker claims it and train.py resumes from <out>/latest.pt (saved every 5 min, so <=5 min lost
  per window). Real data: ~600 eps x ~130 frames ~ 80k samples ~ 300 steps/epoch, so 100k steps = ~330 epochs; early stopping
  (val every 1000 steps, patience 10 => stops after 10k steps without val improvement) should end it far earlier.
  Hyperparameters are unchanged from the configs. Only changes: out_dir per seed via --out-dir; device/batch-size passed
  explicitly (same values as the configs).
"""
import json
import os

D = "/work/hdd/bjmd/sbhattacharya5/l3d"
TASKS = ("pick_diverse_bottles place_empty_cup place_container_plate place_object_stand place_shoe move_can_pot "
         "place_bread_basket click_bell press_stapler beat_block_hammer").split()
LABELS = [f"label/{t}/L0/s{k}of3" for t in TASKS for k in range(3)]
CONVERT_PY = f"{D}/envs/robotwin/bin/python"           # tested: convert --smoke passes with robotwin and trackB_dev
TRAIN_PY = f"{D}/envs/deltaai/train/bin/python"
MOD = "module load python/miniforge3_pytorch/2.15.0 >/dev/null 2>&1 || true"


def unit(uid, kind, cmd, deps, res, max_attempts=2):
    return {"id": uid, "kind": kind, "cmd": cmd, "deps": deps, "state": "pending", "res": res,
            "max_attempts": max_attempts, "attempts": 0, "claimed_by": None, "heartbeat": None,
            "started": None, "finished": None, "log": f"logs/units/{uid}.log"}


def main():
    out = [unit("convert/L0", "convert",
                f"{CONVERT_PY} -m l3d.data.convert --src $L3D_DATA/data/labels --dst $L3D_DATA/data/train_cache --workers 16",
                list(LABELS), {"gpus": 0, "cpus": 16, "mem_gb": 64, "est_min": 10, "render": False, "arch": "x86_64"})]
    for name in ("lblind", "lgeom"):
        cmd = (f"{MOD}; {TRAIN_PY} -m l3d.train --cfg configs/{name}.yaml --device cuda --batch-size 256 "
               f"--out-dir $L3D_DATA/ckpt/{name}_s0")
        out.append(unit(f"train/{name}/s0", "train", cmd, ["convert/L0"],
                        {"gpus": 1, "cpus": 16, "mem_gb": 100, "est_min": 100, "render": False, "arch": "aarch64"},
                        max_attempts=3))
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "manifest", "train_units.jsonl")
    with open(path, "w") as f:
        f.write("\n".join(json.dumps(u) for u in out) + "\n")
    print(len(out), "units ->", os.path.normpath(path))


if __name__ == "__main__":
    main()
