"""Write manifest/train_v2_units.jsonl: convert/L0_v2 (CPU, x86_64; idempotent, picks up the 40 new beat_block_hammer
episodes) + train/{lblind,lgeom}_v2/s0 (1 GPU each, aarch64). Same command style as make_train_units.py.
NOT added to the live manifest here; add with: python3 -m l3d.manifest add manifest/train_v2_units.jsonl"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_train_units import unit, CONVERT_PY, TRAIN_PY, MOD  # noqa: E402


def main():
    out = [unit("convert/L0_v2", "convert",
                f"{CONVERT_PY} -m l3d.data.convert --src $L3D_DATA/data/labels --dst $L3D_DATA/data/train_cache --workers 16",
                [], {"gpus": 0, "cpus": 16, "mem_gb": 64, "est_min": 10, "render": False, "arch": "x86_64"})]
    for name in ("lblind", "lgeom"):
        cmd = (f"{MOD}; {TRAIN_PY} -m l3d.train --cfg configs/{name}_v2.yaml --device cuda --batch-size 256 "
               f"--out-dir $L3D_DATA/ckpt/{name}_v2_s0")
        out.append(unit(f"train/{name}_v2/s0", "train", cmd, ["convert/L0_v2"],
                        {"gpus": 1, "cpus": 16, "mem_gb": 100, "est_min": 100, "render": False, "arch": "aarch64"},
                        max_attempts=3))
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "manifest", "train_v2_units.jsonl")
    with open(path, "w") as f:
        f.write("\n".join(json.dumps(u) for u in out) + "\n")
    print(len(out), "units ->", os.path.normpath(path))


if __name__ == "__main__":
    main()
