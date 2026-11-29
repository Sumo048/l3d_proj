"""Correct the arm-side convention error in VLM plans produced with the pre-2026-11-29 prompts.

The reasoner prompts (full/2d and nolift) told the VLM "the robot faces the camera so the robot's left arm is on the
image's right side". On RoboTwin's head camera this is wrong: the camera looks forward over the robot, and objects
the expert handles with the LEFT arm appear on the image's LEFT (65/73 left-arm L0 frames; 76/76 right-arm frames on
the image right). The VLM followed the stated rule, so its arm choice is mirrored (agreement with the oracle 15%).

This writes a corrected copy of each plan file with every event's arm swapped (left <-> right), recovering the
prompt's intended rule ("the arm closest to the object") without using any oracle information. 3D points are in
the single shared robot base frame (both arms' world_to_base are identical for aloha-agilex), so they are unchanged.
Originals are kept; the copies are <task>_<level>_armfix[_nolift|_2d].jsonl (use --vlm_plan_name <task>_<level>_armfix).

  python -m l3d.vlm.armfix --level L0
"""
from __future__ import annotations

import argparse
import glob
import json
import os

L3D_DATA = os.environ.get("L3D_DATA", "/work/hdd/bjmd/sbhattacharya5/l3d")
SWAP = {"left": "right", "right": "left"}
SUFFIXES = ("", "_nolift", "_2d")


def fix_record(r: dict) -> dict:
    r = json.loads(json.dumps(r))
    for e in r.get("events", []):
        if e.get("arm") in SWAP:
            e["arm"] = SWAP[e["arm"]]
            e.setdefault("meta", {})["armfix"] = "swapped: prompt stated a mirrored image/robot side convention"
    r["armfix"] = True
    return r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="L0")
    a = ap.parse_args(argv)
    root = os.path.join(L3D_DATA, "cache", "vlm_plans")
    tasks = sorted(os.listdir(os.path.join(L3D_DATA, "cache", "first_frames")))
    for t in tasks:
        for suf in SUFFIXES:
            src = os.path.join(root, f"{t}_{a.level}{suf}.jsonl")
            if not os.path.exists(src):
                continue
            last = {}
            for l in open(src):
                if l.strip():
                    r = json.loads(l)
                    last[r["frame_id"]] = r  # last record wins (as the rollout reads it)
            dst = os.path.join(root, f"{t}_{a.level}_armfix{suf}.jsonl")
            with open(dst + ".tmp", "w") as f:
                for fid in sorted(last):
                    f.write(json.dumps(fix_record(last[fid])) + "\n")
            os.replace(dst + ".tmp", dst)
            print(os.path.basename(dst), len(last))


if __name__ == "__main__":
    main()
