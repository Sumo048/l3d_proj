"""Make PROBE first frames from RoboTwin pre-collected hdf5 (RGB + camera params only, no depth stored).

Depth is a synthetic TABLE-PLANE depth (ray / plane z=table_z), NOT sim depth; base frame := world. This exists only to
exercise plan.py before track A delivers real first frames. Output goes to cache/first_frames_probe/, never first_frames/.
  python -m l3d.vlm.probe_frames --src <dataset dir with data/ instructions/> --task place_empty_cup --out DIR --n 20
"""
from __future__ import annotations

import argparse
import json
import os

import cv2
import h5py
import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--table-z", type=float, default=0.74)
    ap.add_argument("--upscale", type=int, default=2)
    a = ap.parse_args(argv)
    for e in range(a.n):
        f = h5py.File(os.path.join(a.src, f"data/episode{e}.hdf5"))
        c = "observation/head_camera/"
        # RoboTwin encodes RGB arrays with cv2.imencode, so the decoded array is already RGB.
        # (Fixed 2026-11-24: an extra [:, :, ::-1] here swapped channels; the "blue cup" rendered orange.)
        im = cv2.imdecode(np.frombuffer(f[c + "rgb"][0], np.uint8), 1)
        K = f[c + "intrinsic_cv"][0].astype(np.float64)
        E = np.vstack([f[c + "extrinsic_cv"][0], [0, 0, 0, 1]]).astype(np.float64)
        c2w = np.linalg.inv(E)
        H, W = im.shape[:2]
        uu, vv = np.meshgrid(np.arange(W), np.arange(H))
        rays = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu, float)], -1)
        rw = rays @ c2w[:3, :3].T  # world dirs for unit z-depth
        z = (a.table_z - c2w[2, 3]) / rw[..., 2]
        depth = np.where(z > 0, z, 0).astype(np.float32)
        s = a.upscale
        if s > 1:
            im = cv2.resize(im, (W * s, H * s), interpolation=cv2.INTER_CUBIC)
            depth = cv2.resize(depth, (W * s, H * s), interpolation=cv2.INTER_NEAREST)
            K = K.copy()
            K[:2] *= s
            K[2, 2] = 1
        d = os.path.join(a.out, f"L0_s{e:06d}")
        os.makedirs(d, exist_ok=True)
        cv2.imwrite(os.path.join(d, "rgb.png"), im[:, :, ::-1])
        np.save(os.path.join(d, "depth.npy"), depth)
        ins = json.load(open(os.path.join(a.src, f"instructions/episode{e}.json")))["seen"][0]
        eye = np.eye(4).tolist()
        json.dump(dict(version=1, task=a.task, level=0, seed=e, instruction=ins, image_size=[im.shape[1], im.shape[0]],
                       K=K.tolist(), cam_to_world=c2w.tolist(), world_to_base=dict(left=eye, right=eye),
                       note="PROBE: synthetic table-plane depth, base:=world"), open(os.path.join(d, "meta.json"), "w"))


if __name__ == "__main__":
    main()
