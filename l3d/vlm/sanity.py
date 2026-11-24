"""Pointer sanity check: for each frame ask the pointer for named object parts, save overlays for visual checking.

  python -m l3d.vlm.sanity --frames DIR --out debug/vlm --queries queries.json --pointer-url URL
queries.json: {"queries": [{"name": "cup", "prompt_obj": "cup", "part": "body"}, ...]}  (applies to every frame)
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
from PIL import Image, ImageDraw

from l3d.vlm import plan, prompts, serve


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--pointer-url", required=True)
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args(argv)
    qs = json.load(open(a.queries))["queries"]
    cl = serve.Client(a.pointer_url, "pointer")
    os.makedirs(a.out, exist_ok=True)
    res, t0 = [], time.time()
    for d in plan.list_frames(a.frames)[: a.n]:
        fr = plan.load_frame(d)
        H, W = fr.rgb.shape[:2]
        im = Image.fromarray(fr.rgb)
        dr = ImageDraw.Draw(im)
        rec = dict(frame=fr.frame_id, instruction=fr.meta["instruction"], pts={})
        for i, q in enumerate(qs):
            kind = q.get("kind", "centre")
            p = {"centre": lambda: prompts.point_prompt_centre(q["obj"], q["part"], q.get("skill", "grasp")),
                 "fingers": lambda: prompts.point_prompt_fingers(q["obj"], q["part"]),
                 "target": lambda: prompts.point_prompt_target(q["target"])}[kind]()
            txt = cl.chat(fr.rgb, p, max_tokens=512)
            pts = prompts.parse_points(txt, W, H)
            rec["pts"][q["name"]] = dict(prompt=p, raw=txt, pix=pts)
            col = [(255, 0, 0), (0, 160, 0), (0, 0, 255), (255, 0, 255)][i % 4]
            for j, (u, v) in enumerate(pts):
                dr.ellipse([u - 5, v - 5, u + 5, v + 5], outline=col, width=2)
                dr.text((u + 6, v - 6), f"{q['name']}{j}", fill=col)
        im.save(os.path.join(a.out, fr.frame_id + ".png"))
        res.append(rec)
    json.dump(res, open(os.path.join(a.out, "sanity_raw.json"), "w"), indent=1)
    print(f"{len(res)} frames, {(time.time() - t0) / max(len(res) * len(qs), 1):.2f} s/query")


if __name__ == "__main__":
    main()
