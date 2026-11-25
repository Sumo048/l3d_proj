"""GIFs of the RoboTwin scripted expert doing each task in our split (status page).

Source: RoboTwin 2.0 pre-collected dataset (HF dataset TianxingChen/RoboTwin2.0, aloha-agilex_clean_50), head-camera
video that ships with each episode. These are recordings of RoboTwin's own scripted expert, NOT our executors.
Downloads each task zip once (about 140 MB) to $L3D_DATA/cache/rt_dataset/<task>/ and extracts only the video and the
instruction of one episode. Idempotent: skips tasks whose GIF exists.

  python scripts/make_expert_gifs.py [--episode 0] [--tasks a,b,...]
"""
import argparse, glob, json, os, subprocess, sys, zipfile

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.environ.get("L3D_DATA", "/work/hdd/bjmd/sbhattacharya5/l3d")
OUT = os.path.join(ROOT, "debug", "artifact", "expert")
HF = os.path.expanduser("~/.local/bin/hf")


def fetch(task):
    dst = os.path.join(D, "cache", "rt_dataset", task)
    z = os.path.join(dst, "dataset", task, "aloha-agilex_clean_50.zip")
    if not os.path.exists(z):
        subprocess.run([HF, "download", "--repo-type", "dataset", "TianxingChen/RoboTwin2.0",
                        "--include", f"dataset/{task}/aloha-agilex_clean_50.zip", "--local-dir", dst],
                       check=True, stdout=subprocess.DEVNULL)
    return z


def extract(z, ep):
    with zipfile.ZipFile(z) as f:
        names = f.namelist()
        vid = next(n for n in names if n.endswith(f"video/episode{ep}.mp4"))
        ins = next((n for n in names if n.endswith(f"instructions/episode{ep}.json")), None)
        vdir = os.path.join(os.path.dirname(z), "extract")
        f.extract(vid, vdir)
        text = ""
        if ins:
            d = json.loads(f.read(ins))
            seen = d.get("seen") or d.get("unseen") or []
            text = seen[0] if isinstance(seen, list) and seen else str(d)[:120]
    return os.path.join(vdir, vid), text


def font(sz):
    for p in ("/usr/share/fonts/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def wrap(draw, text, f, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=f) > width and cur:
            lines.append(cur); cur = w
        else:
            cur = t
    if cur:
        lines.append(cur)
    return lines[:2]


def make_gif(task, split, video, instruction, out, step=4, dur=120):
    cap = cv2.VideoCapture(video)
    frames = []
    i = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if i % step == 0:
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))  # OpenCV decodes video as BGR
        i += 1
    if not frames:
        raise RuntimeError(f"no frames in {video}")
    H, W = frames[0].shape[:2]
    f1, f2 = font(13), font(11)
    bar = 46
    pil = []
    for k, fr in enumerate(frames):
        im = Image.new("RGB", (W, H + bar), (20, 26, 32))
        im.paste(Image.fromarray(fr), (0, 0))
        dr = ImageDraw.Draw(im)
        dr.text((6, H + 4), f"{task}  ({split})", fill=(235, 240, 245), font=f1)
        for j, line in enumerate(wrap(dr, instruction or "", f2, W - 12)):
            dr.text((6, H + 21 + 13 * j), line, fill=(170, 182, 194), font=f2)
        pil.append(im.convert("P", palette=Image.ADAPTIVE, colors=96))
    pil[0].save(out, save_all=True, append_images=pil[1:], duration=dur, loop=0, optimize=True)
    return len(frames), os.path.getsize(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--tasks", default="")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "tasks.yaml")))["tasks"]
    tasks = a.tasks.split(",") if a.tasks else list(cfg)
    os.makedirs(OUT, exist_ok=True)
    index = []
    for t in tasks:
        out = os.path.join(OUT, f"{t}.gif")
        split = "held out" if cfg[t]["split"] == "heldout" else "train"
        try:
            if t == "place_empty_cup" and os.path.isdir(os.path.join(D, "cache", "rt_probe", "x")):
                base = os.path.join(D, "cache", "rt_probe", "x", "aloha-agilex_clean_50")
                video = os.path.join(base, "video", f"episode{a.episode}.mp4")
                d = json.load(open(os.path.join(base, "instructions", f"episode{a.episode}.json")))
                instr = (d.get("seen") or [""])[0]
            else:
                video, instr = extract(fetch(t), a.episode)
            if not os.path.exists(out):
                n, sz = make_gif(t, split, video, instr, out)
            else:
                n, sz = -1, os.path.getsize(out)
            index.append({"task": t, "split": split, "gif": f"expert/{t}.gif", "instruction": instr, "bytes": sz})
            print(f"OK {t} frames={n} bytes={sz}", flush=True)
        except Exception as e:  # one task failing must not stop the rest
            print(f"FAIL {t}: {type(e).__name__}: {e}", flush=True)
    json.dump(index, open(os.path.join(OUT, "index.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
