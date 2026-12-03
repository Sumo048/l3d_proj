"""Compare-page GIFs from rollouts ALREADY SAVED as GIFs (no simulation): crop off the 36 px caption strip, keep the
320x240 head-camera image, resample to 10 fps (real time; captures were 12.5 fps), overlay only a success/fail line,
and encode with ffmpeg's two-pass palette, stepping colours down until the file is under 1.5 MB.

  python scripts/make_compare_gifs.py --out <dir>
Writes <dir>/<task>/<method>_s<seed>.gif, <dir>/manifest.json (task, method, seed, success, poster_number, source,
note) and <dir>/missing.json (cells with no saved rollout).
"""
import argparse
import json
import os
import shutil
import subprocess
import tempfile

from PIL import Image, ImageDraw, ImageFont

D = "/work/hdd/bjmd/sbhattacharya5/l3d"
G = f"{D}/results/gifs"
FFMPEG = f"{D}/envs/robotwin/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2"
LIMIT = 1.5e6
POSTER = {"ours": "33%", "table_plane": "26%", "vlm_predicts_depth": "0%", "gt_contacts": "63%",
          "learned_subpolicy": "35.2%", "reactive": None}
TASKS = ["place_empty_cup", "place_container_plate", "click_bell", "press_stapler", "place_object_stand",
         "beat_block_hammer", "place_bread_basket", "pick_diverse_bottles", "move_can_pot", "place_shoe"]
METHODS = ["ours", "table_plane", "vlm_predicts_depth", "gt_contacts", "learned_subpolicy", "reactive"]
# first seed fixed by the request; second seed 0 where the first is not 0 (saved ground-truth GIFs are seed 0)
# Seeds: first seed fixed by the request where one exists; the rest chosen from the 160 scored L0 seeds (a VLM plan
# exists), with a valid ground-truth episode where possible (pick_diverse_bottles s0 has none, so 9 and 13).
SEEDS = {"place_empty_cup": [14, 0], "place_container_plate": [5, 0], "click_bell": [0, 1], "press_stapler": [0, 3],
         "place_object_stand": [0, 3], "beat_block_hammer": [0, 2], "place_bread_basket": [0, 1],
         "pick_diverse_bottles": [9, 13], "move_can_pot": [0, 1], "place_shoe": [0, 1], "click_alarmclock": [0, 1]}
E2 = "re-rendered 2026-11-29 with the code of the scored run; outcome matches the scored row"
EARLY = "recorded 2026-11-25/26 by an earlier GIF job (not the scored episode itself); outcome matches the scored row"
SAVED = [  # (task, method, seed, source gif, success, note)
    ("place_empty_cup", "ours", 14, f"{G}/e2/place_empty_cup_P_vlm-full_s14.gif", True, E2),
    ("beat_block_hammer", "ours", 0, f"{G}/e2/beat_block_hammer_P_vlm-full_s0.gif", False, E2),
    ("place_empty_cup", "table_plane", 14, f"{G}/e2/place_empty_cup_P_vlm-2d_s14.gif", False, E2),
    ("place_container_plate", "table_plane", 5, f"{G}/e2/place_container_plate_P_vlm-2d_s5.gif", True, E2),
    ("place_empty_cup", "vlm_predicts_depth", 14, f"{G}/e2/place_empty_cup_P_vlm-nolift_s14.gif", False, E2),
    ("place_container_plate", "vlm_predicts_depth", 5, f"{G}/e2/place_container_plate_P_vlm-nolift_s5.gif", False, E2),
    ("place_empty_cup", "gt_contacts", 0, f"{G}/place_empty_cup_P_s0.gif", True, EARLY),
    ("place_container_plate", "gt_contacts", 0, f"{G}/place_container_plate_P_s0.gif", True, EARLY),
    ("click_bell", "gt_contacts", 0, f"{G}/click_bell_P_s0.gif", True, EARLY),
]
EXCLUDED = {("press_stapler", "gt_contacts", 0):
            "a saved GIF exists (2026-11-25, success) but the scored episode on this seed failed; not the run behind the number"}


def frames_10fps(path):
    """Real-time resample to 10 fps from the source's own per-frame durations (the source GIFs were written with
    identical consecutive frames merged into longer ones, so frame count != duration / 80 ms)."""
    im = Image.open(path)
    fr, t_end = [], []
    t = 0
    try:
        while True:
            fr.append(im.convert("RGB").crop((0, 0, im.width, im.height - 36)))
            t += im.info.get("duration", 80) or 80
            t_end.append(t)
            im.seek(im.tell() + 1)
    except EOFError:
        pass
    out, j = [], 0
    for k in range(int(t // 100)):
        tk = k * 100
        while j < len(fr) - 1 and t_end[j] <= tk:
            j += 1
        out.append(fr[j])
    return out


def label(frames, success):
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
    txt = "success" if success else "fail"
    col = (46, 160, 90) if success else (205, 60, 55)
    out = []
    for f in frames:
        f = f.copy()
        d = ImageDraw.Draw(f)
        w = d.textlength(txt, font=font)
        d.rounded_rectangle((6, 6, 6 + w + 14, 30), radius=5, fill=col)
        d.text((13, 9), txt, fill=(255, 255, 255), font=font)
        out.append(f)
    return out


def encode(frames, dst):
    with tempfile.TemporaryDirectory() as td:
        for i, f in enumerate(frames):
            f.save(f"{td}/f{i:04d}.png")
        for colors in (128, 96, 64, 48, 32):
            for dither in ("bayer:bayer_scale=4", "none"):
                pal, tmp = f"{td}/pal.png", f"{td}/o.gif"
                subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-framerate", "10", "-i", f"{td}/f%04d.png",
                                "-vf", f"palettegen=max_colors={colors}:stats_mode=diff", pal], check=True)
                subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-framerate", "10", "-i", f"{td}/f%04d.png",
                                "-i", pal, "-lavfi", f"paletteuse=dither={dither}:diff_mode=rectangle",
                                "-loop", "0", tmp], check=True)
                if os.path.getsize(tmp) < LIMIT:
                    shutil.copyfile(tmp, dst)
                    return colors, dither
        raise RuntimeError(f"{dst}: over 1.5 MB at 32 colours")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    man = []
    for task, method, seed, src, ok, note in SAVED:
        os.makedirs(f"{a.out}/{task}", exist_ok=True)
        dst = f"{a.out}/{task}/{method}_s{seed}.gif"
        fr = label(frames_10fps(src), ok)
        colors, dither = encode(fr, dst)
        man.append(dict(task=task, method=method, seed=seed, success=ok, poster_number=POSTER[method],
                        file=f"{task}/{method}_s{seed}.gif", frames=len(fr), fps=10, width=fr[0].width,
                        height=fr[0].height, bytes=os.path.getsize(dst), source=os.path.relpath(src, D), note=note))
        print(f"{dst}: {len(fr)} frames, {os.path.getsize(dst) / 1e6:.2f} MB ({colors} colours, {dither})")
    have = {(m["task"], m["method"], m["seed"]) for m in man}
    missing = []
    for task in TASKS:
        seeds = SEEDS[task]
        for method in METHODS:
            if method == "reactive" and task not in ("click_bell", "press_stapler", "place_object_stand"):
                continue  # reactive cells only on these three tasks
            for s in seeds:
                if (task, method, s) in have:
                    continue
                reason = EXCLUDED.get((task, method, s), "no saved rollout")
                missing.append(dict(task=task, method=method, seed=s, reason=reason))
    for s in SEEDS["click_alarmclock"]:
        missing.append(dict(task="click_alarmclock", method="ours", seed=s,
                            reason="never run (held-out task F1: no labels, first frames or VLM plans)"))
    json.dump(man, open(f"{a.out}/manifest.json", "w"), indent=1)
    json.dump(missing, open(f"{a.out}/missing.json", "w"), indent=1)
    print(len(man), "rendered,", len(missing), "missing")


if __name__ == "__main__":
    main()
