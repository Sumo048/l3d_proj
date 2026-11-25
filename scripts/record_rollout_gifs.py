"""Record GIFs of OUR executors doing tasks in the simulator (status page). Orchestrator, 2026-11-24.

Runs the same episode loop as l3d.eval.rollout (run_episode) for the expert E and the planner executor P on oracle
contact events, and grabs the head camera every STRIDE physics steps by wrapping the env's scene in a proxy whose
step() passes through. Each GIF is captioned with task, executor, seed and the episode's success flag.
Failure-isolated: any error in one episode is logged and the next one runs. Results are NOT eval data (separate seeds
file, never appended to results/eval).

  python scripts/record_rollout_gifs.py --tasks place_empty_cup,click_bell --executors E,P --seed 0
"""
import argparse, os, sys, time, traceback

import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
D = os.environ.get("L3D_DATA", "/work/hdd/bjmd/sbhattacharya5/l3d")
OUT = os.path.join(D, "results", "gifs")
STRIDE = 20          # 250 Hz physics -> 12.5 fps
MAX_FRAMES = 300


_REC = {"env": None, "sink": None, "n": 0}


def install_recorder():
    """Wrap sapien.Scene.step at the class level (SAPIEN 3 defines Scene in Python, sapien/wrapper/scene.py).
    A per-instance proxy broke RoboTwin on the first run ("'Scene' object has no attribute 'scene'")."""
    import sapien
    if getattr(sapien.Scene, "_l3d_rec", False):
        return
    orig = sapien.Scene.step

    def step(self, *a, **k):
        r = orig(self, *a, **k)
        sink, env = _REC["sink"], _REC["env"]
        if sink is not None:
            _REC["n"] += 1
            if (_REC["n"] % STRIDE == 0 and len(sink) < MAX_FRAMES and env is not None
                    and getattr(env, "cameras", None) is not None and getattr(env, "scene", None) is self):
                try:
                    from l3d.labels.debug import head_rgb_and_cam
                    sink.append(head_rgb_and_cam(env)[0])
                except Exception:
                    pass
        return r
    sapien.Scene.step = step
    sapien.Scene._l3d_rec = True


def save_gif(frames, path, title, sub):
    H, W = frames[0].shape[:2]
    bar = 36
    ims = []
    for fr in frames:
        im = Image.new("RGB", (W, H + bar), (20, 26, 32))
        im.paste(Image.fromarray(fr), (0, 0))
        dr = ImageDraw.Draw(im)
        dr.text((6, H + 4), title, fill=(235, 240, 245))
        dr.text((6, H + 19), sub, fill=(170, 182, 194))
        ims.append(im.convert("P", palette=Image.ADAPTIVE, colors=96))
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=80, loop=0, optimize=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="place_empty_cup,click_bell")
    ap.add_argument("--executors", default="E,P")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wall_limit_s", type=int, default=240)
    a = ap.parse_args()
    from l3d.eval import rollout as R
    os.makedirs(OUT, exist_ok=True)
    for exname in a.executors.split(","):
        ex = R.build_executor(exname, None, "cuda")
        flags = dict(getattr(ex, "obs_flags", {}))
        for task in a.tasks.split(","):
            path = os.path.join(OUT, f"{task}_{exname}_s{a.seed}.gif")
            if os.path.exists(path):
                print("SKIP exists", path, flush=True)
                continue
            t0 = time.time()
            try:
                env = R.make_task_env(task)
                sink = []
                install_recorder()
                _REC.update(env=env, sink=sink, n=0)
                args = R.build_env_args(task, "L0", flags, camera=True)
                row = R.run_episode(env, args, ex, task, "L0", R.SEED_BASE["L0"] + a.seed, "oracle", 0.0, "all",
                                    a.seed, a.wall_limit_s)
                n = len(sink)
                if n:
                    label = "expert (RoboTwin scripted)" if exname == "E" else "planner P on oracle contact events"
                    save_gif(sink, path, f"{task} · {label}",
                             f"seed {a.seed} · L0 · success={row.get('success')} · err={str(row.get('error'))[:40]}")
                print(f"GIF {task} {exname} frames={n} success={row.get('success')} err={row.get('error')} "
                      f"wall={time.time() - t0:.0f}s -> {path if n else 'none'}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"GIFFAIL {task} {exname}: {type(e).__name__}: {e}", flush=True)
                traceback.print_exc(limit=3)
    sys.stdout.flush()
    os._exit(0)  # same teardown guard as rollout.py


if __name__ == "__main__":
    main()
