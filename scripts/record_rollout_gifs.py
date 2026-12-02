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
    ap.add_argument("--plan_source", default="oracle", choices=["oracle", "vlm"])
    ap.add_argument("--vlm_arm", default="full", choices=["full", "nolift", "2d"])
    ap.add_argument("--vlm_plan_suffix", default="", help="plan name = <task>_L0<suffix>, e.g. _armfix")
    ap.add_argument("--episodes", default="", help="task:seed,task:seed (overrides --tasks/--seed)")
    ap.add_argument("--ckpt", default=None, help="learned skill checkpoint for H / L-* executors")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--level", default="L0", help="L2 = RoboTwin demo_randomized (random background/table texture, "
                                                  "cluttered table, random light, table height +-3 cm)")
    ap.add_argument("--p_robust", action="store_true", help="planner fallbacks + held-point tracking (A2 round 2)")
    ap.add_argument("--oracle_place_ref", default="start", choices=["start", "rest"])
    ap.add_argument("--still", action="store_true", help="also save one head-camera PNG per episode (no caption)")
    a = ap.parse_args()
    from l3d.eval import rollout as R
    R.ORACLE_PLACE_REF = a.oracle_place_ref
    os.makedirs(a.out, exist_ok=True)
    eps = ([(e.split(":")[0], int(e.split(":")[1])) for e in a.episodes.split(",")] if a.episodes
           else [(t, a.seed) for t in a.tasks.split(",")])
    tag = ("oracle" if a.plan_source == "oracle" else f"vlm-{a.vlm_arm}") + ("" if a.level == "L0" else f"_{a.level}")
    for exname in a.executors.split(","):
        ex = R.build_executor(exname, a.ckpt, "cuda", a.p_robust)
        flags = dict(getattr(ex, "obs_flags", {}))
        for task, seed in eps:
            path = os.path.join(a.out, f"{task}_{exname}_{tag}_s{seed}.gif")
            if os.path.exists(path):
                print("SKIP exists", path, flush=True)
                continue
            t0 = time.time()
            try:
                env = R.make_task_env(task)
                sink = []
                install_recorder()
                _REC.update(env=env, sink=sink, n=0)
                args = R.build_env_args(task, a.level, flags, camera=True)
                row = R.run_episode(env, args, ex, task, a.level, R.SEED_BASE[a.level] + seed, a.plan_source, 0.0, "all",
                                    seed, a.wall_limit_s, a.vlm_arm, False,
                                    f"{task}_L0{a.vlm_plan_suffix}" if a.plan_source == "vlm" else None)
                n = len(sink)
                if n:
                    spec = ("oracle contact events" if a.plan_source == "oracle" else
                            {"full": "VLM spec, pointer + depth lift", "nolift": "VLM spec, VLM writes 3D (no lift)",
                             "2d": "VLM spec, pointer on table plane (2D only)"}[a.vlm_arm])
                    label = "expert (RoboTwin scripted)" if exname == "E" else f"{exname} on {spec}"
                    scene = "randomised scene" if a.level == "L2" else a.level
                    save_gif(sink, path, f"{task} · {label}",
                             f"seed {seed} · {scene} · success={row.get('success')} · err={str(row.get('error'))[:40]}")
                    if a.still:  # one clean frame, ~60% through the episode (object in hand / at the target)
                        Image.fromarray(sink[min(n - 1, int(0.6 * n))]).save(path[:-4] + "_still.png")
                print(f"GIF {task} {exname} frames={n} success={row.get('success')} err={row.get('error')} "
                      f"wall={time.time() - t0:.0f}s -> {path if n else 'none'}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"GIFFAIL {task} {exname}: {type(e).__name__}: {e}", flush=True)
                traceback.print_exc(limit=3)
    sys.stdout.flush()
    os._exit(0)  # same teardown guard as rollout.py


if __name__ == "__main__":
    main()
