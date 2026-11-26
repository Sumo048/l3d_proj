"""Label generation CLI (route A).

python -m l3d.labels.generate --task T --episodes N --out $L3D_DATA/data/labels --shard k/n [--smoke] [--level L0]
Writes <out>/<task>/<level>/ep_<seed:07d>.{npz,json}. Idempotent: existing episodes (and recorded failures) are skipped.
Needs the robotwin env + a GPU node (cuRobo expert planner; Vulkan renderer): run it as a manifest `label` unit.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

import numpy as np

L3D_DATA = os.environ.get("L3D_DATA", "/work/hdd/bjmd/sbhattacharya5/l3d")
LEVEL_NEEDS = {"L0": "L0", "L1": "L1", "L2": "L0", "L3": None}


def episode_dir(out, task, level):
    return os.path.join(out, task, level)


def ep_stem(seed):
    return f"ep_{seed:07d}"


def run_episode(task: str, seed: int, level: str, depth: bool = True, want_instance_filter: bool = True,
                debug_dir: str = None):
    """Run the expert on one seed and return (sidecar_dict, arrays_dict) or (None, reason)."""
    from l3d.labels.env import LEVEL_CONFIG, get_instances, make_env
    from l3d.labels.instances import TASK_OBJECTS, episode_level
    from l3d.labels.recorder import Recorder
    from l3d import frames as F

    config = LEVEL_CONFIG.get(level, "demo_clean")
    env, args = make_env(task, config)
    try:
        env.setup_demo(now_ep_num=0, seed=seed, **args)
    except Exception as e:  # UnStableError etc.
        return None, f"setup:{type(e).__name__}:{e}"
    try:
        inst = get_instances(task, env)
        ilev = episode_level(task, inst) if task in TASK_OBJECTS else "L0"
        need = LEVEL_NEEDS.get(level, "L0")
        if want_instance_filter and need is not None and ilev != need:
            return None, f"instance_level:{ilev}"
        rec = Recorder(env, task, depth=depth)
        head = rec.head_depth() if depth else None
        dbg = None
        if debug_dir:
            from l3d.labels.debug import head_rgb_and_cam
            dbg = head_rgb_and_cam(env)
        rec.capture(force=True)
        try:
            env.play_once()
        except Exception as e:
            return None, f"expert_exception:{type(e).__name__}:{e}"
        rec.capture(force=True)
        ok = bool(env.plan_success and env.check_success())
        if not ok:
            return None, "expert_failed"
        events, info = rec.build_events()
        if not events:
            return None, "no_events"
        arrs = rec.arrays(info)
        if head is not None:
            arrs["head_depth0"], arrs["head_intrinsic"], arrs["head_cam2base0"] = head
        side = {
            "format": 1, "task": task, "level": level, "seed": int(seed), "config": config,
            "embodiment": "aloha-agilex", "instances": inst, "instance_level": ilev, "success": True,
            "n_steps": int(len(rec.frames)), "ctrl_hz": 250.0 / 15.0, "sim_steps_per_frame": 15,
            "events": [e.to_dict() for e in events], "event_info": info,
            "T_world_base": F.T_world_base(env).tolist(),
            "objects": [{"attr": k, "name": o.get_name(), "source": getattr(o, "l3d_source", None),
                         "scale": (o.config or {}).get("scale") if hasattr(o, "config") else None}
                        for k, o in rec.objects],
        }
        if dbg is not None:
            from l3d.labels.debug import save_debug
            save_debug(os.path.join(debug_dir, f"{task}_{level}_{seed}"), dbg, side, arrs)
        return side, arrs
    except Exception as e:
        return None, f"error:{type(e).__name__}:{e}\n{traceback.format_exc()}"
    finally:
        try:
            env.close_env()
        except Exception:
            pass


def _json_default(o):
    """numpy scalars/arrays in the sidecar (first sim run 2026-11-24 failed on int64)."""
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


def save_episode(d, seed, side, arrs):
    os.makedirs(d, exist_ok=True)
    stem = os.path.join(d, ep_stem(seed))
    np.savez_compressed(stem + ".npz.tmp.npz", **arrs)
    with open(stem + ".json.tmp", "w") as f:
        json.dump(side, f, default=_json_default)
    os.replace(stem + ".json.tmp", stem + ".json")
    os.replace(stem + ".npz.tmp.npz", stem + ".npz")  # npz last: its presence marks completion


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--episodes", type=int, default=50, help="target number of successful episodes for this shard")
    ap.add_argument("--out", default=os.path.join(L3D_DATA, "data", "labels"))
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--level", default="L0", choices=["L0", "L1", "L2", "L3"])
    ap.add_argument("--start-seed", type=int, default=0)
    ap.add_argument("--max-tries", type=int, default=0, help="0 = 6 * episodes + 20")
    ap.add_argument("--no-depth", action="store_true")
    ap.add_argument("--debug-dir", default=None)
    ap.add_argument("--smoke", action="store_true", help="1 episode, depth on")
    a = ap.parse_args(argv)
    k, n = map(int, a.shard.split("/"))
    if a.smoke:
        a.episodes = 1
    d = episode_dir(a.out, a.task, a.level)
    os.makedirs(d, exist_ok=True)
    fail_path = os.path.join(d, f"failed_shard{k}of{n}.txt")
    failed = set()
    for fn in os.listdir(d):
        if fn.startswith("failed_shard"):
            for line in open(os.path.join(d, fn)):
                if line.strip():
                    failed.add(int(line.split()[0]))
    done = {int(f[3:10]) for f in os.listdir(d) if f.startswith("ep_") and f.endswith(".npz")}
    max_tries = a.max_tries or 6 * a.episodes + 20
    # count training seeds only: the oracle caches eval-seed episodes (>= 100000) in the same folder (2026-11-26)
    have = sum(1 for s in done if s % n == k and s < 100000)
    seed, tries = a.start_seed, 0
    t0 = time.time()
    while have < a.episodes and tries < max_tries:
        s = seed
        seed += 1
        if s % n != k or s in done or s in failed:
            continue
        tries += 1
        side, res = run_episode(a.task, s, a.level, depth=not a.no_depth, debug_dir=a.debug_dir)
        if side is None:
            print(f"[{a.task}] seed {s} skipped: {str(res)[:300]}", flush=True)
            with open(fail_path, "a") as f:
                f.write(f"{s} {str(res).splitlines()[0][:120]}\n")
            failed.add(s)
            continue
        save_episode(d, s, side, res)
        have += 1
        print(f"[{a.task}] seed {s} saved ({have}/{a.episodes}) T={side['n_steps']} events="
              f"{[(e['skill'], e['arm']) for e in side['events']]} {time.time() - t0:.0f}s", flush=True)
    print(f"DONE {a.task} {a.level} shard {k}/{n}: have={have} tries={tries}", flush=True)
    return 0 if have >= a.episodes else 1


if __name__ == "__main__":
    sys.exit(main())
