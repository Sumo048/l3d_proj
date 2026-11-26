"""Shared evaluation loop for every executor. Track C.

  python -m l3d.eval.rollout --executor P --task place_empty_cup,click_bell --level L0 \
      --noise_cm 0 --fields all --seeds 0:20 --shard 0/4 --plan_source oracle \
      --out $L3D_DATA/results/eval/<run_id>.jsonl [--ckpt CKPT] [--smoke]

executors: P (open-loop planner), L-blind / L-geom (learned, needs --ckpt), H (hybrid, needs --ckpt),
E (RoboTwin scripted expert, the reference for P).
Seeds: `--seeds a:b` are eval-seed INDICES; the simulator seed is SEED_BASE[level] + index
(contracts/seeds.md). One JSON line is appended (flush+fsync) after every episode; episodes already
present in --out (same key) are skipped, so a killed shard loses at most the running episode.
Plans reach the executor via l3d.events.strip_meta after perturbation/field masking.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from l3d.events import ContactEvent, load_plan, strip_meta
from l3d.eval.perturb import make_eval_plan

L3D_DATA = os.environ.get("L3D_DATA", "/work/hdd/bjmd/sbhattacharya5/l3d")
ROBOTWIN = os.path.join(L3D_DATA, "third_party", "RoboTwin")

# level -> eval-seed base (train seeds are 0..9999; contracts/seeds.md). Env config + instance level come from
# track A (l3d.labels.env.LEVEL_CONFIG: L0/L1/L3 = demo_clean "Easy", L2 = demo_randomized "Hard";
# l3d.labels.generate.LEVEL_NEEDS: instance level a seed must have at that level).
SEED_BASE = {"L0": 100000, "L1": 200000, "L2": 300000, "L3": 400000}
EXECUTORS = ("P", "L-blind", "L-geom", "H", "E")


# ------------------------------------------------------------------ pure helpers (unit-tested)
def parse_seeds(s: str) -> List[int]:
    if ":" in s:
        a, b = s.split(":")
        return list(range(int(a), int(b)))
    return [int(x) for x in s.split(",")]


def shard_seeds(seeds: List[int], shard: str) -> List[int]:
    k, n = (int(x) for x in shard.split("/"))
    assert 0 <= k < n
    return [s for i, s in enumerate(seeds) if i % n == k]


def episode_key(task, level, seed, executor, noise_cm, fields, plan_source, model_tag="") -> Tuple:
    return (task, level, int(seed), executor, float(noise_cm), fields, plan_source, model_tag)


def row_key(r: dict) -> Tuple:
    return episode_key(r["task"], r["level"], r["seed"], r["executor"], r.get("noise_cm", 0.0),
                       r.get("fields", "all"), r.get("plan_source", "oracle"), r.get("model_tag", ""))


def load_done(path: str) -> Set[Tuple]:
    done = set()
    if not os.path.exists(path):
        return done
    with open(path) as f:
        for line in f:
            try:
                done.add(row_key(json.loads(line)))
            except (json.JSONDecodeError, KeyError):
                continue  # truncated final line of a killed shard
    return done


def append_row(path: str, row: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()
        os.fsync(f.fileno())


def git_rev() -> str:
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        return subprocess.check_output(["git", "-C", here, "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


# ------------------------------------------------------------------ simulator side
def build_env_args(task: str, level: str, flags: dict, camera: bool) -> dict:
    """Track A's env args (l3d.labels.env.build_args: RoboTwin config + embodiment, chdir into RoboTwin) with
    eval overrides: no frame saving, step limit on, our observation flags. Cameras off when unused."""
    from l3d.labels.env import LEVEL_CONFIG, build_args
    args = build_args(task, LEVEL_CONFIG.get(level, "demo_clean"))
    args.update(eval_mode=True, save_data=False, save_freq=None, render_freq=0, eval_video_log=False)
    args["data_type"] = {k: bool(flags.get(k, False)) for k in
                         ("rgb", "third_view", "depth", "pointcloud", "observer", "endpose", "qpos",
                          "mesh_segmentation", "actor_segmentation")}
    if not camera:
        args["camera"]["collect_head_camera"] = False
        args["camera"]["collect_wrist_camera"] = False
    return args


def make_task_env(task: str):
    from l3d.labels.env import make_env
    return make_env(task, "demo_clean")[0]


def get_plan(plan_source: str, task: str, env_seed: int, level: str) -> List[ContactEvent]:
    """Plans come from track A's oracle (cached label sidecar; generated once by running the expert on the
    seed if missing, in its own env, BEFORE our env is set up) or track D's offline VLM cache."""
    if plan_source == "oracle":
        from l3d.labels.oracle import get_plan as oracle_get_plan
        return oracle_get_plan(task, env_seed, level)
    if plan_source == "vlm":  # UNVERIFIED path convention (track D cache)
        p = os.path.join(L3D_DATA, "cache", "vlm_specs", task, level, f"{env_seed}.json")
        with open(p) as f:
            return load_plan(f.read())
    raise ValueError(plan_source)


def instance_level_ok(task: str, level: str, env) -> Optional[str]:
    """None if the scene's object instances match the level (track A split), else the actual instance level."""
    from l3d.labels.env import get_instances
    from l3d.labels.generate import LEVEL_NEEDS
    from l3d.labels.instances import TASK_OBJECTS, episode_level
    need = LEVEL_NEEDS.get(level)
    if need is None or task not in TASK_OBJECTS:
        return None
    ilev = episode_level(task, get_instances(task, env))
    return None if ilev == need else ilev


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout()


def run_episode(env, args, ex, task, level, env_seed, plan_source, noise_cm, fields, seed_idx,
                wall_limit_s: int = 900) -> dict:
    """Run one episode; never raises (errors are recorded). Returns the result row (without meta keys)."""
    t0 = time.time()
    row = dict(task=task, level=level, seed=int(seed_idx), env_seed=int(env_seed), executor=ex.name,
               noise_cm=float(noise_cm), fields=fields, plan_source=plan_source,
               success=False, steps=0, error=None, valid=True)
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(wall_limit_s)
    try:
        from envs.utils.create_actor import UnStableError
        raw = []
        if ex.name != "E":
            try:  # before our env exists (oracle may run the expert in its own env on a cache miss)
                raw = get_plan(plan_source, task, env_seed, level)
            except Exception as e:  # noqa: BLE001  (expert failed / wrong instance level for this seed)
                row.update(valid=False, error=f"no_plan:{type(e).__name__}:{str(e)[:160]}")
                return row
        try:
            env.setup_demo(now_ep_num=0, seed=int(env_seed), is_test=True, **args)
        except UnStableError as e:
            row.update(valid=False, error=f"unstable_scene:{e}")
            return row
        bad = instance_level_ok(task, level, env)
        if bad is not None:
            row.update(valid=False, error=f"instance_level:{bad}")
            return row
        t_setup = time.time()
        plan = strip_meta(make_eval_plan(raw, env_seed, noise_cm, fields)) if raw else []
        ex.reset(env, plan)
        steps = 0
        limit = getattr(env, "step_lim", None) or 1000
        while not ex.done and not env.eval_success:
            obs = env.get_obs() if ex.needs_obs else None
            chunk = ex.step(obs)
            steps += 1
            if chunk is not None:
                for a in chunk:
                    env.take_action(a, action_type="qpos")
                    if env.eval_success or env.take_action_cnt >= limit:
                        break
                if env.take_action_cnt >= limit:
                    break
            elif ex.error is None and env.plan_success:
                try:
                    if env.check_success():
                        env.eval_success = True
                except Exception:
                    pass
        try:
            row["success"] = bool(env.eval_success or (env.plan_success and env.check_success()))
        except Exception as e:  # noqa: BLE001
            row["error"] = f"check_success:{type(e).__name__}:{e}"
        row["steps"] = steps if ex.name in ("P", "E") else int(env.take_action_cnt)
        row["sim_actions"] = int(getattr(env, "take_action_cnt", 0))
        if ex.error:
            row["error"] = ex.error
        row["t_setup_s"] = round(t_setup - t0, 2)
    except _Timeout:
        row["error"] = "wall_timeout"
    except Exception as e:  # noqa: BLE001
        row["error"] = f"{type(e).__name__}:{e}"
        row["trace"] = traceback.format_exc()[-1500:]
        if "CUDA" in str(e) or "Vulkan" in str(e) or "vk" in str(e).lower():
            row["valid"] = False
    finally:
        signal.alarm(0)
        try:
            env.close_env()
        except Exception:
            pass
        row["wall_s"] = round(time.time() - t0, 2)
    return row


def build_executor(name: str, ckpt: Optional[str], device: str):
    from l3d.eval import executors as X
    if name == "P":
        return X.PlannerExecutor()
    if name == "E":
        return X.ExpertExecutor()
    if name in ("L-blind", "L-geom"):
        return X.LearnedExecutor(ckpt, device, variant=name.split("-")[1])
    if name == "H":
        return X.HybridExecutor(ckpt, device)
    raise ValueError(name)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--executor", required=True, choices=EXECUTORS)
    ap.add_argument("--task", required=True, help="comma separated")
    ap.add_argument("--level", default="L0", choices=list(SEED_BASE))
    ap.add_argument("--noise_cm", type=float, default=0.0)
    ap.add_argument("--fields", default="all", choices=["centre", "approach", "closing", "target", "all"])
    ap.add_argument("--seeds", default="0:20")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--model_tag", default="", help="e.g. trained-seed id; part of the episode key")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--plan_source", default="oracle", choices=["oracle", "vlm"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--wall_limit_s", type=int, default=900)
    ap.add_argument("--cameras", action="store_true", help="(default now) keep cameras on for every executor")
    ap.add_argument("--no-cameras", action="store_true",
                    help="testing only: cameras off. Broke place_empty_cup success for P (0/4 vs 4/4 on, 2026-11-26)")
    ap.add_argument("--smoke", action="store_true", help="1 task, 1 seed, output to <out>.smoke")
    a = ap.parse_args(argv)

    tasks = a.task.split(",")
    seeds = shard_seeds(parse_seeds(a.seeds), a.shard)
    out = a.out
    if a.smoke:
        tasks, seeds, out = tasks[:1], seeds[:1], a.out + ".smoke"
    done = load_done(out)
    rev = git_rev()
    ex = build_executor(a.executor, a.ckpt, a.device)
    flags = dict(getattr(ex, "obs_flags", {}))
    camera = bool(ex.needs_render) or not a.no_cameras  # cameras on for all executors (same sim config everywhere)
    base = SEED_BASE[a.level]
    n_new = 0
    for task in tasks:
        todo = [s for s in seeds if episode_key(task, a.level, s, ex.name, a.noise_cm, a.fields, a.plan_source,
                                                a.model_tag) not in done]
        if not todo:
            continue
        env = make_task_env(task)
        args = build_env_args(task, a.level, flags, camera)
        for s in todo:
            row = run_episode(env, args, ex, task, a.level, base + s, a.plan_source, a.noise_cm, a.fields, s,
                              a.wall_limit_s)
            row.update(git_rev=rev, model_tag=a.model_tag, ckpt=a.ckpt, shard=a.shard, time=time.time())
            append_row(out, row)
            n_new += 1
            print(f"[{task} {a.level} s{s} {ex.name}] success={row['success']} err={row['error']} "
                  f"wall={row['wall_s']}s", flush=True)
    print(f"done: {n_new} new episodes -> {out}", flush=True)
    sys.stdout.flush()
    os._exit(0)  # RoboTwin/SAPIEN teardown can deadlock; all results are already on disk


if __name__ == "__main__":
    main()
