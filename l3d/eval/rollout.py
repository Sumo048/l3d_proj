"""Shared evaluation loop for every executor. Track C.

  python -m l3d.eval.rollout --executor P --task place_empty_cup,click_bell --level L0 \
      --noise_cm 0 --fields all --seeds 0:20 --shard 0/4 --plan_source oracle \
      --out $L3D_DATA/results/eval/<run_id>.jsonl [--ckpt CKPT] [--smoke]

executors: P (open-loop planner), L-blind / L-geom (learned, needs --ckpt), H (hybrid, needs --ckpt),
E (RoboTwin scripted expert, the reference for P).
Seeds: `--seeds a:b` are eval-seed INDICES; the simulator seed is SEED_BASE[level] + index
(contracts/seeds.md). One JSON line is appended (flush+fsync) after every episode; episodes already
present in --out (same key) are skipped, so a killed shard loses at most the running episode.
RoboTwin protocol: --protocol robotwin --setting easy|hard (docs/robotwin_eval_protocol.md); VLM arms: --plan_source vlm --vlm_arm full|nolift|2d.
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
SEED_BASE = {"L0": 100000, "L1": 200000, "L2": 300000, "L3": 400000,
             # RoboTwin protocol: seeds are RoboTwin's own (100000*(1+seed)...), so index == simulator seed
             "RT-Easy": 0, "RT-Hard": 0}
EXECUTORS = ("P", "L-blind", "L-geom", "H", "E")
ORACLE_PLACE_REF = "start"  # set by --oracle_place_ref (l3d.labels.oracle.rest_frame_events)
VLM_ARMS = ("full", "nolift", "2d")
_ARM_SUFFIX = {"full": "", "nolift": "_nolift", "2d": "_2d"}

# RoboTwin's published evaluation protocol (docs/robotwin_eval_protocol.md, with file:line citations).
# Easy = env_cfg/task_config/demo_clean.yml (eval_instruction: seen), Hard = demo_randomized.yml (unseen).
RT_PROTOCOL = dict(test_num=100, seed_stride=100000, max_attempts_factor=50,
                   settings={"easy": ("RT-Easy", "demo_clean", "seen"), "hard": ("RT-Hard", "demo_randomized", "unseen")})


def robotwin_start_seed(seed_arg: int = 0) -> int:
    """scripts/eval_policy_xpolicylab.py:306: st_seed = 100000 * (1 + seed)."""
    return RT_PROTOCOL["seed_stride"] * (1 + int(seed_arg))


def robotwin_max_attempts(test_num: int = 100, workers: int = 1) -> int:
    """scripts/eval_policy_xpolicylab.py:370-372 (batch mode cap on tried seeds; sequential mode has no cap)."""
    return max(test_num * RT_PROTOCOL["max_attempts_factor"], workers * 20)


def robotwin_seed_stream(seed_arg: int = 0, test_num: int = 100):
    """Candidate env seeds in RoboTwin's order: st_seed, st_seed+1, ... Invalid ones (unstable scene, failed expert
    check, setup error) are skipped by the caller and the next seed is tried until `test_num` valid episodes."""
    st = robotwin_start_seed(seed_arg)
    yield from range(st, st + robotwin_max_attempts(test_num))


def vlm_plan_file(task: str, level: str, arm: str = "full", name: Optional[str] = None) -> str:
    """cache/vlm_plans/<name>[_nolift|_2d].jsonl, name defaults to <task>_<level> (l3d.vlm.plan --arm)."""
    if arm not in VLM_ARMS:
        raise ValueError(arm)
    return os.path.join(L3D_DATA, "cache", "vlm_plans", f"{name or f'{task}_{level}'}{_ARM_SUFFIX[arm]}.jsonl")


class VlmPlanFailed(Exception):
    """The VLM arm produced no usable plan for this frame: a failed episode (not an invalid seed)."""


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


def _load_vlm_jsonl(path: str, frame_id: str) -> List[ContactEvent]:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    rec = None
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r["frame_id"] == frame_id:
                    rec = r
    if rec is None:
        raise LookupError(f"{frame_id} not in {path}")
    if rec.get("status") != "ok":
        raise VlmPlanFailed(str(rec.get("status")))
    return [ContactEvent.from_dict(e) for e in rec["events"]]


def get_plan(plan_source: str, task: str, env_seed: int, level: str, vlm_arm: str = "full",
             protocol: Optional[str] = None, vlm_plan_name: Optional[str] = None) -> List[ContactEvent]:
    """Plans come from track A's oracle (cached label sidecar; generated once by running the expert on the
    seed if missing, in its own env, BEFORE our env is set up) or track D's offline VLM cache."""
    if plan_source == "oracle":
        from l3d.labels.oracle import get_plan as oracle_get_plan
        return oracle_get_plan(task, env_seed, level, want_instance_filter=protocol is None, place_ref=ORACLE_PLACE_REF)
    if plan_source == "vlm":
        fid = f"{level}_s{env_seed - SEED_BASE[level]:06d}"  # first-frame id (contracts/first_frame_format.md)
        if vlm_arm != "full":
            return _load_vlm_jsonl(vlm_plan_file(task, level, vlm_arm, vlm_plan_name), fid)
        p = os.path.join(L3D_DATA, "cache", "vlm_specs", task, level, f"{env_seed}.json")  # UNVERIFIED (track D)
        if os.path.exists(p):
            with open(p) as f:
                return load_plan(f.read())
        return _load_vlm_jsonl(vlm_plan_file(task, level, "full", vlm_plan_name), fid)  # fallback: plan.py cache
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
                wall_limit_s: int = 900, vlm_arm: str = "full", protocol: bool = False,
                vlm_plan_name: Optional[str] = None, setup_limit_s: int = 1800) -> dict:
    """Run one episode; never raises (errors are recorded). Returns the result row (without meta keys).

    Setup (env.setup_demo, incl. cuRobo/Warp kernel compiles on a fresh cache) has its own limit `setup_limit_s`; the
    episode's `wall_limit_s` starts after setup. Any error or timeout before setup completes is infrastructure, not
    the executor: the row is invalid and carries env_broken=True so the caller rebuilds the env (2026-11-29: a setup
    timeout left env.robot half-built and every later episode crashed in 0.1 s, counted as valid failures)."""
    t0 = time.time()
    row = dict(task=task, level=level, seed=int(seed_idx), env_seed=int(env_seed), executor=ex.name,
               noise_cm=float(noise_cm), fields=fields, plan_source=plan_label(plan_source, vlm_arm),
               success=False, steps=0, error=None, valid=True)
    if plan_source == "vlm":
        row["vlm_arm"] = vlm_arm
    if protocol:
        row["protocol"] = "robotwin"
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(setup_limit_s)
    stage = "setup"
    try:
        from envs.utils.create_actor import UnStableError
        raw = []
        if ex.name != "E":
            try:  # before our env exists (oracle may run the expert in its own env on a cache miss)
                if protocol and plan_source != "oracle":
                    # RoboTwin's expert check (eval_policy_xpolicylab.py:806-826): a seed whose expert fails is
                    # skipped for every method. The oracle plan is generated by running the expert; content unused.
                    try:
                        get_plan("oracle", task, env_seed, level, protocol="robotwin")
                    except Exception as e:  # noqa: BLE001
                        row.update(valid=False, error=f"expert_check:{type(e).__name__}:{str(e)[:160]}")
                        return row
                raw = get_plan(plan_source, task, env_seed, level, vlm_arm,
                               "robotwin" if protocol else None, vlm_plan_name)
            except VlmPlanFailed as e:  # the VLM arm failed to specify: a failed episode, seed stays valid
                row.update(error=f"vlm_plan_fail:{e}")
                return row
            except Exception as e:  # noqa: BLE001  (expert failed / wrong instance level for this seed)
                row.update(valid=False, error=f"no_plan:{type(e).__name__}:{str(e)[:160]}")
                return row
        try:
            env.setup_demo(now_ep_num=0, seed=int(env_seed), is_test=True, **args)
        except UnStableError as e:
            row.update(valid=False, error=f"unstable_scene:{e}")
            return row
        bad = None if protocol else instance_level_ok(task, level, env)  # RoboTwin has no instance split
        if bad is not None:
            row.update(valid=False, error=f"instance_level:{bad}")
            return row
        t_setup = time.time()
        stage = "episode"
        signal.alarm(wall_limit_s)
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
        from l3d.eval.success_detail import success_detail
        det = success_detail(task, env)
        if det is not None:
            row["success_detail"] = det
        if getattr(ex, "notes", None):
            row["executor_notes"] = list(ex.notes)
        row["steps"] = steps if ex.name in ("P", "E") else int(env.take_action_cnt)
        row["sim_actions"] = int(getattr(env, "take_action_cnt", 0))
        if ex.error:
            row["error"] = ex.error
        row["t_setup_s"] = round(t_setup - t0, 2)
    except _Timeout:
        row["error"] = "wall_timeout" if stage == "episode" else "setup_timeout"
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
    if stage == "setup" and row["error"] is not None and row["valid"] and not row["error"].startswith("vlm_plan_fail:"):
        row.update(valid=False, env_broken=True, error=f"setup:{row['error']}")
    return row


def plan_label(plan_source: str, vlm_arm: str = "full") -> str:
    """Row/episode-key plan_source: oracle | vlm | vlm_nolift | vlm_2d (arms must not collide in resume/aggregate)."""
    return plan_source if plan_source != "vlm" or vlm_arm == "full" else f"vlm_{vlm_arm}"


def load_valid_counts(path: str) -> Dict[Tuple, dict]:
    """key -> row for every episode already in `path` (protocol resume needs the rows, not just the keys)."""
    rows = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    rows[row_key(r)] = r
                except (json.JSONDecodeError, KeyError):
                    continue
    return rows


def build_executor(name: str, ckpt: Optional[str], device: str, p_robust: bool = False):
    from l3d.eval import executors as X
    if name == "P":
        return X.PlannerExecutor(robust=p_robust)
    if name == "E":
        return X.ExpertExecutor()
    if name in ("L-blind", "L-geom"):
        return X.LearnedExecutor(ckpt, device, variant=name.split("-")[1])
    if name == "H":
        h = X.HybridExecutor(ckpt, device)
        h.p.robust = p_robust
        return h
    raise ValueError(name)


def run_protocol(a, tasks, ex, flags, camera, out, plabel, rev) -> int:
    """RoboTwin protocol loop (scripts/eval_policy_xpolicylab.py:795-975): walk seeds st_seed, st_seed+1, ...; a seed
    that is invalid (unstable scene, failed expert check, setup error) is skipped and does not count; stop at
    test_num valid episodes. Rows are appended per seed; resuming re-reads them (invalid rows are skipped again)."""
    level, cfg, instr = RT_PROTOCOL["settings"][a.setting]
    n_new = 0
    for task in tasks:
        rows = load_valid_counts(out)
        n_valid = 0
        env = None
        for env_seed in robotwin_seed_stream(a.protocol_seed, a.test_num):
            if n_valid >= a.test_num:
                break
            key = episode_key(task, level, env_seed, ex.name, a.noise_cm, a.fields, plabel, a.model_tag)
            if key in rows:
                n_valid += bool(rows[key].get("valid", True))
                continue
            if env is None:
                env = make_task_env(task)
                args = build_env_args(task, level, flags, camera)
            row = run_episode(env, args, ex, task, level, env_seed, a.plan_source, a.noise_cm, a.fields, env_seed,
                              a.wall_limit_s, a.vlm_arm, True, a.vlm_plan_name)
            row.update(git_rev=rev, model_tag=a.model_tag, ckpt=a.ckpt, shard=a.shard, time=time.time(),
                       setting=a.setting, instruction_type=instr, task_config=cfg)
            append_row(out, row)
            n_new += 1
            if row.get("env_broken"):
                env = None  # rebuilt for the next seed
            print(f"[{task} {level} seed {env_seed} {ex.name}] valid={row['valid']} success={row['success']} "
                  f"err={row['error']} wall={row['wall_s']}s", flush=True)
            err = row.get("error") or ""
            if a.plan_source == "vlm" and err.startswith(("no_plan:LookupError", "no_plan:FileNotFoundError")):
                raise SystemExit(f"VLM plan missing for seed {env_seed} ({err}); precompute plans for the protocol "
                                 "seeds first (sim_frames --level {0} then l3d.vlm.plan); skipping would change the "
                                 "seed set".format(level))
            n_valid += bool(row["valid"])
    return n_new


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
    ap.add_argument("--oracle_place_ref", default="start", choices=["start", "rest"],
                    help="oracle place/move points at the place start (label as recorded) or at rest (grasp close; "
                         "the VLM plans' convention, for the robust planner); 'rest' is appended to the model tag")
    ap.add_argument("--p_robust", action="store_true",
                    help="planner fallbacks (A2): tilted approaches, shorter standoff, lower/yawed hover, "
                         "unconstrained lower; appends 'p_robust' to the model tag")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--plan_source", default="oracle", choices=["oracle", "vlm"])
    ap.add_argument("--vlm_arm", default="full", choices=list(VLM_ARMS),
                    help="with --plan_source vlm: full (reasoner+pointer+depth lift, default), nolift (VLM writes 3D "
                         "points), 2d (pointer pixels -> table plane); reads cache/vlm_plans/<name>[_nolift|_2d].jsonl")
    ap.add_argument("--vlm_plan_name", default=None, help="plan file stem (default <task>_<level>)")
    ap.add_argument("--protocol", default=None, choices=["robotwin"],
                    help="RoboTwin's published eval protocol: seeds 100000*(1+protocol_seed)+k skipping invalid ones "
                         "until --test_num valid episodes, demo_clean (easy) / demo_randomized (hard), their step "
                         "limits; ignores --level/--seeds; --shard splits TASKS (seeds are sequential)")
    ap.add_argument("--setting", default="easy", choices=["easy", "hard"], help="--protocol robotwin: Easy or Hard")
    ap.add_argument("--protocol_seed", type=int, default=0, help="RoboTwin's --seed (start seed = 100000*(1+seed))")
    ap.add_argument("--test_num", type=int, default=RT_PROTOCOL["test_num"], help="--protocol: valid episodes per task")
    ap.add_argument("--out", required=True)
    ap.add_argument("--wall_limit_s", type=int, default=900)
    ap.add_argument("--cameras", action="store_true", help="(default now) keep cameras on for every executor")
    ap.add_argument("--no-cameras", action="store_true",
                    help="testing only: cameras off. Broke place_empty_cup success for P (0/4 vs 4/4 on, 2026-11-26)")
    ap.add_argument("--smoke", action="store_true", help="1 task, 1 seed, output to <out>.smoke")
    a = ap.parse_args(argv)

    tasks = a.task.split(",")
    if a.vlm_arm != "full" and a.plan_source != "vlm":
        ap.error("--vlm_arm needs --plan_source vlm")
    if a.protocol:
        a.level = RT_PROTOCOL["settings"][a.setting][0]
        k, n = (int(x) for x in a.shard.split("/"))
        tasks = [t for i, t in enumerate(tasks) if i % n == k]
        seeds = []
    else:
        seeds = shard_seeds(parse_seeds(a.seeds), a.shard)
    out = a.out
    if a.smoke:
        tasks, seeds, out = tasks[:1], seeds[:1], a.out + ".smoke"
    done = load_done(out)
    plabel = plan_label(a.plan_source, a.vlm_arm)
    rev = git_rev()
    global ORACLE_PLACE_REF
    ORACLE_PLACE_REF = a.oracle_place_ref
    if a.p_robust:
        a.model_tag = (a.model_tag + "+" if a.model_tag else "") + "p_robust"
    if a.oracle_place_ref == "rest":
        a.model_tag = (a.model_tag + "+" if a.model_tag else "") + "rest"
    ex = build_executor(a.executor, a.ckpt, a.device, a.p_robust)
    flags = dict(getattr(ex, "obs_flags", {}))
    camera = bool(ex.needs_render) or not a.no_cameras  # cameras on for all executors (same sim config everywhere)
    base = SEED_BASE[a.level]
    n_new = 0
    if a.protocol:
        n_new = run_protocol(a, tasks, ex, flags, camera, out, plabel, rev)
        print(f"done: {n_new} new episodes -> {out}", flush=True)
        sys.stdout.flush()
        os._exit(0)
    for task in tasks:
        todo = [s for s in seeds if episode_key(task, a.level, s, ex.name, a.noise_cm, a.fields, plabel,
                                                a.model_tag) not in done]
        if not todo:
            continue
        env = make_task_env(task)
        args = build_env_args(task, a.level, flags, camera)
        for s in todo:
            row = run_episode(env, args, ex, task, a.level, base + s, a.plan_source, a.noise_cm, a.fields, s,
                              a.wall_limit_s, a.vlm_arm, False, a.vlm_plan_name)
            row.update(git_rev=rev, model_tag=a.model_tag, ckpt=a.ckpt, shard=a.shard, time=time.time())
            append_row(out, row)
            n_new += 1
            if row.get("env_broken"):
                env = make_task_env(task)
            print(f"[{task} {a.level} s{s} {ex.name}] success={row['success']} err={row['error']} "
                  f"wall={row['wall_s']}s", flush=True)
    print(f"done: {n_new} new episodes -> {out}", flush=True)
    sys.stdout.flush()
    os._exit(0)  # RoboTwin/SAPIEN teardown can deadlock; all results are already on disk


if __name__ == "__main__":
    main()
