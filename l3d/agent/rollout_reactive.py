"""Reactive rollouts: the VLM controller (l3d/agent/controller.py) drives the same simulator setup as l3d.eval.rollout.

  python -m l3d.agent.rollout_reactive --task place_empty_cup,place_container_plate --level L0 --seeds 0:2 \
      --executor H --ckpt $L3D_DATA/ckpt/lgeom_s0/best.pt --out $L3D_DATA/results/eval/<run>.jsonl \
      --reasoner-url http://127.0.0.1:8100/v1 --pointer-url http://127.0.0.1:8101/v1 [--allow-success-check] [--smoke] \
      [--gif-dir DIR]

Env setup, seed convention (SEED_BASE[level] + index), cameras-on default, append-per-episode (flush+fsync) and
skip-done semantics are l3d.eval.rollout's own functions (imported, not copied). Rows have plan_source="reactive".
Final `success` is read by THIS harness from the simulator after the episode (evaluation); the controller only gets
that flag if --allow-success-check is set, and every such use is logged (row["oracle_uses"], trace "oracle": true).
"""
from __future__ import annotations

import argparse
import os
import signal
import sys
import time
import traceback
from typing import Dict, Optional

from l3d.agent.controller import Controller
from l3d.agent.sim_backend import SimBackend
from l3d.agent.tools import Toolbox
from l3d.eval import rollout as R

L3D_DATA = R.L3D_DATA
REACTIVE_EXECUTORS = ("H", "P", "L-geom", "L-blind")


def run_reactive_episode(env, args, backend_executors: Dict[str, object], a, task, level, env_seed, seed_idx,
                         reasoner, pointer, instruction: str, trace_path: str, recorder=None) -> dict:
    """One episode; never raises. Mirrors l3d.eval.rollout.run_episode's setup/teardown."""
    t0 = time.time()
    row = dict(task=task, level=level, seed=int(seed_idx), env_seed=int(env_seed), executor=a.executor, noise_cm=0.0,
               fields="all", plan_source="reactive", success=False, steps=0, error=None, valid=True)
    signal.signal(signal.SIGALRM, R._alarm)
    signal.alarm(a.wall_limit_s)
    try:
        from envs.utils.create_actor import UnStableError
        try:
            env.setup_demo(now_ep_num=0, seed=int(env_seed), is_test=True, **args)
        except UnStableError as e:
            row.update(valid=False, error=f"unstable_scene:{e}")
            return row
        bad = R.instance_level_ok(task, level, env)
        if bad is not None:
            row.update(valid=False, error=f"instance_level:{bad}")
            return row
        if a.gif_dir:
            recorder = recorder_factory(env, task, level, seed_idx, a)
        def latch_success():  # evaluation only, never shown to the agent: same per-segment check as one-shot
            try:              # (l3d.eval.rollout.run_episode), so a momentary success (a press at the bottom of its
                if env.plan_success and env.check_success():  # stroke) counts in both arms
                    env.eval_success = True
            except Exception:  # noqa: BLE001
                pass
        backend = SimBackend(env, backend_executors, a.max_steps_per_skill, a.skill_wall_s, on_segment=latch_success)
        tb = Toolbox(backend, pointer, a.executor, a.allow_success_check, log=lambda s: print("  " + s, flush=True),
                     depth=not a.no_depth)
        ctl = Controller(reasoner, tb, instruction, a.max_turns, a.max_wall_s, trace_path,
                         on_step=recorder and recorder.on_step, on_start=recorder and recorder.on_start,
                         meta=dict(task=task, level=level, seed=int(seed_idx)),
                         log=lambda s: print("  " + s, flush=True))
        try:
            summ = ctl.run()
        finally:
            # success is read by the harness after the episode, whatever happened inside the controller
            try:
                row["success"] = bool(env.eval_success or (env.plan_success and env.check_success()))
            except Exception as e:  # noqa: BLE001
                row["error"] = f"check_success:{type(e).__name__}:{e}"
        row.update(n_turns=summ["n_turns"], n_skill_calls=summ["n_skill_calls"], tool_counts=summ["tool_counts"],
                   stop_reason=summ["stop_reason"], done_reason=summ["done_reason"], oracle_uses=summ["oracle_uses"],
                   allow_success_check=bool(a.allow_success_check), depth=not a.no_depth, trace=trace_path)
        row["steps"] = int(getattr(env, "take_action_cnt", 0))
        if summ["stop_reason"] == "reasoner_error":
            row["error"] = row["error"] or "reasoner_error"
        if recorder is not None:
            gif = os.path.join(a.gif_dir, f"reactive_{task}_{a.executor}_s{seed_idx}.gif")
            recorder.save(gif, row["success"])
            row["gif"] = gif
    except R._Timeout:
        row["error"] = "wall_timeout"
    except Exception as e:  # noqa: BLE001
        row["error"] = f"{type(e).__name__}:{e}"
        row["trace_back"] = traceback.format_exc()[-1500:]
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


def recorder_factory(env, task, level, seed_idx, a):
    """GIF recorder from scripts/demo_pipeline.py (reactive mode)."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "scripts"))
    import demo_pipeline as dp
    info = dict(task=task, level=level, seed=seed_idx, executor=a.executor, ckpt=a.ckpt, plan_source="reactive")
    return dp.ReactiveRecorder(env, info)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, help="comma separated")
    ap.add_argument("--level", default="L0", choices=list(R.SEED_BASE))
    ap.add_argument("--seeds", default="0:2")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--executor", default="H", choices=REACTIVE_EXECUTORS)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--model_tag", default="reactive")
    ap.add_argument("--out", required=True)
    ap.add_argument("--reasoner-url", default=None)
    ap.add_argument("--pointer-url", default=None)
    ap.add_argument("--thinking", action="store_true", help="enable Qwen thinking for the reasoner (slow)")
    ap.add_argument("--max-turns", dest="max_turns", type=int, default=12)
    ap.add_argument("--max-wall-s", dest="max_wall_s", type=float, default=900, help="reasoner-loop wall budget")
    ap.add_argument("--wall_limit_s", type=int, default=1500, help="hard per-episode alarm (sim + models)")
    ap.add_argument("--max-steps-per-skill", dest="max_steps_per_skill", type=int, default=400)
    ap.add_argument("--skill-wall-s", dest="skill_wall_s", type=float, default=240)
    ap.add_argument("--allow-success-check", dest="allow_success_check", action="store_true",
                    help="ORACLE: give the reasoner a check_success tool (logged; off by default)")
    ap.add_argument("--no-depth", dest="no_depth", action="store_true",
                    help="no-depth arm: drop lift/surface_normal, add the nolift camera text to the first user turn")
    ap.add_argument("--no-cameras", action="store_true", help="not supported by the reactive loop (needs the head camera)")
    ap.add_argument("--trace-dir", default=None, help="default: <out dir>/<out stem>_traces")
    ap.add_argument("--gif-dir", default=None, help="write one GIF per episode (scripts/demo_pipeline.py reactive mode)")
    ap.add_argument("--mock", action="store_true", help="scripted reasoner/pointer (wiring check on a GPU node, no servers)")
    ap.add_argument("--smoke", action="store_true", help="1 task, 1 seed, output to <out>.smoke")
    a = ap.parse_args(argv)

    tasks, seeds, out = a.task.split(","), R.shard_seeds(R.parse_seeds(a.seeds), a.shard), a.out
    if a.smoke:
        tasks, seeds, out = tasks[:1], seeds[:1], a.out + ".smoke"
    trace_dir = a.trace_dir or os.path.splitext(out)[0] + "_traces"
    if a.mock:
        from l3d.agent.mock_llm import MockPointer, ScriptedReasoner
        reasoner, pointer = ScriptedReasoner([dict(name="look"), dict(name="done", arguments=dict(reason="mock"))]), MockPointer()
    else:
        if not (a.reasoner_url and a.pointer_url):
            ap.error("--reasoner-url and --pointer-url are required (or --mock)")
        from l3d.vlm import serve
        reasoner = serve.Client(a.reasoner_url, "reasoner", bool(a.thinking))
        pointer = serve.Client(a.pointer_url, "pointer")

    from l3d.vlm.sim_frames import task_description
    done = R.load_done(out)
    rev = R.git_rev()
    ex = R.build_executor(a.executor, a.ckpt, a.device)
    execs = {a.executor: ex}
    flags = dict(getattr(ex, "obs_flags", {}))
    base, n_new = R.SEED_BASE[a.level], 0
    for task in tasks:
        todo = [s for s in seeds if R.episode_key(task, a.level, s, ex.name, 0.0, "all", "reactive", a.model_tag) not in done]
        if not todo:
            continue
        env = R.make_task_env(task)
        args = R.build_env_args(task, a.level, flags, camera=True)   # cameras ON (the reactive loop needs them)
        instr = task_description(task)
        for s in todo:
            tp = os.path.join(trace_dir, f"{task}_{a.level}_s{s}.jsonl")
            row = run_reactive_episode(env, args, execs, a, task, a.level, base + s, s, reasoner, pointer, instr, tp)
            row.update(git_rev=rev, model_tag=a.model_tag, ckpt=a.ckpt, shard=a.shard, time=time.time(),
                       reasoner_url=a.reasoner_url, max_turns=a.max_turns)
            R.append_row(out, row)
            n_new += 1
            print(f"[{task} {a.level} s{s} reactive/{ex.name}] success={row['success']} turns={row.get('n_turns')} "
                  f"skills={row.get('n_skill_calls')} stop={row.get('stop_reason')} err={row['error']} "
                  f"wall={row['wall_s']}s", flush=True)
    print(f"done: {n_new} new episodes -> {out}", flush=True)
    sys.stdout.flush()
    os._exit(0)  # SAPIEN teardown can deadlock; results are on disk


if __name__ == "__main__":
    main()
