"""Write first frames (head camera, after reset, before any motion) of eval episodes for the VLM stack.

  python -m l3d.vlm.sim_frames --task place_empty_cup --level L0 --seeds 0:20 \
      --out $L3D_DATA/cache/first_frames/place_empty_cup/L0/

Frame dir = <out>/L{level}_s{seed:06d}/ (contracts/first_frame_format.md): rgb.png, depth.npy (metres, z-depth),
meta.json. Seeds are eval-seed INDICES; the simulator seed is rollout.SEED_BASE[level] + index. The env is set up
exactly as rollout.run_episode does. NO oracle information is written (no object poses, instances, labels).
Idempotent: a frame dir that already holds all three files is skipped. All transforms come from l3d.frames.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from typing import Dict, Optional

import numpy as np

from l3d import frames as F

L3D_DATA = os.environ.get("L3D_DATA", "/work/hdd/bjmd/sbhattacharya5/l3d")
ROBOTWIN = os.path.join(L3D_DATA, "third_party", "RoboTwin")
FILES = ("rgb.png", "depth.npy", "meta.json")


def frame_id(level: str, seed: int) -> str:
    return f"{level}_s{seed:06d}"


def task_description(task: str) -> str:
    """RoboTwin's task-level language description (description/task_instruction/<task>.json 'full_description')."""
    p = os.path.join(ROBOTWIN, "description", "task_instruction", f"{task}.json")
    with open(p) as f:
        return json.load(f)["full_description"]


def frame_done(d: str) -> bool:
    return all(os.path.exists(os.path.join(d, f)) for f in FILES)


def write_frame(d: str, rgb: np.ndarray, depth_m: np.ndarray, K, cam_to_world, world_to_base: Dict[str, np.ndarray],
                task: str, level: str, seed: int, instruction: str, sim_seed: Optional[int] = None,
                instruction_source: str = "task_description") -> None:
    """Atomic write of one frame dir. `rgb` is uint8 HxWx3 in RGB order (PIL writes it as is)."""
    from PIL import Image
    assert rgb.dtype == np.uint8 and rgb.ndim == 3 and rgb.shape[2] == 3
    H, W = rgb.shape[:2]
    assert depth_m.shape == (H, W)
    tmp = d + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    Image.fromarray(rgb).save(os.path.join(tmp, "rgb.png"))
    np.save(os.path.join(tmp, "depth.npy"), np.asarray(depth_m, np.float32))
    meta = dict(version=1, task=task, level=(int(level[1:]) if level[1:].isdigit() else level), seed=int(seed), instruction=instruction,
                instruction_source=instruction_source, image_size=[int(W), int(H)],
                K=np.asarray(K, float).tolist(), cam_to_world=np.asarray(cam_to_world, float).tolist(),
                world_to_base={a: np.asarray(T, float).tolist() for a, T in world_to_base.items()})
    if sim_seed is not None:
        meta["sim_seed"] = int(sim_seed)
    with open(os.path.join(tmp, "meta.json"), "w") as f:
        json.dump(meta, f)
    shutil.rmtree(d, ignore_errors=True)
    os.rename(tmp, d)


# ------------------------------------------------------------------ simulator side (UNVERIFIED on GPU)
def head_rgb_depth(env):
    """Head camera (RGB uint8, z-depth metres, K, T_world_cam OpenCV) -- same camera as l3d.labels.debug."""
    cam = env.cameras.static_camera_list[env.cameras.head_camera_id]
    env._update_render()
    cam.take_picture()
    rgb = (cam.get_picture("Color")[..., :3] * 255).clip(0, 255).astype(np.uint8)
    pos = cam.get_picture("Position")
    depth = np.where(pos[..., 3] < 1, -pos[..., 2], 0.0).astype(np.float32)
    K, T_wc = F.sapien_cam_to_cv_world(cam)
    return rgb, depth, K, T_wc


def run(task: str, level: str, seeds, out: str, log=print):
    from l3d.eval import rollout as R
    todo = [i for i in seeds if not frame_done(os.path.join(out, frame_id(level, i)))]
    log(f"{task} {level}: {len(seeds) - len(todo)} done, {len(todo)} to write -> {out}")
    if not todo:
        return 0, 0
    os.makedirs(out, exist_ok=True)
    failed = 0
    instr = task_description(task)
    env = R.make_task_env(task)
    args = R.build_env_args(task, level, {}, camera=True)
    n = 0
    from envs.utils.create_actor import UnStableError
    for i in todo:
        sim_seed = R.SEED_BASE[level] + i
        try:
            env.setup_demo(now_ep_num=0, seed=int(sim_seed), is_test=True, **args)
            bad = R.instance_level_ok(task, level, env)
            if bad is not None:
                log(f"  s{i}: skipped (instance level {bad} != {level})")
                continue
            rgb, depth, K, T_wc = head_rgb_depth(env)
            w2b = {a: F.inv_T(F.T_world_base(env, a)) for a in ("left", "right")}
            write_frame(os.path.join(out, frame_id(level, i)), rgb, depth, K, T_wc, w2b, task, level, i, instr,
                        sim_seed)
            n += 1
            log(f"  s{i}: written (sim seed {sim_seed})")
        except UnStableError as e:
            log(f"  s{i}: skipped (unstable scene: {e})")
        except Exception as e:  # noqa: BLE001
            log(f"  s{i}: FAILED {type(e).__name__}: {e}")
            failed += 1
        finally:
            try:
                env.close_env()
            except Exception:
                pass
    return n, failed


def main(argv=None):
    from l3d.eval.rollout import parse_seeds, SEED_BASE
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--level", default="L0", choices=list(SEED_BASE))
    ap.add_argument("--seeds", default="0:20")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    n, failed = run(a.task, a.level, parse_seeds(a.seeds), a.out)
    sys.stdout.flush()
    # exit non-zero when seeds FAILED (not skipped) so the work queue retries instead of marking the unit done
    # (2026-11-28: a cuRobo kernel-compile race on H200 failed every seed while the unit still exited 0)
    os._exit(1 if failed else 0)  # os._exit: RoboTwin/SAPIEN teardown can deadlock


if __name__ == "__main__":
    main()
