"""Label episodes (contracts/episode_format.md) -> training cache.

    python -m l3d.data.convert --src $L3D_DATA/data/labels --dst $L3D_DATA/data/train_cache [--smoke] [--workers N]

Observations come from l3d.obs.episode_obs (the same builder eval uses), the cloud from l3d.obs.sample_pcd; nothing
is recomputed here. Only episodes with sidecar success==true and instance_level in --levels (default L0: L1 held-out
instances and 'excluded' are never trained on) are converted. Idempotent: existing outputs are skipped, files are
written to *.tmp and renamed. Output mirrors <task>/<level>/ep_*.npz. Per-frame sampling rng = default_rng([seed, t])
so a frame can be reproduced (tests).
"""
from __future__ import annotations
import argparse, glob, json, os, subprocess, sys, tempfile
import numpy as np
from l3d import obs as O
from l3d.events import ARMS, ContactEvent, dump_plan, strip_meta

N_POINTS = 256
ELIGIBLE_LEVELS = ("L0",)


def frame_rng(seed: int, t: int) -> np.random.Generator:
    return np.random.default_rng([int(seed), int(t)])


def git_rev() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=os.path.dirname(os.path.abspath(__file__)),
                              capture_output=True, text=True, timeout=10).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def eligible(side: dict, levels=ELIGIBLE_LEVELS) -> bool:
    from l3d.data.format import EVAL_SEED_MIN
    return (bool(side.get("success", False)) and side.get("instance_level") in levels
            and int(side.get("seed", EVAL_SEED_MIN)) < EVAL_SEED_MIN)  # never convert eval-seed episodes


def arm_pointers(events, event_idx, event_done, info=None):
    """Per frame and arm: cur/nxt event index (into events), done_step of cur. Pointer semantics: the arm's current
    event is the first event of its queue (events in plan order) whose done step has not passed (done_step >= t);
    after done_step the pointer moves on (what the runtime does when the done head fires)."""
    T = len(event_idx)
    cur = -np.ones((T, 2), np.int16); nxt = -np.ones((T, 2), np.int16); dstep = -np.ones((T, 2), np.int32)
    for a, name in enumerate(ARMS):
        q = [k for k, e in enumerate(events) if e.arm == name]
        d = {}
        for k in q:
            hit = np.nonzero((event_idx[:, a] == k) & (event_done[:, a] > 0))[0]
            if len(hit):
                d[k] = int(hit[0])
            elif info is not None:
                d[k] = int(info[k]["done"])
            else:
                raise ValueError(f"event {k} of arm {name} never done")
        for t in range(T):
            for j, k in enumerate(q):
                if d[k] >= t:
                    cur[t, a], dstep[t, a] = k, d[k]
                    nxt[t, a] = q[j + 1] if j + 1 < len(q) else -1
                    break
    return cur, nxt, dstep


def convert_episode(npz_path: str, json_path: str, out_path: str, rev: str = "unknown", n_points: int = N_POINTS) -> bool:
    """Convert one episode. Returns False if skipped (exists / not eligible)."""
    if os.path.exists(out_path):
        return False
    side = json.load(open(json_path))
    if not eligible(side):
        return False
    z = np.load(npz_path, allow_pickle=False)
    ep = {k: z[k] for k in z.files}
    events = [ContactEvent.from_dict(d) for d in side["events"]]
    T = len(ep["qpos"])
    prop, pcd, valid, parm = [], [], [], []
    for t in range(T):
        ob = O.episode_obs(ep, t)
        prop.append(np.concatenate([ob["qpos"], ob["ee_pose"].ravel(), ob["gripper"]]))
        p, v = O.sample_pcd(ob.get("pcd"), n_points, frame_rng(side["seed"], t))
        pcd.append(p); valid.append(v); parm.append(int(ep["wrist_arm"][t]) if (v and "wrist_arm" in ep) else -1)
    cur, nxt, dstep = arm_pointers(events, ep["event_idx"], ep["event_done"], side.get("event_info"))
    out = dict(proprio=np.stack(prop).astype(np.float32), pcd=np.stack(pcd).astype(np.float16),
               pcd_valid=np.array(valid), pcd_arm=np.array(parm, np.int8), action=ep["action_qpos"].astype(np.float32),
               events=np.array(dump_plan(strip_meta(events))), cur=cur, nxt=nxt, done_step=dstep,
               meta_src=np.array(os.path.abspath(npz_path)), meta_git_rev=np.array(rev), meta_task=np.array(side["task"]),
               meta_level=np.array(side["level"]), meta_seed=np.array(str(side["seed"])),
               meta_instance_level=np.array(side["instance_level"]))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **out)
    os.replace(tmp, out_path)
    return True


def _job(a):
    return convert_episode(*a)


def convert_all(src: str, dst: str, workers: int = 1, limit: int = None, log=print):
    rev = git_rev()
    jobs, skipped_ineligible = [], 0
    for npz in sorted(glob.glob(os.path.join(src, "**", "ep_*.npz"), recursive=True)):
        js = npz[:-4] + ".json"
        if not os.path.exists(js):
            continue
        out = os.path.join(dst, os.path.relpath(npz, src))
        if os.path.exists(out):
            continue
        if not eligible(json.load(open(js))):
            skipped_ineligible += 1
            continue
        jobs.append((npz, js, out, rev))
        if limit and len(jobs) >= limit:
            break
    if workers > 1 and len(jobs) > 1:
        import multiprocessing as mp
        with mp.Pool(workers) as pool:
            n = sum(pool.imap_unordered(_job, jobs))
    else:
        n = sum(_job(j) for j in jobs)
    log(f"convert: wrote {n}, ineligible (not success / not instance_level L0) {skipped_ineligible}, src={src} dst={dst}")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.expandvars("${L3D_DATA}/data/labels"))
    ap.add_argument("--dst", default=os.path.expandvars("${L3D_DATA}/data/train_cache"))
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--smoke", action="store_true", help="convert one episode (mock labels if src has none)")
    a = ap.parse_args()
    if a.smoke:
        if not glob.glob(os.path.join(a.src, "**", "ep_*.npz"), recursive=True):
            from l3d.data.mock import write_mock_labels
            tmp = tempfile.mkdtemp(prefix="l3d_convert_smoke_")
            a.src, a.dst = write_mock_labels(os.path.join(tmp, "labels"), 1), os.path.join(tmp, "cache")
        n = convert_all(a.src, a.dst, 1, limit=1)
        assert n == 1 or glob.glob(os.path.join(a.dst, "**", "ep_*.npz"), recursive=True)
        print("CONVERT SMOKE PASS", a.dst)
    else:
        convert_all(a.src, a.dst, a.workers)


if __name__ == "__main__":
    main()
