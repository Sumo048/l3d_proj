"""Gate-G1 debug: is the learned executor seeing at runtime what it saw in training?

For TRAINING seeds that have a saved label episode (identical scene), set the env up exactly as the label recorder did,
then:
  1. compare the live first observation (l3d.obs.live_obs) with the recorded one (l3d.obs.episode_obs at t=0):
     qpos, ee_pose, gripper, wrist point cloud (count, centroid) -> an observation mismatch is a bug;
  2. compare the policy's first action chunk with the recorded expert actions (action_qpos[0:8]);
  3. step closed-loop for N chunks and print joint-space distance to the recorded trajectory, the event pointer and the
     done probabilities -> compounding error vs a stuck event pointer.
Writes one JSON line per seed to $L3D_DATA/results/debug/policy_replay.jsonl and prints a readable summary.

  python scripts/debug_policy_replay.py --task place_empty_cup --seeds 3,6 --ckpt $L3D_DATA/ckpt/lgeom_s0/best.pt
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
D = os.environ.get("L3D_DATA", "/work/hdd/bjmd/sbhattacharya5/l3d")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--seeds", required=True, help="comma-separated training seeds with saved labels")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--chunks", type=int, default=12)
    a = ap.parse_args()
    from l3d import obs as O
    from l3d.eval import rollout as R
    from l3d.events import ContactEvent, strip_meta
    from l3d.policy.runtime import LearnedExecutorPolicy

    pol = LearnedExecutorPolicy(a.ckpt, "cuda")
    out_dir = os.path.join(D, "results", "debug")
    os.makedirs(out_dir, exist_ok=True)
    env = R.make_task_env(a.task)
    args = R.build_env_args(a.task, "L0", {}, camera=True)
    for s in [int(x) for x in a.seeds.split(",")]:
        stem = os.path.join(D, "data", "labels", a.task, "L0", f"ep_{s:07d}")
        if not os.path.exists(stem + ".npz"):
            print(f"seed {s}: no label file, skip", flush=True)
            continue
        z = dict(np.load(stem + ".npz"))
        side = json.load(open(stem + ".json"))
        rec = {"task": a.task, "seed": s}
        try:
            env.setup_demo(now_ep_num=0, seed=s, is_test=True, **args)
            plan = strip_meta([ContactEvent.from_dict(e) for e in side["events"]])
            pol.reset(plan)
            arm = plan[0].arm
            live = O.live_obs(env, arm, True)
            recd = O.episode_obs(z, 0)
            for k in ("qpos", "ee_pose", "gripper"):
                rec[f"obs_diff_{k}"] = float(np.abs(np.asarray(live[k]) - np.asarray(recd[k])).max())
            lp, rp = live.get("pcd"), recd.get("pcd")
            rec["pcd_n_live"], rec["pcd_n_rec"] = int(0 if lp is None else len(lp)), int(0 if rp is None else len(rp))
            if lp is not None and rp is not None and len(lp) and len(rp):
                rec["pcd_centroid_diff"] = float(np.linalg.norm(np.mean(lp, 0) - np.mean(rp, 0)))
            chunk = np.asarray(pol.act(live))
            lab = np.asarray(z["action_qpos"][: len(chunk)])
            rec["first_chunk_err_max"] = float(np.abs(chunk[: len(lab)] - lab).max())
            rec["first_chunk_err_mean"] = float(np.abs(chunk[: len(lab)] - lab).mean())
            # closed loop
            traj = []
            for c in range(a.chunks):
                if c > 0:
                    chunk = np.asarray(pol.act(O.live_obs(env, pol.pcd_arm or arm, True)))
                for act in chunk:
                    env.take_action(act, action_type="qpos")
                q = np.asarray(env.robot.get_left_arm_jointState() + env.robot.get_right_arm_jointState())
                t = min((c + 1) * len(chunk), len(z["qpos"]) - 1)
                traj.append({"chunk": c, "qpos_dist_to_rec": float(np.linalg.norm(q - z["qpos"][t])),
                             "event_index": list(pol.event_index) if hasattr(pol.event_index, "__iter__") else pol.event_index,
                             "gripper": [float(x) for x in (q[6], q[13])],
                             "rec_gripper": [float(x) for x in (z["qpos"][t][6], z["qpos"][t][13])]})
            rec["closed_loop"] = traj
            rec["success"] = bool(env.check_success())
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {e}"
        with open(os.path.join(out_dir, "policy_replay.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps({k: v for k, v in rec.items() if k != "closed_loop"}), flush=True)
        for row in rec.get("closed_loop", []):
            print("   ", json.dumps(row), flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
