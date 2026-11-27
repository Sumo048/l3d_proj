"""Gate-G1 debug, step 1: does replaying the EXPERT's recorded actions through the evaluation action path succeed?

Same training seed and env setup as the label recorder, then env.take_action(action_qpos[t], "qpos") for every frame t,
exactly as l3d.eval.rollout applies a learned executor's actions. If this fails where the expert succeeded, the bug is in
the action space / execution path (labels or take_action), not in the policy.
Prints per seed: success, frames replayed, final joint distance to the recorded final qpos.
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
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--key", default="action_qpos", help="action_qpos (labels) or qpos_next (qpos[t+1])")
    a = ap.parse_args()
    from l3d.eval import rollout as R
    env = R.make_task_env(a.task)
    args = R.build_env_args(a.task, "L0", {}, camera=True)
    for s in [int(x) for x in a.seeds.split(",")]:
        stem = os.path.join(D, "data", "labels", a.task, "L0", f"ep_{s:07d}")
        rec = {"task": a.task, "seed": s, "key": a.key}
        if not os.path.exists(stem + ".npz"):
            print("REPLAY", json.dumps(dict(rec, error="no label file")), flush=True)
            continue
        z = dict(np.load(stem + ".npz"))
        acts = z["action_qpos"] if a.key == "action_qpos" else np.concatenate([z["qpos"][1:], z["qpos"][-1:]])
        rec["T"] = int(len(acts))
        try:
            env.setup_demo(now_ep_num=0, seed=s, is_test=True, **args)
            q0 = np.asarray(env.robot.get_left_arm_jointState() + env.robot.get_right_arm_jointState())
            rec["start_qpos_diff"] = float(np.abs(q0 - z["qpos"][0]).max())
            ok = False
            for t, act in enumerate(acts):
                env.take_action(np.asarray(act, float), action_type="qpos")
                if env.eval_success or env.check_success():
                    ok = True
                    rec["success_at"] = t
                    break
            q = np.asarray(env.robot.get_left_arm_jointState() + env.robot.get_right_arm_jointState())
            rec["success"] = ok
            rec["final_dist"] = float(np.linalg.norm(q - z["qpos"][min(t, len(z["qpos"]) - 1)]))
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {e}"
        print("REPLAY", json.dumps(rec), flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
