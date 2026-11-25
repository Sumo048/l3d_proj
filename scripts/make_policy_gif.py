"""policy.gif: trained L-geom on the MOCK dual-arm episode. Real model inference, mock data."""
import os, sys, json, glob
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, imageio.v2 as imageio
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from l3d import obs as O
from l3d.events import ContactEvent
from l3d.policy.runtime import LearnedExecutorPolicy
D = os.environ["L3D_DATA"]; CK = f"{D}/ckpt/mock_overfit_lgeom"; OUT = f"{ROOT}/debug/artifact"
STEP = 3
lab = sorted(glob.glob(f"{D}/debug/mock_overfit_data/labels/**/ep_*.npz", recursive=True))
npz = lab[2]; ep = dict(np.load(npz)); side = json.load(open(npz[:-4] + ".json"))
events = [ContactEvent.from_dict(e) for e in side["events"]]; info = side["event_info"]
assert {i["arm"] for i in info} == {"left", "right"}
pol = LearnedExecutorPolicy(f"{CK}/best.pt", "cpu"); pol.reset(events)
T = len(ep["qpos"]); GT = ep["action_qpos"]
ts = list(range(0, T, STEP)); chunks, ptrs, dps = {}, {}, {}
for t in ts:
    ptrs[t] = pol.event_index            # pointer in force for this call
    chunks[t] = pol.act(O.episode_obs(ep, t))
    dps[t] = pol.done_prob
final_ptr = pol.event_index
mse_all = float(np.mean([np.mean((chunks[t] - GT[np.minimum(np.arange(t, t + 8), T - 1)]) ** 2) for t in ts]))
arms = ["left", "right"]; q = {a: [i for i in info if i["arm"] == a] for a in arms}
print("T", T, "events", [(i["arm"], i["skill"], i["start"], i["done"], i["end"]) for i in info])
print("final ptr", final_ptr, "queue lens", [len(q[a]) for a in arms], "MSE", mse_all)
for a_i, a in enumerate(arms):
    first = {}
    for t in ts:
        first.setdefault(ptrs[t][a_i], t)
    print(a, "pointer first reached idx at t:", first, "| true done frames:", [i["done"] for i in q[a]], "| true end:", [i["end"] for i in q[a]])
print("max done prob per arm", [max(dps[t][k] for t in ts) for k in range(2)])
json.dump(dict(T=T, step=STEP, mse=mse_all, final_ptr=final_ptr, ptrs={t: ptrs[t] for t in ts}, dps={t: dps[t] for t in ts},
               info=info), open(f"{OUT}/policy_trace.json", "w"))
qp = ep["qpos"]; ch = []
for a in range(2):
    v = qp[:, a * 7:(a + 1) * 7].var(0); ch += [int(a * 7 + j) for j in np.argsort(-v)[:2]]
col = {"grasp": "#1f77b4", "place": "#2ca02c", "press": "#d62728", "move": "#9467bd"}
frames = []
for t in ts:
    fig = plt.figure(figsize=(6.4, 4.6), dpi=90)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1], height_ratios=[1, 1], left=.09, right=.98, top=.84, bottom=.13, wspace=.32, hspace=.5)
    ax = fig.add_subplot(gs[:, 0]); tl = fig.add_subplot(gs[0, 1]); dp = fig.add_subplot(gs[1, 1])
    cs = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    for k, c in enumerate(ch):
        ax.plot(np.arange(T), GT[:, c], color=cs[k], alpha=.25, lw=1)
        idx = np.minimum(np.arange(t, t + 8), T - 1)
        ax.plot(idx, chunks[t][:, c], color=cs[k], lw=2.6, label=f"{'LR'[k//2]} ch{c%7}")
    ax.axvline(t, color="k", lw=1); ax.set_xlim(0, T); ax.set_title("joint channels (faint = ground truth,\nbold = predicted 8-step chunk)", fontsize=8)
    ax.set_xlabel("frame", fontsize=8); ax.legend(fontsize=6, loc="best"); ax.tick_params(labelsize=7)
    for r, a in enumerate(arms):
        y = 1 - r
        for i in q[a]:
            tl.barh(y, i["end"] - i["start"], left=i["start"], height=.5, color=col[i["skill"]], alpha=.6)
            tl.text((i["start"] + i["end"]) / 2, y, i["skill"], ha="center", va="center", fontsize=7)
        p = ptrs[t][r]
        lbl = f"ptr {p}" if p < len(q[a]) else "ptr: done"
        tl.plot([t], [y + .38], marker="v", color="k", ms=7); tl.text(t, y + .5, lbl, fontsize=6, ha="center", va="bottom")
    tl.axvline(t, color="k", lw=.6); tl.set_yticks([1, 0]); tl.set_yticklabels(["left", "right"], fontsize=7); tl.set_ylim(-.5, 1.95)
    tl.set_xlim(0, T); tl.set_title("events (true segments) + policy event pointer", fontsize=8); tl.tick_params(labelsize=7)
    sofar = [u for u in ts if u <= t]
    for r, a in enumerate(arms):
        dp.plot(sofar, [dps[u][r] for u in sofar], color=["#1f77b4", "#d62728"][r], lw=1.6, marker=".", ms=3, label=a)
        for i in q[a]: dp.axvline(i["done"], color=["#1f77b4", "#d62728"][r], lw=.6, ls=":")
    dp.axhline(.5, color="gray", lw=.6, ls="--"); dp.set_xlim(0, T); dp.set_ylim(-.05, 1.05); dp.legend(fontsize=6, loc="upper left")
    dp.set_title("done prob (dotted = true done frame)", fontsize=8); dp.tick_params(labelsize=7); dp.set_xlabel("frame", fontsize=8)
    fig.suptitle("L-geom (24M params) on MOCK episodes: synthetic reach/press trajectories,\nnot simulator rollouts", fontsize=9, y=.985)
    fig.text(.5, .02, f"t = {t}/{T-1} · action MSE on this episode (predicted chunks vs recorded, joint units^2) = {mse_all:.4g}", ha="center", fontsize=7.5)
    fig.canvas.draw(); frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()); plt.close(fig)
frames += [frames[-1]] * 2
imageio.mimsave(f"{OUT}/policy.gif", frames, duration=0.5, loop=0)
print("policy.gif", os.path.getsize(f"{OUT}/policy.gif"), len(frames), frames[0].shape)
