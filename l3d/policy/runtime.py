"""Runtime wrapper for Track C.
    pol = LearnedExecutorPolicy(ckpt_path, device); pol.reset(plan); chunk = pol.act(obs)
    pol.event_index -> (i_left, i_right): per-arm pointer into that arm's event queue (plan order); pol.finished.
obs = l3d.obs dict: qpos [14], ee_pose [2,9], gripper [2], pcd [N,3] or absent/None (L-geom: cloud of wrist `pol.pcd_arm`).
The plan is split into per-arm queues; each arm is conditioned on [current, next] event of its own queue (null if none)
and its pointer advances when that arm's done probability exceeds the threshold (takes effect on the next call)."""
from __future__ import annotations
from typing import List, Optional
import os

import numpy as np
import torch
from l3d.events import ARMS, ContactEvent, strip_meta
from l3d.obs import sample_pcd
from l3d.policy.model import L3DPolicy
from l3d.policy.tokens import build_token, TOKEN_DIM
from l3d.data.dataset import Normalizer


def build_model(cfg):
    m = cfg["model"]
    return L3DPolicy(horizon=m.get("horizon", 16), use_pcd=m.get("use_pcd", False), emb=m.get("emb", 256),
                     dims=tuple(m.get("dims", (128, 256, 512))), n_obs_steps=m.get("n_obs_steps", 1))


class LearnedExecutorPolicy:
    def __init__(self, ckpt_path, device="cpu", ddim_steps=10, done_thresh=0.5):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        self.cfg, self.device = ck["cfg"], torch.device(device)
        self.model = build_model(self.cfg).to(self.device).eval()
        self.model.load_state_dict(ck["model"])
        self.norm = Normalizer(ck["stats"])
        self.use_pcd = self.model.use_pcd
        self.n_act = self.cfg["model"].get("n_action_steps", 8)
        self.n_points = self.cfg["model"].get("n_points", 256)
        self.ddim_steps, self.done_thresh = ddim_steps, done_thresh
        # debug-only overrides (gate-G1 investigation, 2026-11-27); defaults unchanged when unset
        if os.environ.get("L3D_DDIM_STEPS"):
            self.ddim_steps = int(os.environ["L3D_DDIM_STEPS"])
        if os.environ.get("L3D_N_ACT"):
            self.n_act = int(os.environ["L3D_N_ACT"])
        self.k = self.cfg["model"].get("n_obs_steps", 1)
        self.hist = []  # normalized proprio of the previous act() calls (<= k-1 entries, oldest first)
        self.plan: List[ContactEvent] = []
        self.queues = [[], []]
        self.ptr = [0, 0]
        self.done_prob = (0.0, 0.0)
        self.rng = np.random.default_rng(0)

    def reset(self, plan: List[ContactEvent], seed: int = 0):
        self.plan = strip_meta(plan)
        self.queues = [[e for e in self.plan if e.arm == a] for a in ARMS]
        self.ptr = [0, 0]
        self.hist = []
        self.done_prob = (0.0, 0.0)
        self.rng = np.random.default_rng(seed)

    # ---- state exposed to the eval side
    @property
    def event_index(self):
        return tuple(self.ptr)

    def arm_finished(self, arm: str) -> bool:
        a = ARMS.index(arm)
        return self.ptr[a] >= len(self.queues[a])

    @property
    def finished(self) -> bool:
        return all(self.ptr[a] >= len(self.queues[a]) for a in range(2))

    @property
    def pcd_arm(self) -> Optional[str]:
        """Arm whose wrist cloud to pass in obs['pcd']: the last arm (left, right) that still has events (matches the
        recorder, which keeps the last active arm's wrist camera); None when finished."""
        act = [ARMS[a] for a in range(2) if self.ptr[a] < len(self.queues[a])]
        return act[-1] if act else None

    # ---- batch construction (also used by tests)
    def prepare(self, obs: dict, rng=None) -> dict:
        ee = np.asarray(obs["ee_pose"], np.float32).reshape(2, 9)
        prop = np.concatenate([np.asarray(obs["qpos"], np.float32).ravel(), ee.ravel(), np.asarray(obs["gripper"], np.float32).ravel()])
        tok = np.zeros((2, 2, TOKEN_DIM), np.float32)
        for a in range(2):
            q, p = self.queues[a], self.ptr[a]
            tok[a, 0] = build_token(q[p] if p < len(q) else None, ee)
            tok[a, 1] = build_token(q[p + 1] if p + 1 < len(q) else None, ee)
        cur = self.norm.proprio(prop)
        if self.k > 1:  # [k,34] oldest first; pad at episode start by repeating the earliest observation
            h = (self.hist + [cur])[-self.k:]
            cur = np.stack([h[0]] * (self.k - len(h)) + h).astype(np.float32)
        b = dict(proprio=cur, tok=tok)
        if self.use_pcd:
            pts, valid = sample_pcd(obs.get("pcd"), self.n_points, rng if rng is not None else self.rng)
            arm = self.pcd_arm
            b.update(pcd=pts, pcd_valid=np.float32(valid), pcd_arm=np.int64(ARMS.index(arm) if (valid and arm) else -1))
        return b

    @torch.no_grad()
    def act(self, obs: dict, rng=None) -> np.ndarray:
        b = self.prepare(obs, rng)
        b = {k: torch.as_tensor(np.asarray(v))[None].to(self.device) for k, v in b.items()}
        x, done = self.model.sample(b, self.ddim_steps)
        if self.k > 1:
            self.hist = (self.hist + [b["proprio"][0, -1].cpu().numpy()])[-(self.k - 1):]
        self.done_prob = tuple(float(d) for d in done[0])
        a = self.norm.unact(x[0, :self.n_act].cpu().numpy())
        for i in range(2):
            if self.done_prob[i] > self.done_thresh and self.ptr[i] < len(self.queues[i]):
                self.ptr[i] += 1  # takes effect from the next call
        return a
