"""Runtime wrapper for Track C.
    pol = LearnedExecutorPolicy(ckpt_path, device); pol.reset(plan); chunk = pol.act(obs); pol.event_index
obs keys (contracts/episode_format): qpos [14], ee_pose [2,9] (pos + 6D rot, base frame), gripper [2],
and for L-geom pcd [N,3] (acting arm wrist cloud, gripper frame, <=15cm). Plan must have meta stripped (done here too)."""
from __future__ import annotations
from typing import List
import numpy as np
import torch
from l3d.events import ContactEvent, strip_meta
from l3d.policy.model import L3DPolicy
from l3d.policy.tokens import build_token
from l3d.data.dataset import Normalizer


def build_model(cfg):
    m = cfg["model"]
    return L3DPolicy(horizon=m.get("horizon", 16), use_pcd=m.get("use_pcd", False), emb=m.get("emb", 256),
                     dims=tuple(m.get("dims", (128, 256, 512))))


class LearnedExecutorPolicy:
    def __init__(self, ckpt_path, device="cpu", ddim_steps=10, done_thresh=0.5):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        self.cfg, self.device = ck["cfg"], torch.device(device)
        self.model = build_model(self.cfg).to(self.device).eval()
        self.model.load_state_dict(ck["model"])
        self.norm = Normalizer(ck["stats"])
        self.use_pcd = self.model.use_pcd
        self.n_act = self.cfg["model"].get("n_action_steps", 8)
        self.ddim_steps, self.done_thresh = ddim_steps, done_thresh
        self.plan: List[ContactEvent] = []
        self.event_index = 0
        self.done_prob = 0.0

    def reset(self, plan: List[ContactEvent]):
        self.plan = strip_meta(plan)
        self.event_index = 0
        self.done_prob = 0.0

    @torch.no_grad()
    def act(self, obs: dict) -> np.ndarray:
        ee = np.asarray(obs["ee_pose"], np.float32)
        i = min(self.event_index, len(self.plan) - 1)
        nxt = self.plan[i + 1] if i + 1 < len(self.plan) else None
        prop = np.concatenate([np.asarray(obs["qpos"], np.float32).ravel(), ee.ravel(), np.asarray(obs["gripper"], np.float32).ravel()])
        b = dict(proprio=self.norm.proprio(prop), tok_cur=build_token(self.plan[i], ee), tok_next=build_token(nxt, ee))
        if self.use_pcd:
            p = np.asarray(obs["pcd"], np.float32)
            n = self.cfg["model"].get("n_points", 256)
            p = p[np.random.default_rng(0).choice(len(p), n, replace=len(p) < n)]
            b["pcd"] = p
        b = {k: torch.as_tensor(np.asarray(v, np.float32))[None].to(self.device) for k, v in b.items()}
        x, done = self.model.sample(b, self.ddim_steps)
        self.done_prob = float(done[0])
        a = self.norm.unact(x[0, :self.n_act].cpu().numpy())
        if self.done_prob > self.done_thresh and self.event_index < len(self.plan):
            self.event_index += 1  # takes effect from the next call
        return a
