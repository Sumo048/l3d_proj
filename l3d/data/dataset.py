"""Dataset: samples (episode, t) -> normalized proprio, current/next event tokens, optional pcd, action chunk, done label.
Augmentation (train only): token jitter/direction/field-dropout (in tokens.build_token), pcd depth noise + subsample."""
from __future__ import annotations
import hashlib, os
import numpy as np
import torch
from l3d.data.format import load_episode, list_episodes
from l3d.policy.tokens import build_token, TOKEN_DIM

DONE_TAIL = 3  # done label = 1 on the last DONE_TAIL steps of an event segment (hindsight segmentation)


def stats_path(data_dir, names):
    root = os.path.join(os.environ.get("L3D_DATA", "/tmp"), "cache", "trackB")
    os.makedirs(root, exist_ok=True)
    h = hashlib.md5((os.path.abspath(data_dir) + "|".join(names)).encode()).hexdigest()[:10]
    return os.path.join(root, f"norm_{h}.npz")


def compute_stats(eps, path=None):
    P = np.concatenate([e.proprio() for e in eps]); A = np.concatenate([e.action for e in eps])
    s = dict(p_mean=P.mean(0), p_std=P.std(0) + 1e-3, a_min=A.min(0), a_max=A.max(0))
    s["a_max"] = np.maximum(s["a_max"], s["a_min"] + 1e-3)
    if path: np.savez(path, **s)
    return s


class Normalizer:
    def __init__(self, s): self.s = {k: np.asarray(v, np.float32) for k, v in s.items()}
    def proprio(self, p): return (p - self.s["p_mean"]) / self.s["p_std"]
    def act(self, a): return 2 * (a - self.s["a_min"]) / (self.s["a_max"] - self.s["a_min"]) - 1
    def unact(self, a): return (a + 1) / 2 * (self.s["a_max"] - self.s["a_min"]) + self.s["a_min"]


def noisy_pcd(p, rng, n_out=256, depth_std=(0.0, 0.005)):
    """p [N,3] gripper-frame metres. Radial (depth-direction) Gaussian noise + resample to n_out."""
    p = p.astype(np.float32)
    idx = rng.choice(len(p), n_out, replace=len(p) < n_out)
    p = p[idx]
    r = np.linalg.norm(p, axis=1, keepdims=True) + 1e-6
    return p + p / r * rng.normal(0, rng.uniform(*depth_std), (n_out, 1)).astype(np.float32)


class ChunkDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir, episodes=None, stats=None, horizon=16, use_pcd=False, train=True, aug=None, n_pts=256, seed=0):
        paths = list_episodes(data_dir)
        self.eps = episodes if episodes is not None else [load_episode(p) for p in paths]
        if stats is None:
            stats = compute_stats(self.eps, stats_path(data_dir, [e.name for e in self.eps]))
        self.stats, self.norm = stats, Normalizer(stats)
        self.H, self.use_pcd, self.train, self.n_pts = horizon, use_pcd, train, n_pts
        self.aug = (aug if aug is not None else dict(jitter=True, dir_deg=10, drop_p=0.2)) if train else None
        self.idx = [(i, t) for i, e in enumerate(self.eps) for t in range(len(e))]
        self.rng = np.random.default_rng(seed)
        self._prop = [self.norm.proprio(e.proprio()) for e in self.eps]
        self._act = [self.norm.act(e.action) for e in self.eps]

    def __len__(self): return len(self.idx)

    def __getitem__(self, k):
        i, t = self.idx[k]
        e = self.eps[i]
        ev = int(np.searchsorted(e.bounds, t, side="right") - 1)
        ev = min(ev, len(e.events) - 1)
        end = e.bounds[ev + 1]
        nxt = e.events[ev + 1] if ev + 1 < len(e.events) else None
        ee = e.ee_pose[t]
        a = self._act[i][t:t + self.H]
        if len(a) < self.H: a = np.concatenate([a, np.repeat(a[-1:], self.H - len(a), 0)])
        out = dict(proprio=self._prop[i][t],
                   tok_cur=build_token(e.events[ev], ee, self.aug, self.rng),
                   tok_next=build_token(nxt, ee, self.aug, self.rng),
                   actions=a.astype(np.float32), done=np.float32(t >= end - DONE_TAIL))
        if self.use_pcd:
            out["pcd"] = noisy_pcd(e.pcd[t], self.rng, self.n_pts) if self.train else e.pcd[t][:self.n_pts].astype(np.float32)
        return {k: torch.as_tensor(v) for k, v in out.items()}
