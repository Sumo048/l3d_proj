"""Dataset over the training cache (l3d.data.convert): sample (episode, t) -> normalized proprio, per-arm tokens
[2 arms, 2 (current, next), TOKEN_DIM], sampled wrist cloud (+valid flag, +arm), action chunk, per-arm done label.
Augmentation (train only): token jitter/direction/field-dropout (tokens.build_token), depth noise on the sampled points.

Done label (arm a): 1 if the arm's current event completes within the next `done_window` frames (= one executed action
chunk), so that a done decision taken at a chunk boundary means "this chunk finishes the event"; masked out when the
arm has no current event."""
from __future__ import annotations
import hashlib, os
import numpy as np
import torch
from l3d.data.format import load_cache, list_cache
from l3d.policy.tokens import build_token, TOKEN_DIM


def stats_path(data_dir, names):
    root = os.path.join(os.environ.get("L3D_DATA", "/tmp"), "cache", "trackB")
    os.makedirs(root, exist_ok=True)
    h = hashlib.md5((os.path.abspath(data_dir) + "|".join(names)).encode()).hexdigest()[:10]
    return os.path.join(root, f"norm_{h}.npz")


def compute_stats(eps, path=None):
    P = np.concatenate([e.proprio for e in eps]); A = np.concatenate([e.action for e in eps])
    s = dict(p_mean=P.mean(0), p_std=P.std(0) + 1e-3, a_min=A.min(0), a_max=A.max(0))
    s["a_max"] = np.maximum(s["a_max"], s["a_min"] + 1e-3)
    if path: np.savez(path, **s)
    return s


class Normalizer:
    def __init__(self, s): self.s = {k: np.asarray(v, np.float32) for k, v in s.items()}
    def proprio(self, p): return (p - self.s["p_mean"]) / self.s["p_std"]
    def act(self, a): return 2 * (a - self.s["a_min"]) / (self.s["a_max"] - self.s["a_min"]) - 1
    def unact(self, a): return (a + 1) / 2 * (self.s["a_max"] - self.s["a_min"]) + self.s["a_min"]


def noisy_pcd(p, valid, rng, depth_std=(0.0, 0.005)):
    """p [N,3] gripper-frame metres (already sampled). Radial (depth-direction) Gaussian noise; zeros stay zeros."""
    p = p.astype(np.float32)
    if not valid:
        return p
    r = np.linalg.norm(p, axis=1, keepdims=True) + 1e-6
    return p + p / r * rng.normal(0, rng.uniform(*depth_std), (len(p), 1)).astype(np.float32)


class ChunkDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir=None, episodes=None, stats=None, horizon=16, use_pcd=False, train=True, aug=None,
                 done_window=8, seed=0, n_obs_steps=1, obs_stride=1, **_):
        self.eps = episodes if episodes is not None else [load_cache(p) for p in list_cache(data_dir)]
        for e in self.eps:  # defence in depth: convert already filters
            assert e.meta.get("instance_level", "L0") == "L0", f"{e.name}: not a train-eligible instance level"
        if stats is None:
            stats = compute_stats(self.eps, stats_path(str(data_dir), [e.name for e in self.eps]))
        self.stats, self.norm = stats, Normalizer(stats)
        self.H, self.use_pcd, self.train, self.W = horizon, use_pcd, train, done_window
        # observation history (proprio only; cloud + event tokens are current-frame only). Window = frames
        # t-(k-1)*s, ..., t-s, t (oldest first), clipped to frame 0 (= repeat frame 0 at episode start). s = obs_stride is the
        # number of frames between successive runtime act() calls (= n_action_steps), so the runtime buffer of the last k
        # act() observations equals this window. k=1: proprio [34] exactly as before.
        self.k, self.stride = int(n_obs_steps), int(obs_stride)
        self.aug = (aug if aug is not None else dict(jitter=True, dir_deg=10, drop_p=0.2)) if train else None
        self.idx = [(i, t) for i, e in enumerate(self.eps) for t in range(len(e))]
        self.rng = np.random.default_rng(seed)
        self._prop = [self.norm.proprio(e.proprio) for e in self.eps]
        self._act = [self.norm.act(e.action) for e in self.eps]

    def __len__(self): return len(self.idx)

    def __getitem__(self, k):
        i, t = self.idx[k]
        e = self.eps[i]
        ee = e.proprio[t, 14:32].reshape(2, 9)
        tok = np.zeros((2, 2, TOKEN_DIM), np.float32)
        for a in range(2):
            for r, ix in enumerate((e.cur[t, a], e.nxt[t, a])):
                tok[a, r] = build_token(e.events[ix] if ix >= 0 else None, ee, self.aug, self.rng)
        has = e.cur[t] >= 0
        done = has & ((e.done_step[t] - t) < self.W)
        a = self._act[i][t:t + self.H]
        if len(a) < self.H: a = np.concatenate([a, np.repeat(a[-1:], self.H - len(a), 0)])
        if self.k == 1: prop = self._prop[i][t]
        else: prop = self._prop[i][np.maximum(t - self.stride * np.arange(self.k - 1, -1, -1), 0)]  # [k, 34]
        out = dict(proprio=prop, tok=tok, actions=a.astype(np.float32),
                   done=done.astype(np.float32), done_mask=has.astype(np.float32))
        if self.use_pcd:
            v = bool(e.pcd_valid[t])
            p = e.pcd[t].astype(np.float32)
            out["pcd"] = noisy_pcd(p, v, self.rng) if self.train else p
            out["pcd_valid"] = np.float32(v)
            out["pcd_arm"] = np.int64(e.pcd_arm[t] if v else -1)
        return {k: torch.as_tensor(v) for k, v in out.items()}
