"""Multi-skill diffusion policy: event tokens + proprio (+ PointNet wrist cloud) -> action chunk.
1D conditional UNet + FiLM follows Chi et al. Diffusion Policy (the RoboTwin DP head). RoboTwin's copy was not
available in the checkout (XPolicyLab/ is empty), so this is a re-implementation; image encoder replaced."""
from __future__ import annotations
import math
import torch, torch.nn as nn, torch.nn.functional as F


class SinEmb(nn.Module):
    def __init__(s, d):
        super().__init__(); s.d = d

    def forward(s, x):
        h = s.d // 2
        e = torch.exp(torch.arange(h, device=x.device) * -(math.log(10000) / (h - 1)))
        e = x[:, None].float() * e[None]
        return torch.cat([e.sin(), e.cos()], -1)


class Block(nn.Module):
    def __init__(s, i, o, k, g=8):
        super().__init__(); s.c = nn.Conv1d(i, o, k, padding=k // 2); s.n = nn.GroupNorm(g, o)

    def forward(s, x): return F.mish(s.n(s.c(x)))


class ResBlock(nn.Module):
    def __init__(s, i, o, cond, k=5):
        super().__init__()
        s.b1, s.b2 = Block(i, o, k), Block(o, o, k)
        s.film = nn.Linear(cond, o * 2)
        s.res = nn.Conv1d(i, o, 1) if i != o else nn.Identity()

    def forward(s, x, c):
        h = s.b1(x)
        sc, sh = s.film(F.mish(c)).chunk(2, -1)
        h = sc[..., None] * h + sh[..., None]
        return s.b2(h) + s.res(x)


class UNet1D(nn.Module):
    def __init__(s, in_dim, cond_dim, dims=(128, 256, 512), tdim=128):
        super().__init__()
        s.temb = nn.Sequential(SinEmb(tdim), nn.Linear(tdim, tdim * 4), nn.Mish(), nn.Linear(tdim * 4, tdim))
        c = tdim + cond_dim
        ch = [in_dim] + list(dims)
        s.down = nn.ModuleList()
        for n, (i, o) in enumerate(zip(ch[:-1], ch[1:])):
            last = n == len(ch) - 2
            s.down.append(nn.ModuleList([ResBlock(i, o, c), ResBlock(o, o, c),
                                         nn.Identity() if last else nn.Conv1d(o, o, 3, 2, 1)]))
        s.mid = nn.ModuleList([ResBlock(dims[-1], dims[-1], c), ResBlock(dims[-1], dims[-1], c)])
        s.up = nn.ModuleList()
        rev = list(reversed(dims))
        for n in range(len(dims) - 1):
            i, o = rev[n], rev[n + 1]
            s.up.append(nn.ModuleList([ResBlock(i * 2, o, c), ResBlock(o, o, c), nn.ConvTranspose1d(o, o, 4, 2, 1)]))
        s.final = nn.Sequential(Block(dims[0], dims[0], 5), nn.Conv1d(dims[0], in_dim, 1))

    def forward(s, x, t, cond):
        in_shape = tuple(x.shape)
        x = x.transpose(1, 2)
        c = torch.cat([s.temb(t), cond], -1)
        hs = []
        for r1, r2, d in s.down:
            x = r2(r1(x, c), c); hs.append(x); x = d(x)
        for m in s.mid:
            x = m(x, c)
        for r1, r2, u in s.up:
            skip = hs.pop()
            x = torch.cat([x, skip], 1); x = r2(r1(x, c), c); x = u(x)
        out = s.final(x).transpose(1, 2)
        assert out.shape == in_shape, f"UNet output {tuple(out.shape)} != input {in_shape}"
        return out


class PointNet(nn.Module):
    def __init__(s, out=256):
        super().__init__()
        s.mlp = nn.Sequential(nn.Linear(3, 64), nn.LayerNorm(64), nn.ReLU(), nn.Linear(64, 128), nn.LayerNorm(128),
                              nn.ReLU(), nn.Linear(128, 256))
        s.out = nn.Sequential(nn.Linear(512, out), nn.ReLU())

    def forward(s, p):  # [B,N,3] gripper frame, metres
        h = s.mlp(p * 10.0)
        return s.out(torch.cat([h.max(1)[0], h.mean(1)], -1))


def mlp(i, o, h=256): return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o))


class Sched:
    def __init__(s, T=100):
        s.T = T
        x = torch.linspace(0, T, T + 1, dtype=torch.float64)
        ac = torch.cos(((x / T) + 0.008) / 1.008 * math.pi / 2) ** 2
        ac = ac / ac[0]
        b = (1 - ac[1:] / ac[:-1]).clamp(max=0.999)
        s.ac = torch.cumprod(1 - b, 0).float()


class L3DPolicy(nn.Module):
    """Conditioning = proprio + per-arm [current event, next event] tokens (+ wrist cloud). Per arm the two tokens are
    encoded by a shared encoder (a learned null embedding replaces absent ones), mixed, and tagged with an arm-identity
    embedding. The done head emits 2 logits (left, right arm: 'its current event completes within this chunk')."""

    def __init__(s, proprio_dim=34, action_dim=14, token_dim=68, horizon=16, use_pcd=False, emb=256,
                 dims=(128, 256, 512), train_T=100, n_obs_steps=1):
        super().__init__()
        s.H, s.A, s.use_pcd, s.k = horizon, action_dim, use_pcd, n_obs_steps
        s.pe, s.te = mlp(proprio_dim * n_obs_steps, emb), mlp(token_dim, emb)  # k=1: identical to before
        s.null = nn.Parameter(torch.zeros(2, emb))  # [role: current/next]
        s.arm_mix = nn.Linear(2 * emb, emb)
        s.arm_emb = nn.Parameter(torch.randn(2, emb) * 0.02)
        s.pn = PointNet(emb) if use_pcd else None
        if use_pcd:
            s.pcd_null = nn.Parameter(torch.zeros(emb))
            s.pcd_arm_emb = nn.Embedding(3, emb)  # none / left wrist / right wrist
        cond = emb * (3 + int(use_pcd))
        s.net = UNet1D(action_dim, cond, dims)
        s.done = mlp(cond, 2, 128)
        s.sched = Sched(train_T)

    def encode(s, b):
        tok = b["tok"]  # [B,2 arms,2 roles,D]
        present = (tok[..., 6] > 0.5)[..., None]
        e = torch.where(present, s.te(tok), s.null)
        arm = F.relu(s.arm_mix(e.flatten(2))) + s.arm_emb  # [B,2,emb]
        z = [s.pe(b["proprio"].flatten(1)), arm[:, 0], arm[:, 1]]
        if s.use_pcd:
            v = b["pcd_valid"][:, None] > 0.5
            z.append(torch.where(v, s.pn(b["pcd"]), s.pcd_null) + s.pcd_arm_emb(b["pcd_arm"].long() + 1))
        return torch.cat(z, -1)

    def loss(s, b):
        c = s.encode(b); a = b["actions"]
        t = torch.randint(0, s.sched.T, (a.shape[0],), device=a.device)
        e = torch.randn_like(a)
        ac = s.sched.ac.to(a.device)[t][:, None, None]
        x = ac.sqrt() * a + (1 - ac).sqrt() * e
        pred = s.net(x, t, c)
        assert pred.shape == e.shape, (pred.shape, e.shape)
        l_d = F.mse_loss(pred, e)
        m = b["done_mask"]
        l_done = (F.binary_cross_entropy_with_logits(s.done(c), b["done"], reduction="none") * m).sum() / m.sum().clamp(min=1)
        return l_d + 0.1 * l_done, dict(diff=l_d.item(), done=l_done.item())

    @torch.no_grad()
    def sample(s, b, steps=10):
        c = s.encode(b); B = c.shape[0]
        x = torch.randn(B, s.H, s.A, device=c.device)
        ac = s.sched.ac.to(c.device)
        ts = torch.linspace(s.sched.T - 1, 0, steps).round().long()
        for i, t in enumerate(ts):
            e = s.net(x, t.expand(B).to(c.device), c)
            a_t = ac[t]
            x0 = ((x - (1 - a_t).sqrt() * e) / a_t.sqrt()).clamp(-1, 1)
            a_p = ac[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0, device=c.device)
            x = a_p.sqrt() * x0 + (1 - a_p).sqrt() * e
        return x, torch.sigmoid(s.done(c))  # [B,H,A], [B,2]
