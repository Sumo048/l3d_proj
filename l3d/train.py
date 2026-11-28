"""python -m l3d.train --cfg configs/lgeom.yaml [--smoke] [--overfit] [--resume]
Checkpoints every ckpt_minutes + at the end to <out>/latest.pt (resume picks it up); writes <out>/DONE.json when finished."""
from __future__ import annotations
import argparse, copy, glob, json, os, tempfile, time
import numpy as np, torch, yaml
from l3d.events import ContactEvent
from l3d.data.dataset import ChunkDataset, compute_stats, stats_path
from l3d.data.format import load_cache, list_cache
from l3d.policy.runtime import build_model

L3D = os.environ.setdefault("L3D_DATA", "/work/hdd/bjmd/sbhattacharya5/l3d")


def to_dev(b, d): return {k: v.to(d) for k, v in b.items()}


def evaluate_loss(model, dl, dev, n=20):
    model.eval(); tot = []
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for i, b in enumerate(dl):
            if i >= n: break
            torch.manual_seed(i)
            tot.append(model.loss(to_dev(b, dev))[0].item())
    model.train()
    return float(np.mean(tot))


def action_mse(model, ds, dev, n=64, steps=10):
    """MSE (normalized action units) of DDIM samples vs ground-truth chunk, on n evenly spaced samples of ds."""
    model.eval()
    ids = np.linspace(0, len(ds) - 1, min(n, len(ds))).astype(int)
    b = to_dev(torch.utils.data.default_collate([ds[i] for i in ids]), dev)
    with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):  # do not disturb the training RNG stream
        torch.manual_seed(0)
        x, _ = model.sample(b, steps)
    model.train()
    return float(((x - b["actions"]) ** 2).mean())


def save(path, model, opt, cfg, stats, step, best, bad):
    tmp = path + ".tmp"
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), cfg=cfg, stats=stats, step=step, best=best, bad=bad), tmp)
    os.replace(tmp, path)


def run(cfg, resume=True, max_steps=None, log=print):
    torch.set_num_threads(cfg.get("threads", 4))
    dev = torch.device(cfg.get("device", "cpu"))
    t = cfg["train"]; out = cfg["out_dir"]; os.makedirs(out, exist_ok=True)
    mc = cfg["model"]
    paths = list_cache(cfg["data_dir"])
    assert paths, f"no cached episodes under {cfg['data_dir']} (run python -m l3d.data.convert)"
    eps = [load_cache(p) for p in paths]
    nval = int(round(len(eps) * t.get("val_frac", 0.1))) if len(eps) > 1 else 0
    rng = np.random.default_rng(0); perm = rng.permutation(len(eps))  # split by episode, fixed seed
    tr_e, va_e = [eps[i] for i in perm[nval:]], [eps[i] for i in perm[:nval]]
    stats = compute_stats(tr_e, stats_path(cfg["data_dir"], [e.name for e in tr_e]))
    kw = dict(stats=stats, horizon=mc.get("horizon", 16), use_pcd=mc.get("use_pcd", False), done_window=mc.get("n_action_steps", 8),
              n_obs_steps=mc.get("n_obs_steps", 1), obs_stride=mc.get("obs_stride", mc.get("n_action_steps", 8)))
    tr = ChunkDataset(cfg["data_dir"], tr_e, train=True, aug=cfg.get("aug"), **kw)
    va = ChunkDataset(cfg["data_dir"], va_e, train=False, **kw) if va_e else None
    bs = min(t["batch_size"], len(tr))
    dl = torch.utils.data.DataLoader(tr, bs, shuffle=True, drop_last=len(tr) > bs, num_workers=t.get("workers", 0), persistent_workers=t.get("workers", 0) > 0)
    vdl = torch.utils.data.DataLoader(va, bs, shuffle=False) if va else None
    model = build_model(cfg).to(dev)
    log(f"device={dev} batch_size={bs} workers={t.get('workers', 0)}")
    log(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M  train_samples={len(tr)} val_eps={len(va_e)}")
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t.get("wd", 1e-6))
    metric = t.get("early_stop_metric", "val_loss"); assert metric in ("val_loss", "val_action_mse"), metric
    use_mse = metric == "val_action_mse"
    step, best, bad = 0, 1e9, 0
    latest = os.path.join(out, "latest.pt")
    if resume and os.path.exists(latest):
        ck = torch.load(latest, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); step, best, bad = ck["step"], ck["best"], ck["bad"]
        log(f"resumed from step {step}")
    total = max_steps or t["max_steps"]
    last_ck, t0, s0, hist = time.time(), time.time(), step, []
    model.train(); stop = False
    while step < total and not stop:
        for b in dl:
            loss, parts = model.loss(to_dev(b, dev))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); step += 1
            hist.append(loss.item())
            if step % t.get("log_every", 20) == 0:
                log(f"step {step} loss {np.mean(hist[-20:]):.4f} diff {parts['diff']:.4f} done {parts['done']:.4f} sps {(step - s0) / (time.time() - t0):.2f}")
            if vdl is not None and step % t.get("val_every", 500) == 0:
                v = evaluate_loss(model, vdl, dev)
                if use_mse:  # same DDIM sampling as action_mse(), fixed val windows (evenly spaced, deterministic)
                    t_e = time.time(); am = action_mse(model, va, dev, n=t.get("val_mse_n", 256))
                    log(f"step {step} val_loss {v:.4f} val_action_mse {am:.4f} (eval {time.time() - t_e:.1f}s) best({metric}) {best:.4f}")
                    v = am
                else:
                    log(f"step {step} val {v:.4f} best {best:.4f}")
                if v < best - (1e-4 if not use_mse else 1e-5):
                    best, bad = v, 0
                    torch.save(dict(model=model.state_dict(), cfg=cfg, stats=stats, step=step), os.path.join(out, "best.pt"))
                else:
                    bad += 1
                    if bad >= t.get("patience", 10): log("early stop"); stop = True
            if time.time() - last_ck > t.get("ckpt_minutes", 5) * 60:
                save(latest, model, opt, cfg, stats, step, best, bad); last_ck = time.time()
            if step >= total or stop: break
    save(latest, model, opt, cfg, stats, step, best, bad)
    if not os.path.exists(os.path.join(out, "best.pt")):
        torch.save(dict(model=model.state_dict(), cfg=cfg, stats=stats, step=step), os.path.join(out, "best.pt"))
    sps = (step - s0) / max(time.time() - t0, 1e-9)
    res = dict(step=step, final_loss=float(np.mean(hist[-20:])) if hist else None, best_val=best, steps_per_sec=sps,
               action_mse_train=action_mse(model, tr, dev) if len(tr) else None,
               params_M=sum(p.numel() for p in model.parameters()) / 1e6)
    json.dump(res, open(os.path.join(out, "DONE.json"), "w"))
    log(f"DONE {res}")
    return res, model, tr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--overfit", action="store_true", help="5 mock episodes, no aug, report loss + action MSE")
    ap.add_argument("--steps", type=int); ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--device", default=None, help="override cfg device (smoke/overfit default to cpu)")
    ap.add_argument("--batch-size", type=int, default=None, help="override batch size in smoke/overfit (default 32)")
    ap.add_argument("--workers", type=int, default=None, help="override dataloader workers in smoke/overfit (default 0)")
    ap.add_argument("--out-dir", default=None, help="override cfg out_dir (e.g. per-seed checkpoint dir)")
    ap.add_argument("--seed", type=int, default=None, help="torch/numpy seed for init + batch order (default: unseeded, as before)")
    a = ap.parse_args()
    if a.seed is not None:
        torch.manual_seed(a.seed); np.random.seed(a.seed)
    cfg = yaml.safe_load(open(a.cfg))
    cfg["data_dir"] = os.path.expandvars(cfg["data_dir"]); cfg["out_dir"] = os.path.expandvars(a.out_dir or cfg["out_dir"])
    logf = open(os.path.join(L3D, "logs", "trackB", f"train_{cfg['name']}{'_smoke' if a.smoke else ''}.log"), "a")
    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()
    if a.smoke or a.overfit:
        from l3d.data.mock import write_mock_dataset
        tmp = tempfile.mkdtemp(prefix=f"l3d_{cfg['name']}_")
        cfg = copy.deepcopy(cfg)
        cfg["data_dir"] = write_mock_dataset(os.path.join(tmp, "data"), n=5 if a.overfit else 6)  # mock labels -> convert
        cfg["out_dir"] = os.path.join(tmp, "out"); cfg["device"] = "cpu"; cfg["train"]["workers"] = 0
        cfg["train"].update(batch_size=a.batch_size or 32, log_every=10, val_every=10**9)
        if a.device: cfg["device"] = a.device
        if a.workers is not None: cfg["train"]["workers"] = a.workers
        if a.overfit:
            cfg["aug"] = dict(jitter=False, dir_deg=0, drop_p=0.0); cfg["train"]["val_frac"] = 0.0; cfg["train"]["lr"] = 3e-4
        steps = a.steps or (600 if a.overfit else 20)
        # smoke: run half, resume, finish -> exercises checkpoint/resume
        if a.smoke:
            run(cfg, max_steps=steps // 2, log=log)
            res, model, tr = run(cfg, max_steps=steps, log=log)
            assert json.load(open(os.path.join(cfg["out_dir"], "DONE.json")))["step"] == steps
            from l3d.policy.runtime import LearnedExecutorPolicy
            pol = LearnedExecutorPolicy(os.path.join(cfg["out_dir"], "best.pt"))
            from l3d.obs import episode_obs
            from l3d.events import load_plan
            src = sorted(glob.glob(os.path.join(os.path.dirname(cfg["data_dir"]), "labels", "**", "ep_*.npz"), recursive=True))[-1]  # dual-arm episode
            ep = dict(np.load(src)); plan = [ContactEvent.from_dict(d) for d in json.load(open(src[:-4] + ".json"))["events"]]
            pol.reset(plan)
            for t in (0, len(ep["qpos"]) // 2):
                ch = pol.act(episode_obs(ep, t))
                assert ch.shape == (cfg["model"].get("n_action_steps", 8), 14) and np.isfinite(ch).all()
            log(f"SMOKE PASS ({cfg['name']}): resumed+finished, act() chunk {ch.shape}, event_index {pol.event_index}")
        else:
            run(cfg, max_steps=steps, resume=False, log=log)
    else:
        if a.device: cfg["device"] = a.device                      # real runs honour the overrides too
        if a.batch_size: cfg["train"]["batch_size"] = a.batch_size
        if a.workers is not None: cfg["train"]["workers"] = a.workers
        run(cfg, resume=not a.no_resume, max_steps=a.steps, log=log)


if __name__ == "__main__":
    main()
