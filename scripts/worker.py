#!/usr/bin/env python3
"""l3d worker: claims manifest units that fit the allocation, runs each as `bash -lc <cmd>`.
Stdlib only, Python 3.9. See contracts/manifest_format.md."""
import argparse, os, signal, socket, subprocess, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from l3d import manifest as M  # noqa: E402

HB_SEC = float(os.environ.get("L3D_HB_SEC", 60))
TICK = float(os.environ.get("L3D_TICK_SEC", 2))


def slurm_left_min():
    jid = os.environ.get("SLURM_JOB_ID")
    if not jid:
        return None
    try:
        t = subprocess.check_output(["squeue", "-h", "-j", jid, "-o", "%L"], text=True, timeout=30).strip()
        days = 0
        if "-" in t:
            d, t = t.split("-"); days = int(d)
        p = [int(x) for x in t.split(":")]
        while len(p) < 3:
            p.insert(0, 0)
        return days * 1440 + p[0] * 60 + p[1] + p[2] / 60.0
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", action="store_true", help="GPU worker (takes gpus>0 / render units)")
    ap.add_argument("--gpus", type=int, default=None)
    ap.add_argument("--cpus", type=int, default=None)
    ap.add_argument("--mem-gb", type=float, default=None)
    ap.add_argument("--walltime-min", type=float, default=None, help="override remaining walltime")
    a = ap.parse_args()

    data = M.data_dir()
    repo = os.environ.get("L3D_REPO") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    cvd = [x for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x != ""]
    ngpu = a.gpus if a.gpus is not None else (len(cvd) if a.gpu else 0)
    gpu_ids = cvd[:ngpu] if len(cvd) >= ngpu and cvd else [str(i) for i in range(ngpu)]
    cpus = a.cpus or int(os.environ.get("SLURM_CPUS_ON_NODE") or os.cpu_count() or 1)
    mem = a.mem_gb or (float(os.environ.get("SLURM_MEM_PER_NODE", 0)) / 1024 or 16.0)
    t_end = None
    left0 = a.walltime_min if a.walltime_min is not None else slurm_left_min()
    if left0 is not None:
        t_end = time.time() + left0 * 60
    owner = "%s:%s:%d" % (os.environ.get("SLURM_JOB_ID", "local"), socket.gethostname(), os.getpid())
    print("[worker %s] gpu=%s gpus=%s cpus=%d mem=%.0fGB left=%s min manifest=%s" %
          (owner, a.gpu, gpu_ids, cpus, mem, left0, M.manifest_path()), flush=True)

    running = {}  # id -> dict(proc, res, gpus, logf)
    free_gpu = list(gpu_ids)
    # shared-GPU units (res.gpus == 0 and res.render): several per GPU, placed on the least-loaded GPU; CPU and memory
    # limit how many run. Sim units are mostly CPU (added 2026-11-25 to get 2-3x more label episodes per allocation).
    shared_load = {g: 0 for g in gpu_ids}
    used = {"cpus": 0, "mem": 0.0}
    stop = {"flag": False}

    def on_term(*_):
        stop["flag"] = True
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)

    last_hb = time.time()
    while True:
        if stop["flag"]:
            break
        # reap
        for uid in list(running):
            r = running[uid]
            rc = r["proc"].poll()
            if rc is None:
                continue
            r["logf"].close()
            if rc == 0:
                mk = os.path.join(data, "markers", uid + ".done")
                os.makedirs(os.path.dirname(mk), exist_ok=True)
                open(mk, "w").write("%s %f\n" % (owner, time.time()))
            M.finish(uid, owner, rc)
            print("[worker] %s rc=%d" % (uid, rc), flush=True)
            free_gpu.extend(r["gpus"]); used["cpus"] -= r["res"]["cpus"]; used["mem"] -= r["res"]["mem_gb"]
            if r.get("shared") is not None:
                shared_load[r["shared"]] -= 1
            del running[uid]
        # heartbeat
        if running and time.time() - last_hb >= HB_SEC:
            M.heartbeat(set(running), owner); last_hb = time.time()
        # claim
        left_min = 1e9 if t_end is None else (t_end - time.time()) / 60.0
        free = {"gpus": len(free_gpu), "cpus": cpus - used["cpus"], "mem_gb": mem - used["mem"]}
        got = M.claim(owner, free, left_min, gpu_worker=a.gpu) if free["cpus"] > 0 else []
        for u in got:
            r = u["res"]
            gids = [free_gpu.pop(0) for _ in range(r["gpus"])]
            shared = None
            if r["gpus"] == 0 and r.get("render") and shared_load:
                # only GPUs not held exclusively by a running unit (2026-11-29: sims landed on vLLM's GPUs)
                excl = {g for x in running.values() for g in x["gpus"]} | set(gids)
                cand = [g for g in shared_load if g not in excl] or list(shared_load)
                shared = min(cand, key=lambda g: shared_load[g])
                shared_load[shared] += 1
                gids = [shared]
            env = dict(os.environ, L3D_DATA=data, L3D_REPO=repo, L3D_UNIT_ID=u["id"],
                       CUDA_VISIBLE_DEVICES=",".join(gids))
            lp = os.path.join(data, u["log"])
            os.makedirs(os.path.dirname(lp), exist_ok=True)
            lf = open(lp, "a")
            lf.write("\n=== %s attempt %d on %s at %s gpus=%s ===\n" % (u["id"], u["attempts"] + 1, owner, time.ctime(), gids)); lf.flush()
            p = subprocess.Popen(["bash", "-lc", u["cmd"]], cwd=repo, env=env, stdout=lf, stderr=subprocess.STDOUT,
                                 start_new_session=True)
            running[u["id"]] = {"proc": p, "res": r, "gpus": [] if shared is not None else gids, "logf": lf,
                                "shared": shared}
            used["cpus"] += r["cpus"]; used["mem"] += r["mem_gb"]
            print("[worker] start %s pid=%d gpus=%s" % (u["id"], p.pid, gids), flush=True)
        if not running and not got:
            print("[worker] nothing ready and nothing running; exiting", flush=True)
            return 0
        time.sleep(TICK if running else 0.5)

    # SIGTERM path: kill children, hand units back as pending (no attempt counted)
    print("[worker] SIGTERM: releasing %s" % sorted(running), flush=True)
    for r in running.values():
        try:
            os.killpg(r["proc"].pid, signal.SIGTERM)
        except OSError:
            pass
    time.sleep(2)
    for r in running.values():
        try:
            os.killpg(r["proc"].pid, signal.SIGKILL)
        except OSError:
            pass
    M.release(set(running), owner)
    return 143


if __name__ == "__main__":
    sys.exit(main())
