"""Shared work manifest (contracts/manifest_format.md v1). Stdlib only, Python 3.9.

All mutation happens inside `transact`, which holds an exclusive lock, loads the
whole file, applies a function and rewrites it atomically (tmp + os.replace).

Lock mechanism: fcntl.flock on <manifest dir>/units.lock (/work is Lustre mounted
with the `flock` option = cluster-coherent). Set L3D_LOCK=excl to use an O_EXCL
lock file (units.lock.x) with stale detection (holder removed after 120 s) instead,
for filesystems where flock is node-local.
"""
import argparse, contextlib, fcntl, json, os, platform, socket, sys, tempfile, time

STALE_SEC = 600
DEFAULT_DATA = "/work/hdd/bjmd/sbhattacharya5/l3d"


def data_dir():
    return os.environ.get("L3D_DATA", DEFAULT_DATA)


def manifest_path():
    return os.environ.get("L3D_MANIFEST") or os.path.join(data_dir(), "manifest", "units.jsonl")


def lock_path(path):
    return os.path.join(os.path.dirname(os.path.abspath(path)), "units.lock")


@contextlib.contextmanager
def locked(path=None, timeout=300):
    path = path or manifest_path()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    lp = lock_path(path)
    if os.environ.get("L3D_LOCK", "flock") == "excl":
        xp = lp + ".x"
        t0 = time.time()
        while True:
            try:
                fd = os.open(xp, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, ("%s %d %f" % (socket.gethostname(), os.getpid(), time.time())).encode())
                os.close(fd)
                break
            except FileExistsError:
                try:
                    if time.time() - os.path.getmtime(xp) > 120:  # stale holder
                        os.unlink(xp)
                        continue
                except OSError:
                    pass
                if time.time() - t0 > timeout:
                    raise TimeoutError("manifest lock timeout")
                time.sleep(0.05)
        try:
            yield
        finally:
            try:
                os.unlink(xp)
            except OSError:
                pass
    else:
        with open(lp, "a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)


def load(path=None):
    path = path or manifest_path()
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def save(units, path=None):
    path = path or manifest_path()
    d = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".units.", suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        for u in units:
            f.write(json.dumps(u) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def transact(fn, path=None):
    """Lock, load, call fn(units) -> result (may mutate units in place), save if changed, return result."""
    path = path or manifest_path()
    with locked(path):
        units = load(path)
        before = json.dumps(units)
        r = fn(units)
        if json.dumps(units) != before:
            save(units, path)
        return r


def new_unit(d):
    res = {"gpus": 0, "cpus": 1, "mem_gb": 4, "est_min": 10, "render": False}
    res.update(d.get("res") or {})
    return {"id": d["id"], "kind": d.get("kind", "smoke"), "cmd": d["cmd"], "deps": list(d.get("deps", [])),
            "state": "pending", "res": res, "max_attempts": d.get("max_attempts", 2), "attempts": 0,
            "claimed_by": None, "heartbeat": None, "started": None, "finished": None,
            "log": d.get("log") or "logs/units/%s.log" % d["id"]}


def add_units(new, path=None):
    """Add units whose id is not present. Returns (added, skipped)."""
    def f(units):
        have = {u["id"] for u in units}
        a = s = 0
        for d in new:
            if d["id"] in have:
                s += 1
                continue
            units.append(new_unit(d)); have.add(d["id"]); a += 1
        return a, s
    return transact(f, path)


def _recover_stale(units, now, stale=STALE_SEC):
    n = 0
    for u in units:
        if u["state"] == "running" and (u["heartbeat"] or u["started"] or 0) < now - stale:
            u.update(state="pending", claimed_by=None, heartbeat=None); n += 1
    return n


def is_ready(u, by_id):
    return (u["state"] == "pending" and u["attempts"] < u["max_attempts"]
            and all(by_id.get(d, {}).get("state") == "done" for d in u["deps"]))


def arch_ok(u, machine=None):
    """res.arch: "x86_64" (default: Delta, where the simulator lives), "aarch64" (DeltaAI) or "any".
    Added 2026-11-24 (orchestrator) when DeltaAI joined; units without the key stay on x86_64."""
    want = u["res"].get("arch", "x86_64")
    return want == "any" or want == (machine or platform.machine())


def wants_gpu(u):
    return u["res"].get("gpus", 0) > 0 or bool(u["res"].get("render"))


def claim(owner, free, walltime_left_min=1e9, gpu_worker=False, now=None, path=None, max_units=100, stale=STALE_SEC):
    """Claim ready units fitting free={gpus,cpus,mem_gb}. GPU workers take only gpu/render units,
    CPU workers only the rest. Recovers stale units first. Returns the claimed unit dicts."""
    now = now or time.time()

    def f(units):
        _recover_stale(units, now, stale)
        by_id = {u["id"]: u for u in units}
        g, c, m = free["gpus"], free["cpus"], free["mem_gb"]
        out = []
        for u in units:
            if len(out) >= max_units:
                break
            if not is_ready(u, by_id) or wants_gpu(u) != bool(gpu_worker):
                continue
            if not arch_ok(u):
                continue
            r = u["res"]
            if r["gpus"] > g or r["cpus"] > c or r["mem_gb"] > m or r["est_min"] + 5 > walltime_left_min:
                continue
            g -= r["gpus"]; c -= r["cpus"]; m -= r["mem_gb"]
            u.update(state="running", claimed_by=owner, heartbeat=now, started=now, finished=None)
            out.append(json.loads(json.dumps(u)))
        return out
    return transact(f, path)


def heartbeat(ids, owner, path=None, now=None):
    now = now or time.time()

    def f(units):
        for u in units:
            if u["id"] in ids and u["state"] == "running" and u["claimed_by"] == owner:
                u["heartbeat"] = now
    transact(f, path)


def finish(uid, owner, rc, path=None, now=None):
    """rc==0 -> done; else attempts+1, then pending (retry) or failed. No-op if owner lost the unit."""
    now = now or time.time()

    def f(units):
        for u in units:
            if u["id"] == uid and u["state"] == "running" and u["claimed_by"] == owner:
                if rc == 0:
                    u["state"] = "done"
                else:
                    u["attempts"] += 1
                    u["state"] = "failed" if u["attempts"] >= u["max_attempts"] else "pending"
                u.update(claimed_by=None, heartbeat=None, finished=now)
                return True
        return False
    return transact(f, path)


def release(ids, owner, path=None):
    """Return running units to pending without counting an attempt (SIGTERM / walltime)."""
    def f(units):
        for u in units:
            if u["id"] in ids and u["state"] == "running" and u["claimed_by"] == owner:
                u.update(state="pending", claimed_by=None, heartbeat=None)
    transact(f, path)


def reset(uid, path=None):
    def f(units):
        for u in units:
            if u["id"] == uid:
                u.update(state="pending", attempts=0, claimed_by=None, heartbeat=None, started=None, finished=None)
                return True
        return False
    return transact(f, path)


def retry_failed(path=None):
    def f(units):
        n = 0
        for u in units:
            if u["state"] == "failed":
                u.update(state="pending", attempts=0, claimed_by=None, heartbeat=None); n += 1
        return n
    return transact(f, path)


def summary(path=None, now=None):
    """Counts by state plus ready/soon/blocked, split gpu vs cpu demand. Read-only (file is replaced atomically)."""
    now = now or time.time()
    units = load(path)
    by_id = {u["id"]: u for u in units}
    s = {"total": len(units), "pending": 0, "running": 0, "done": 0, "failed": 0, "stale": 0,
         "ready": 0, "soon": 0, "blocked": 0, "ready_gpu": 0, "ready_cpu": 0, "soon_gpu": 0, "soon_cpu": 0}
    for u in units:
        s[u["state"]] += 1
        if u["state"] == "running" and (u["heartbeat"] or u["started"] or 0) < now - STALE_SEC:
            s["stale"] += 1
        if u["state"] != "pending":
            continue
        k = "gpu" if wants_gpu(u) else "cpu"
        if is_ready(u, by_id):
            s["ready"] += 1; s["ready_" + k] += 1
        elif u["attempts"] >= u["max_attempts"] or any(d not in by_id or by_id[d]["state"] == "failed" for d in u["deps"]):
            s["blocked"] += 1
        else:
            s["soon"] += 1; s["soon_" + k] += 1
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python3 -m l3d.manifest")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("status"); p.add_argument("--json", action="store_true"); p.add_argument("--list", action="store_true")
    p = sub.add_parser("add"); p.add_argument("file")
    p = sub.add_parser("reset"); p.add_argument("id")
    sub.add_parser("retry-failed")
    sub.add_parser("ready-count")
    a = ap.parse_args(argv)
    if a.cmd == "status":
        s = summary()
        if a.json:
            print(json.dumps(s))
        else:
            print(manifest_path()); print("  ".join("%s=%s" % kv for kv in s.items()))
            if a.list:
                for u in load():
                    print("%-8s %d/%d %s %s" % (u["state"], u["attempts"], u["max_attempts"], u["id"], u["claimed_by"] or ""))
    elif a.cmd == "add":
        with open(a.file) as f:
            new = [json.loads(l) for l in f if l.strip() and not l.lstrip().startswith("#")]
        print("added %d, skipped %d (already present)" % add_units(new))
    elif a.cmd == "reset":
        ok = reset(a.id); print("reset" if ok else "no such unit"); return 0 if ok else 1
    elif a.cmd == "retry-failed":
        print("reset %d failed units" % retry_failed())
    elif a.cmd == "ready-count":
        print(summary()["ready"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
