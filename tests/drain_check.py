#!/usr/bin/env python3
"""Fake sleep-manifest drain test helper.
  drain_check.py make DIR     -> writes DIR/units.jsonl (+ empty runlog), prints env hints
  drain_check.py check DIR    -> verifies the drain; exit 0 on PASS
Units: 12 total. a0..a5 independent; b0,b1 depend on a0/a1; b2 depends on a2,a3; fail/x always exits 1
(max_attempts 2); after/fail depends on fail/x so stays pending (blocked) forever; c0 depends on b0,b1."""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from l3d import manifest as M

SLEEP = int(os.environ.get("DRAIN_SLEEP", 20))


def make(d):
    os.makedirs(d, exist_ok=True)
    rl = os.path.join(d, "runlog.txt")
    open(rl, "w").close()
    def cmd(extra):
        return 'echo "$L3D_UNIT_ID $(hostname) $(date +%%s)" >> %s; %s' % (rl, extra)
    ok = cmd("sleep %d && echo ok" % SLEEP)
    spec = [("a%d" % i, []) for i in range(6)] + [("b0", ["a0"]), ("b1", ["a1"]), ("b2", ["a2", "a3"]), ("c0", ["b0", "b1"])]
    units = [{"id": "sleep/" + i, "kind": "sleep", "cmd": ok, "deps": ["sleep/" + x for x in dp],
              "res": {"cpus": 1, "mem_gb": 1, "est_min": 1}, "max_attempts": 2} for i, dp in spec]
    units.append({"id": "sleep/failx", "kind": "sleep", "cmd": cmd("sleep 2; exit 1"), "res": {"cpus": 1, "mem_gb": 1, "est_min": 1}, "max_attempts": 2})
    units.append({"id": "sleep/after_fail", "kind": "sleep", "cmd": ok, "deps": ["sleep/failx"], "res": {"cpus": 1, "mem_gb": 1, "est_min": 1}})
    with open(os.path.join(d, "units.in.jsonl"), "w") as f:
        for u in units:
            f.write(json.dumps(u) + "\n")
    print("made %d units in %s" % (len(units), d))


def check(d):
    os.environ["L3D_MANIFEST"] = os.path.join(d, "units.jsonl")
    units = {u["id"]: u for u in M.load()}
    runs = {}
    for l in open(os.path.join(d, "runlog.txt")):
        uid, host, t = l.split()
        runs.setdefault(uid, []).append((host, float(t)))
    errs = []
    for uid, u in units.items():
        n = len(runs.get(uid, []))
        if uid == "sleep/failx":
            if u["state"] != "failed" or u["attempts"] != 2 or n != 2:
                errs.append("failx state=%s attempts=%d runs=%d" % (u["state"], u["attempts"], n))
        elif uid == "sleep/after_fail":
            if u["state"] != "pending" or n != 0:
                errs.append("after_fail should be blocked pending, got %s runs=%d" % (u["state"], n))
        else:
            if u["state"] != "done" or n != 1:
                errs.append("%s state=%s runs=%d" % (uid, u["state"], n))
            for dep in u["deps"]:
                if runs[uid][0][1] < runs[dep][0][1] + SLEEP - 1:
                    errs.append("%s started before dep %s finished" % (uid, dep))
        if u["state"] == "running":
            errs.append("%s left running" % uid)
    hosts = {h for r in runs.values() for h, _ in r}
    s = M.summary()
    print("summary", s, "hosts", sorted(hosts))
    print("PASS" if not errs else "FAIL: " + "; ".join(errs))
    return 1 if errs else 0


if __name__ == "__main__":
    {"make": make, "check": check}[sys.argv[1]](sys.argv[2]) if sys.argv[1] == "make" else sys.exit(check(sys.argv[2]))
