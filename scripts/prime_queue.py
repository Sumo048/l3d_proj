#!/usr/bin/env python3
"""Keep N l3d_worker_* jobs queued per partition while READY units exist (never for soon-ready); cancel queued
l3d_ workers when nothing is pending/running. Only ever touches jobs whose name starts with l3d_.
Stdlib only. Usage: python3 scripts/prime_queue.py [--dry-run] [--loop SEC] [--gpu-partition P ...]"""
import argparse, getpass, os, subprocess, sys, time

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, REPO)
from l3d import manifest as M  # noqa: E402


def my_l3d_jobs():
    out = subprocess.check_output(["squeue", "-h", "-u", getpass.getuser(), "-o", "%i|%j|%T|%P"], text=True)
    jobs = []
    for l in out.splitlines():
        jid, name, st, part = l.strip().split("|")
        if name.startswith("l3d_"):
            jobs.append({"id": jid, "name": name, "state": st, "part": part})
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-partition", action="append", default=None, help="repeatable; default gpuA40x4")
    ap.add_argument("--cpu-partition", action="append", default=None, help="repeatable; default cpu")
    ap.add_argument("--n-gpu", type=int, default=2, help="queued (PENDING) GPU workers per partition")
    ap.add_argument("--n-cpu", type=int, default=1, help="queued (PENDING) CPU workers per partition")
    ap.add_argument("--gpu-args", default="", help="extra sbatch args for GPU workers (e.g. '--gpus-per-node=1 --time=04:00:00')")
    ap.add_argument("--cpu-args", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--loop", type=int, default=0, help="repeat every SEC seconds (0 = once)")
    a = ap.parse_args()
    gparts = a.gpu_partition or ["gpuA40x4"]
    cparts = a.cpu_partition or ["cpu"]

    def sh(cmd):
        print(("DRY: " if a.dry_run else "RUN: ") + cmd, flush=True)
        if not a.dry_run:
            print(subprocess.check_output(cmd, shell=True, text=True).strip(), flush=True)

    while True:
        s = M.summary()
        active = s["pending"] + s["running"] - s["blocked"]
        jobs = my_l3d_jobs()
        print("manifest: %s" % {k: v for k, v in s.items() if v}, "| l3d jobs: %d" % len(jobs), flush=True)
        if active <= 0:
            for j in jobs:
                if j["state"] == "PENDING" and j["name"].startswith("l3d_worker"):
                    sh("scancel %s" % j["id"])
        else:
            for kind, parts, n, extra, need, sb in (
                    ("gpu", gparts, a.n_gpu, a.gpu_args, s["ready_gpu"], "slurm/worker_gpu.sbatch"),
                    ("cpu", cparts, a.n_cpu, a.cpu_args, s["ready_cpu"], "slurm/worker_cpu.sbatch")):
                if need <= 0:
                    continue
                for p in parts:
                    queued = sum(1 for j in jobs if j["name"] == "l3d_worker_" + kind and j["state"] == "PENDING" and j["part"] == p)
                    for _ in range(min(n, need) - queued):
                        sh("sbatch --partition=%s %s %s" % (p, extra, os.path.join(REPO, sb)))
        if not a.loop:
            return 0
        time.sleep(a.loop)


if __name__ == "__main__":
    sys.exit(main())
