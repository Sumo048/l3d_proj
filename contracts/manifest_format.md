# Manifest format (FROZEN v1, 2026-11-24)

File: `$L3D_DATA/manifest/units.jsonl` (L3D_DATA=/work/hdd/bjmd/sbhattacharya5/l3d; overridable by `L3D_MANIFEST`). Outside git so all worktrees and jobs share one copy.
One JSON object per line. All mutation goes through `l3d/manifest.py` holding an
exclusive `fcntl.flock` on `$L3D_DATA/manifest/units.lock`; writers rewrite the whole file
atomically (write tmp, `os.replace`).

```json
{
  "id": "train/lblind/s0",            // unique, path-like
  "kind": "train|eval|vlm|label|smoke|sleep",
  "cmd": "python -m l3d.train --cfg configs/lblind.yaml --seed 0",  // run from repo root, bash -lc
  "deps": ["label/all"],              // ids that must be state=done
  "state": "pending|running|done|failed",
  "res": {"gpus": 1, "cpus": 8, "mem_gb": 32, "est_min": 120, "render": false},
  "max_attempts": 2, "attempts": 0,
  "claimed_by": null,                 // "<slurm_jobid>:<host>:<pid>"
  "heartbeat": null,                  // unix time, refreshed every 60 s by the worker
  "started": null, "finished": null,
  "log": "logs/units/<id>.log"        // relative to L3D_DATA
}
```

Rules
- A unit is *ready* when state=pending, all deps done, attempts < max_attempts.
- A running unit whose heartbeat is older than 10 min is stale and returns to pending (attempts unchanged if it was killed by walltime; a nonzero exit increments attempts and sets failed when attempts reach max).
- Units are idempotent: the command itself must skip work already done (done-marker `$L3D_DATA/markers/<id>.done`, per-episode append logs, checkpoint resume). The worker writes the marker on exit 0.
- `res.render=true` means the unit needs a Vulkan-capable GPU (A40); such units are only claimed on GPU workers.
- Workers pack units by gpus/cpus/mem until the allocation is full, keep claiming until (walltime − est_min − 5 min) < now, and exit immediately if nothing is ready.
- (Added 2026-11-25, additive) **Shared-GPU units:** `res.gpus = 0` with `res.render = true` means "needs a GPU but not exclusively". GPU workers place such a unit on their least-loaded GPU (`CUDA_VISIBLE_DEVICES` = that one id); CPU and memory limits decide how many run at once. Used for simulator units (labels, first frames, rollouts), which are mostly CPU-bound.
- (Added 2026-11-24, additive) `res.arch`: `x86_64` (default) | `aarch64` | `any`; workers claim only matching units.
