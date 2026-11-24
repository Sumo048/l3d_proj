# STATE — l3d (contact-event skills as tools for a VLM)

Last updated: 2026-11-24 (orchestrator). Keep this current; newest notes at top of each section.

## Decisions from the user (2026-11-24)
- Grant: **100 GPU-SU** on `bjmd-delta-gpu`, **2000 CPU-h** on `bjmd-delta-cpu`. Ask before exceeding. (A40 ≈ 0.5 SU/GPU-h [inferred from shared CLAUDE.md], so 100 SU ≈ 200 A40 GPU-h; brief target remains <150 GPU-h.)
- Large files: `L3D_DATA=/work/hdd/bjmd/sbhattacharya5/l3d` (assets, data, weights, ckpt, envs, cache, logs, manifest).
- Deadline: "as soon as possible".
- Allowed without asking: git init + local commits (no push); sbatch/scancel of own `l3d_*` jobs only; preempt and interactive partitions; downloads from HF/GitHub/pypi.
- Not allowed / not asked: paid APIs (E4 teacher swap uses open models only unless the user says otherwise).

## Cluster facts (detected)
- NCSA Delta, Slurm. Login node `dt-login04`. Partitions: `gpuA40x4` (A40 48 GB, 4/node, 2 d max), `gpuA100x4` (A100 40 GB), `gpuA100x8`, `gpuH200x8`, `*-preempt`, `*-interactive` (1 h max, 2x cost), `cpu` (128 cores/node), `cpu-interactive`.
- **No A6000s**: A40 (same GA102 silicon, 48 GB) substitutes everywhere the brief says A6000.
- The same GPU account has ~86 queued jobs from the user's other project (xsD1_*, xsE_*): fairshare contention; batch waits are days per shared notes. Never touch those jobs.
- System python 3.9; tools: `uv`, module `miniforge3-python`, `pytorch-conda/2.8`, `hf` CLI. Login + compute nodes reach GitHub/PyPI/HF. No HF token present.
- Shared notes say: login nodes cap CPU/mem (heavy builds in a short job); avoid `/work/nvme`; `quota` once hung (it worked for us today).
- Rendering risk: SAPIEN/RoboTwin needs Vulkan; CPU nodes have no GPU, and A100 Vulkan support is uncertain. Assume rollouts and data generation need A40 nodes until track A proves otherwise.

## Assumptions (orchestrator)
- A1. Contract v1 frozen: `contracts/event_schema.json`, `l3d/events.py`, `contracts/manifest_format.md`.
- A2. Manifest lives at `$L3D_DATA/manifest/units.jsonl` (not in git) so worktrees and jobs share it.
- A3. Code executed by jobs comes from the worktree `~/repos/l3d/.claude/worktrees/main-dev` (branch `worktree-main-dev`) unless changed here.
- A4. Python env for everything: `$L3D_DATA/envs/robotwin` (built by track A); separate `$L3D_DATA/envs/vlm` for vLLM (track D) to avoid torch/CUDA conflicts.

## Tracks
| Track | Status | Notes |
|---|---|---|
| A env+labels | launched | |
| B policy | launched | |
| C eval | launched | |
| D VLM | launched | |
| E manifest/report | launched | |

## Gates
- G1: not reached. G2: not reached.

## Spend log
| date | job | partition | SU / CPU-h | purpose |
|---|---|---|---|---|

## Deviations from the brief
- A6000 → A40 (none on Delta).
- Manifest path moved out of repo (A2).
