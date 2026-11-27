# l3d — 3D tools for VLM robot control

**Bet.** A vision-language model (VLM) controls a robot better when it works through 3D tools — a pointer, a
depth-based 2D→3D lift, a motion planner, and small learned *contact skills* that see only a 3D contact event
(where to touch, from which direction, where the object goes), the robot's joint state and a wrist point cloud —
than through standard approaches: a VLM writing 3D coordinates itself, a VLM giving 2D points with a flat-world
assumption, or end-to-end visuomotor policies (DP, ACT, DP3, Pi0) that map pixels to actions.

Simulator: [RoboTwin 2.0](https://github.com/robotwin-Platform/RoboTwin) (commit `ea8b211`), aloha-agilex dual-arm
robot, 10 training tasks + 4 held-out tasks (`configs/tasks.yaml`, `docs/task_split.md`).

The shared experiment board (claims, status, results) is a Claude artifact; its link is in the project's message to
you. Results are written there, code changes go to this repo on a branch per experiment chunk.

## Layout

| Path | What |
|---|---|
| `l3d/events.py`, `contracts/event_schema.json` | the contact-event contract (robot base frame, metres) |
| `l3d/frames.py` | every coordinate transform (tested against the simulator) |
| `l3d/labels/` | Route-A labels: instrumented RoboTwin expert → events + proprio + wrist depth |
| `l3d/data/`, `l3d/policy/`, `l3d/train.py` | dataset conversion, L-blind / L-geom diffusion policies, training |
| `l3d/eval/` | executors (P planner, L learned, H hybrid, E expert), rollouts, perturbation, paired bootstrap |
| `l3d/vlm/` | reasoner (Qwen3.6-27B-FP8) + pointer (Embodied-R1.5) planning, lifting, arms `full` / `nolift` / `2d`, metrics |
| `l3d/agent/` | reactive tool-calling controller (VLM sees the current frame at every decision) |
| `l3d/manifest.py`, `scripts/worker.py` | file-locked work queue + Slurm workers (optional) |
| `docs/STATE.md` | running log of decisions, findings and deviations — read it first |
| `docs/robotwin_eval_protocol.md` | RoboTwin's own evaluation protocol (for the published-baseline table) |
| `results/baselines/robotwin_published.csv` | published DP/ACT/DP3/Pi0/RDT numbers (120 rows still need a PDF re-check) |

## Setup (from scratch, Linux x86_64 + NVIDIA GPU with Vulkan)

The simulator needs an x86_64 GPU node with Vulkan (A40, A100, L40, RTX all work; tested on A40 and A100).
Large data lives under `$L3D_DATA` (not in git); set it once:

```bash
export L3D_DATA=/path/with/~80GB/free          # everything large goes here
git clone <this repo> l3d && cd l3d
mkdir -p $L3D_DATA/third_party && git clone https://github.com/robotwin-Platform/RoboTwin $L3D_DATA/third_party/RoboTwin
git -C $L3D_DATA/third_party/RoboTwin checkout ea8b211 && git -C $L3D_DATA/third_party/RoboTwin submodule update --init --depth 1 XPolicyLab
bash scripts/setup_env.sh                      # python 3.10 env at $L3D_DATA/envs/robotwin, RoboTwin assets (~30 GB), cuRobo build
```

`scripts/setup_env.sh` was written on NCSA Delta: it expects `uv` at `~/.local/bin/uv` and a CUDA 12.x toolkit for
the cuRobo build; adapt those two lines to your machine. VLM serving needs a second env with vLLM (see
`env/requirements-vlm-deltaai.txt` for versions that worked) and the weights
`Qwen/Qwen3.6-27B-FP8` (29 GB) and `IffYuan/Embodied-R1.5` (17 GB) under `$L3D_DATA/weights/`.

Check the install (CPU):

```bash
$L3D_DATA/envs/robotwin/bin/python -m pytest -q tests/test_frames.py tests/test_eval.py tests/test_arms.py tests/test_agent.py
```

and on a GPU node: `bash scripts/trackA_gpu_test.sh` (simulator frame tests + label smoke on 2 tasks).

## Data artifacts

Training labels (≈580 MB), the converted training cache (≈100 MB) and checkpoints (≈370 MB each) are not in git.
Either regenerate them (labels: `python -m l3d.labels.generate --task T --episodes 20 --shard k/3 --level L0`, then
`python -m l3d.data.convert`, then `python -m l3d.train --cfg configs/lgeom.yaml --device cuda --batch-size 256`), or
use the download link posted on the experiment board (“Data artifacts”).

## Running an experiment

Every rollout goes through one CLI; results append one JSON line per episode (resumable):

```bash
PY=$L3D_DATA/envs/robotwin/bin/python
# oracle contact events, our executors
$PY -m l3d.eval.rollout --executor H --task place_empty_cup --level L0 --seeds 0:20 --plan_source oracle \
    --ckpt $L3D_DATA/ckpt/lgeom_s0/best.pt --out $L3D_DATA/results/eval/<run>.jsonl
# VLM plans (precomputed by l3d.vlm.plan; arms: full | nolift | 2d)
$PY -m l3d.eval.rollout --executor P --task ... --plan_source vlm --vlm_arm nolift --out ...
# RoboTwin's own protocol (100 valid episodes, their seeds), for the published-baseline table
$PY -m l3d.eval.rollout --protocol robotwin --setting easy --executor H ...
# aggregate with paired bootstrap CIs
$PY -m l3d.eval.aggregate $L3D_DATA/results/eval/<run>.jsonl --per_task --out_prefix $L3D_DATA/results/eval/<run>
```

Rules that keep numbers valid (details in `docs/STATE.md`):
- cameras stay **on** for every executor (cameras-off silently broke `place_empty_cup`);
- evaluation seeds (≥100000) never enter training (`l3d/data/format.py` enforces it);
- plans are passed through `l3d.events.strip_meta`; VLM arms never read oracle files (tests enforce it);
- every transform goes through `l3d/frames.py`.
