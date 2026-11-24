#!/usr/bin/env bash
# One GPU allocation for the first sim checks (orchestrator, 2026-11-24). Fixed commands; exits when done.
#  1) Track A: sim frame tests, label smoke + label check on place_empty_cup and click_bell, debug renders.
#  2) Track C: expert E vs planner P, L0, 5 seeds per task, per-episode timeout; aggregate.
# Each step logs to $L3D_DATA/logs/{trackA,trackC}; a failure in one step does not skip the next.
#   sbatch -A bjmd-delta-gpu -p gpuA40x4-preempt --gpus=1 -c 8 --mem=48g -t 01:00:00 -J l3d_gpu_test_AC \
#     --chdir=<worktree> -o $L3D_DATA/logs/gpu_test_AC_%j.out scripts/gpu_test_AC.sh
echo "git rev: $(git rev-parse HEAD 2>/dev/null)  host: $(hostname)  start: $(date)"
T0=$(date +%s)
bash scripts/trackA_gpu_test.sh
echo "== trackA took $(( $(date +%s) - T0 )) s"
T1=$(date +%s)
SEEDS=${SEEDS:-0:5} LIM=${LIM:-180} bash scripts/trackC_gpu_test.sh
echo "== trackC took $(( $(date +%s) - T1 )) s"
echo "GPU_TEST_AC_DONE $(date)"
