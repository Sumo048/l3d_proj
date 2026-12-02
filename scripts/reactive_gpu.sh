#!/bin/bash
#SBATCH -A bjmd-delta-gpu
#SBATCH -p gpuA100x4-interactive
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=160g
#SBATCH --time=01:00:00
#SBATCH -J l3d_reactive
#SBATCH -o /work/hdd/bjmd/sbhattacharya5/l3d/logs/trackD/reactive_%j.out
# Reactive VLM controller, ONE 4-GPU Delta job (A100 40 GB or A40 48 GB), fixed command sequence, exits when done:
#   GPU0 reasoner (Qwen3.6-27B-FP8)   GPU1 pointer (Embodied-R1.5)   GPU2, GPU3 simulator + learned skill (one task each)
#   sbatch scripts/reactive_gpu.sh                              # A100x4 interactive, 1 h
#   sbatch -p gpuA40x4-interactive scripts/reactive_gpu.sh      # A40x4
# Env overrides: RUN (run id), TASKS (space separated), SEEDS, LEVEL, EXECUTOR, CKPT, MAX_TURNS.
# Outputs: results/eval/reactive_<RUN>_<task>.jsonl (+ _traces/), results/gifs/reactive/<RUN>/*.gif, logs/trackD/reactive_<RUN>_*.log
set -uo pipefail
export L3D_DATA=${L3D_DATA:-/work/hdd/bjmd/sbhattacharya5/l3d}
export L3D_REPO=${L3D_REPO:-$HOME/repos/l3d/.claude/worktrees/main-dev}
cd "$L3D_REPO" || exit 1
export PYTHONPATH=$PWD:${PYTHONPATH:-} PYTHONPYCACHEPREFIX=$HOME/.pycache HF_HUB_OFFLINE=1
export L3D_VLM_ENV=$L3D_DATA/envs/vlm
VPY=$L3D_VLM_ENV/bin/python                  # vLLM (x86) env: servers only
SPY=$L3D_DATA/envs/robotwin/bin/python       # simulator + controller env
export VLLM_CACHE_ROOT=$L3D_DATA/cache/delta/vllm FLASHINFER_WORKSPACE_BASE=$L3D_DATA/cache/delta/flashinfer HF_HOME=$L3D_DATA/cache/delta/hf
# FlashInfer's top-k/top-p sampler JIT-compiles with ninja (died on A40, 2026-11-29); greedy decoding does not need it
export VLLM_USE_FLASHINFER_SAMPLER=0 PATH=$L3D_VLM_ENV/bin:$PATH
RUN=${RUN:-${SLURM_JOB_ID:-manual}}
TASKS=${TASKS:-"click_bell press_stapler place_object_stand"}
SEEDS=${SEEDS:-0:5}; LEVEL=${LEVEL:-L0}; EXECUTOR=${EXECUTOR:-P}; MAX_TURNS=${MAX_TURNS:-10}; MAX_WALL=${MAX_WALL:-420}

# ---- one allocation only: several copies are queued on different partitions; the first to start takes the lock and
#      cancels its still-pending siblings (same job name); a later starter finds the lock and exits at once ----
mkdir -p $L3D_DATA/locks
exec 9>$L3D_DATA/locks/reactive_${RUN}.lock
flock -n 9 || { echo "another copy of run $RUN holds the lock; exiting"; exit 0; }
[ -n "${SLURM_JOB_NAME:-}" ] && scancel -u $USER --name="$SLURM_JOB_NAME" --state=PENDING 2>/dev/null || true
CKPT=${CKPT:-$L3D_DATA/ckpt/lgeom_s0/best.pt}
[ -f "$CKPT" ] || CKPT=$L3D_DATA/ckpt/lgeom_preview4/best.pt
LOG=$L3D_DATA/logs/trackD; EVAL=$L3D_DATA/results/eval; GIFS=$L3D_DATA/results/gifs/reactive/$RUN
mkdir -p $LOG $EVAL $GIFS $VLLM_CACHE_ROOT $FLASHINFER_WORKSPACE_BASE $HF_HOME
RURL=http://127.0.0.1:8100/v1; PURL=http://127.0.0.1:8101/v1
SRV_R=""; SRV_P=""; SIMS=""
cleanup() {  # own process groups (setsid): the kill reaches vLLM's EngineCore children too
  for p in $SIMS; do kill -KILL -- -$p 2>/dev/null || true; done
  for p in $SRV_R $SRV_P; do [ -n "$p" ] && { kill -TERM -- -$p 2>/dev/null || true; }; done
  sleep 5
  for p in $SRV_R $SRV_P; do [ -n "$p" ] && { kill -KILL -- -$p 2>/dev/null || true; }; done
}
trap cleanup EXIT
echo "git rev: $(git rev-parse --short HEAD 2>/dev/null) host: $(hostname) start: $(date) run: $RUN ckpt: $CKPT"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
[ "$EXECUTOR" = P ] || [ -f "$CKPT" ] || { echo "no checkpoint (lgeom_s0 or lgeom_preview4)"; exit 1; }
[ "$(nvidia-smi -L | wc -l)" -ge 4 ] || { echo "need 4 GPUs"; exit 1; }

# ---- preflight: can the vLLM env use this node's driver? (torch 2.13+cu130 needs a CUDA-13 capable driver) ----
$VPY -c "import vllm,torch,transformers;print('vllm',vllm.__version__,'torch',torch.__version__,'cuda',torch.version.cuda,'transformers',transformers.__version__)" || exit 1
CUDA_VISIBLE_DEVICES=0 $VPY -c "import torch;assert torch.cuda.is_available(),'torch.cuda unavailable';x=torch.ones(8,device='cuda');print('torch cuda ok',torch.cuda.get_device_name(0),float(x.sum()))" || {
  echo "PREFLIGHT FAILED: the x86 vLLM env is torch+cu130 and this node's driver is too old for CUDA 13."
  echo "FIX (outside this job, login node): uv venv + 'uv pip install vllm --torch-backend=cu129' into \$L3D_DATA/envs/vlm_cu129, then rerun with L3D_VLM_ENV=\$L3D_DATA/envs/vlm_cu129 (see report)."
  exit 3; }

# start_srv <var> <gpu> <model> <port>: own process group, pinned to one GPU
start_srv() {
  CUDA_VISIBLE_DEVICES=$2 setsid $VPY -m l3d.vlm.serve --model $3 --port $4 > $LOG/reactive_${RUN}_srv_$3.log 2>&1 &
  printf -v "$1" "%s" "$!"
}
ready() {  # ready <pid> <port> <name>: fail if the server dies or takes > 20 min
  for i in $(seq 1 240); do
    kill -0 $1 2>/dev/null || { echo "server $3 died"; tail -30 $LOG/reactive_${RUN}_srv_$3.log; return 1; }
    env -u LD_LIBRARY_PATH curl -sf localhost:$2/v1/models >/dev/null && return 0
    sleep 5
  done
  echo "server $3 timeout"; return 1
}
T0=$(date +%s)
start_srv SRV_R 0 reasoner 8100
start_srv SRV_P 1 pointer 8101
# E1 smoke while the models load: scripted reasoner/pointer, real simulator, 1 task x 1 seed (wiring check)
FIRST=${TASKS%% *}
CUDA_VISIBLE_DEVICES=2 $SPY -m l3d.agent.rollout_reactive --mock --smoke --task $FIRST --level $LEVEL --seeds 0:1 \
    --executor $EXECUTOR --ckpt $CKPT --out $EVAL/reactive_${RUN}_mock.jsonl > $LOG/reactive_${RUN}_mock.log 2>&1 \
  && echo "MOCK SMOKE OK $(tail -1 $EVAL/reactive_${RUN}_mock.jsonl.smoke 2>/dev/null | cut -c1-200)" \
  || { echo "MOCK SMOKE FAILED"; tail -20 $LOG/reactive_${RUN}_mock.log; }
ready $SRV_R 8100 reasoner || exit 1; echo "reasoner ready after $(( $(date +%s)-T0 )) s"
ready $SRV_P 8101 pointer || exit 1;  echo "pointer ready after $(( $(date +%s)-T0 )) s"
nvidia-smi --query-gpu=index,memory.used --format=csv

# ---- rollouts: one task per sim GPU (2, 3); all rows/traces/GIFs on /work ----
G=2; RC=0; PIDS=""
for t in $TASKS; do
  CUDA_VISIBLE_DEVICES=$G setsid $SPY -m l3d.agent.rollout_reactive --task $t --level $LEVEL --seeds $SEEDS \
      --executor $EXECUTOR --ckpt $CKPT --max-turns $MAX_TURNS --max-wall-s $MAX_WALL --out $EVAL/reactive_${RUN}_$t.jsonl \
      --reasoner-url $RURL --pointer-url $PURL --gif-dir $GIFS > $LOG/reactive_${RUN}_sim_$t.log 2>&1 &
  SIMS="$SIMS $!"; PIDS="$PIDS $!:$t"; G=$(( G == 2 ? 3 : 2 ))  # sim GPUs 2 and 3, shared round-robin
done
for pt in $PIDS; do
  wait ${pt%%:*} || { echo "rollout ${pt##*:} exited non-zero"; RC=1; }
  grep -v -i warn $LOG/reactive_${RUN}_sim_${pt##*:}.log | tail -8
done
SIMS=""

# ---- stop servers and wait until GPU memory is really free ----
cleanup; SRV_R=""; SRV_P=""
for i in $(seq 1 24); do
  [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0,1 | sort -n | tail -1)" -lt 2000 ] && break; sleep 5
done
ls -la $EVAL/reactive_${RUN}_* $GIFS 2>&1 | head -20
echo "REACTIVE DONE rc=$RC $(date)"
exit $RC
