#!/bin/bash
# Delta (x86) copy of slurm/deltaai/vlm_arms.sbatch, run as a work unit on a Delta GPU worker (2026-11-28 hedge while the
# DeltaAI queue is blocked). Same pipeline and safety properties; x86 vLLM env $L3D_DATA/envs/vlm; preflight added.
# Precompute the comparison-arm plans for given first-frame dirs (the full-system plan too, so all three arms share the
# same reasoner skeleton and pointer pixels):
#   full   : reasoner -> pointer -> depth lift                          -> cache/vlm_plans/<name>.jsonl
#   nolift : reasoner writes 3D points directly (no depth/pointer/lift) -> cache/vlm_plans/<name>_nolift.jsonl
#   2d     : same pointer pixels as full, camera ray x table plane      -> cache/vlm_plans/<name>_2d.jsonl
#   sbatch [--export=ALL,FRAME_DIRS="<dir1> <dir2>",PLAN_NAMES="a_L0 b_L0"] slurm/deltaai/vlm_arms.sbatch
#   or     --export=ALL,TASKS="a b",LEVEL=L0   (dirs = $L3D_DATA/cache/first_frames/<task>/<level>, names <task>_<level>)
#   (run scripts/sync_mirror.sh first)
# PLAN_NAMES (same order as FRAME_DIRS) default to <task>_<level> taken from the dir path, which is what
# `l3d.eval.rollout --plan_source vlm --vlm_arm ...` reads. Existing entries are never recomputed.
# Modelled on vlm_plan.sbatch with the same safety properties: fixed pipeline, exits on completion or on any failure
# (incl. a server that dies or never comes up), servers always killed (own process group, EXIT trap) and GPU memory
# checked free between the two models, code from the /work mirror. One reasoner server serves both reasoner prompts.
set -euo pipefail
export L3D_DATA=/work/hdd/bjmd/sbhattacharya5/l3d
M=${L3D_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
cd $M; export PYTHONPATH=$M HF_HUB_OFFLINE=1
export L3D_VLM_ENV=${L3D_VLM_ENV:-$L3D_DATA/envs/vlm}
PY=$L3D_VLM_ENV/bin/python
export VLLM_USE_FLASHINFER_SAMPLER=0  # avoid FlashInfer's JIT top-k/top-p sampler (needs ninja; died on A40 2026-11-29)
# vLLM JIT-compiles kernels on some GPUs (A40: sm_86) and needs ninja + nvcc on PATH (2026-11-29: pointer server died with
# FileNotFoundError 'ninja' on A40; A100 did not need it)
export PATH=$L3D_VLM_ENV/bin:$PATH
command -v nvcc >/dev/null || module load cuda 2>/dev/null || true
export CUDA_HOME=${CUDA_HOME:-$(dirname $(dirname $(command -v nvcc 2>/dev/null || echo /usr/local/cuda/bin/nvcc)))}
export VLLM_CACHE_ROOT=$L3D_DATA/cache/delta/vllm FLASHINFER_WORKSPACE_BASE=$L3D_DATA/cache/delta/flashinfer
export HF_HOME=$L3D_DATA/cache/delta/hf
mkdir -p $VLLM_CACHE_ROOT $FLASHINFER_WORKSPACE_BASE $HF_HOME
LOG=$L3D_DATA/logs/trackD/delta
mkdir -p $LOG
# preflight: the x86 vLLM env has never run on a Delta GPU; fail in seconds, not after a 20-min server timeout
$PY -c "import torch, vllm; torch.zeros(1).cuda(); print('preflight ok', vllm.__version__, torch.__version__, torch.cuda.get_device_name(0))" || { echo "PREFLIGHT FAILED: x86 vLLM env cannot use this GPU"; exit 3; }
LEVEL=${LEVEL:-L0}
if [ -z "${FRAME_DIRS:-}" ]; then
  TASKS=${TASKS:-"place_container_plate press_stapler place_empty_cup"}
  FRAME_DIRS=""; PLAN_NAMES=""
  for t in $TASKS; do FRAME_DIRS="$FRAME_DIRS $L3D_DATA/cache/first_frames/$t/$LEVEL"; PLAN_NAMES="$PLAN_NAMES ${t}_$LEVEL"; done
fi
read -r -a FD <<< "$FRAME_DIRS"
if [ -n "${PLAN_NAMES:-}" ]; then
  read -r -a PN <<< "$PLAN_NAMES"
else
  PN=(); for d in "${FD[@]}"; do PN+=("$(basename $(dirname $d))_$(basename $d)"); done
fi
[ ${#FD[@]} -eq ${#PN[@]} ] || { echo "FRAME_DIRS and PLAN_NAMES differ in length"; exit 1; }
for d in "${FD[@]}"; do [ -n "$(ls $d 2>/dev/null)" ] || { echo "no first frames in $d: run scripts/demo_gpu.sh frames (or l3d.vlm.sim_frames) on a GPU node first"; exit 1; }; done
mkdir -p $L3D_DATA/cache/vlm_plans $LOG
OUTF() { echo $L3D_DATA/cache/vlm_plans/$1.jsonl; }   # the arm suffix (_nolift/_2d) is added by l3d.vlm.plan --arm
# per-unit ports: several planning units can share one node (2026-11-28: two units on fixed ports 8100/8101 collided)
GPU0=$(echo "${CUDA_VISIBLE_DEVICES:-0}" | cut -d, -f1)
RPORT=$((8100 + 20 * GPU0)); PPORT=$((RPORT + 1))
SRV=""
trap '[ -n "$SRV" ] && kill -KILL -- -$SRV 2>/dev/null || true' EXIT
# start_srv <model> <port>: returns only when ready; fails if it dies or takes > 20 min
start_srv() {
  setsid $PY -m l3d.vlm.serve --model $1 --port $2 > $LOG/ai_srv_$1_$2.log 2>&1 &   # own process group: kill reaches EngineCore too
  SRV=$!
  for i in $(seq 1 240); do
    kill -0 $SRV 2>/dev/null || { echo "server $1 died"; tail -30 $LOG/ai_srv_$1_$2.log; exit 1; }
    env -u LD_LIBRARY_PATH curl -sf localhost:$2/v1/models >/dev/null && return 0
    sleep 5
  done
  echo "server $1 timeout"; exit 1
}
stop_srv() {
  kill -TERM -- -$SRV 2>/dev/null || true
  for i in $(seq 1 24); do kill -0 $SRV 2>/dev/null || break; sleep 5; done
  kill -KILL -- -$SRV 2>/dev/null || true
  wait $SRV 2>/dev/null || true; SRV=""
  for i in $(seq 1 24); do   # wait until the GPU memory is really free before the next server
    [ "$(nvidia-smi -i $GPU0 --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 2000 ] && return 0; sleep 5
  done
  echo "GPU memory not freed"; nvidia-smi; exit 1
}

date; hostname; uname -m; nvidia-smi --query-gpu=name,memory.total --format=csv
$PY -c "import vllm,torch,transformers;print('vllm',vllm.__version__,'torch',torch.__version__,'transformers',transformers.__version__)"
# SKIP_NOLIFT=1: only the full and 2d arms (A3: no-lift was 0% at L0); halves the reasoner time
ARMS="full nolift 2d"; [ "${SKIP_NOLIFT:-0}" = 1 ] && ARMS="full 2d"
reasoner_needed() {  # 0 (true) if any frame lacks a cached reasoner output for the full or the nolift prompt
  for i in "${!FD[@]}"; do
    nf=$(ls -d ${FD[$i]}/*/ 2>/dev/null | wc -l)
    raws="$(OUTF ${PN[$i]}).raw"; [ "${SKIP_NOLIFT:-0}" = 1 ] || raws="$raws $L3D_DATA/cache/vlm_plans/${PN[$i]}_nolift.jsonl.raw"
    for raw in $raws; do
      nr=$(ls "$raw" 2>/dev/null | wc -l)
      [ "$nr" -lt "$nf" ] && return 0
    done
  done
  return 1
}
T0=$(date +%s)
if reasoner_needed; then
start_srv reasoner $RPORT; date; echo "reasoner ready after $(( $(date +%s)-T0 )) s"
for i in "${!FD[@]}"; do
  # full-system reasoner prompt (also feeds the 2d arm) and the no-lift prompt (3D points written by the VLM)
  $PY -m l3d.vlm.plan --arm full   --frames ${FD[$i]} --out $(OUTF ${PN[$i]}) --stage reasoner --reasoner-url http://127.0.0.1:$RPORT/v1 | tee $LOG/ai_arms_reasoner_${PN[$i]}.log
  [ "${SKIP_NOLIFT:-0}" = 1 ] || $PY -m l3d.vlm.plan --arm nolift --frames ${FD[$i]} --out $(OUTF ${PN[$i]}) --stage reasoner --reasoner-url http://127.0.0.1:$RPORT/v1 | tee $LOG/ai_arms_nolift_reasoner_${PN[$i]}.log
done
date; echo "reasoner stages done after $(( $(date +%s)-T0 )) s"
stop_srv
else echo "reasoner outputs all cached: skipping the reasoner server"; fi
T1=$(date +%s)
start_srv pointer $PPORT; date; echo "pointer ready after $(( $(date +%s)-T1 )) s"
for i in "${!FD[@]}"; do
  $PY -m l3d.vlm.plan --arm full --frames ${FD[$i]} --out $(OUTF ${PN[$i]}) --stage pointer --pointer-url http://127.0.0.1:$PPORT/v1 | tee $LOG/ai_arms_pointer_${PN[$i]}.log
done
date; echo "pointer stages done after $(( $(date +%s)-T1 )) s"
stop_srv
for i in "${!FD[@]}"; do
  for arm in $ARMS; do
    $PY -m l3d.vlm.plan --arm $arm --frames ${FD[$i]} --out $(OUTF ${PN[$i]}) --stage assemble | tee $LOG/ai_arms_assemble_${arm}_${PN[$i]}.log
  done
done
date; echo "VLM ARMS DONE"
