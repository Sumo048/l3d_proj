#!/bin/bash
#SBATCH -A bjmd-dtai-gh
#SBATCH -p ghx4-interactive
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100g
#SBATCH --time=01:00:00
#SBATCH -J l3d_vlm_sanity_ai
#SBATCH -o /work/hdd/bjmd/sbhattacharya5/l3d/logs/trackD/ai_%j.out
# DeltaAI (aarch64 GH200) port of Track D's job.sh. Fixed pipeline; exits on completion or on any failure
# (incl. a server that dies or never comes up). Code comes from the /work mirror (scripts/sync_mirror.sh).
set -euo pipefail
export L3D_DATA=/work/hdd/bjmd/sbhattacharya5/l3d
M=$L3D_DATA/code_mirror
cd $M; export PYTHONPATH=$M HF_HUB_OFFLINE=1
set +u; module load python/vllm/0.33.0; set -u      # CUDA 13 toolkit, gcc for flashinfer, vllm env vars
export L3D_VLM_ENV=$L3D_DATA/envs/deltaai/vlm
PY=$L3D_VLM_ENV/bin/python
export VLLM_CACHE_ROOT=$L3D_DATA/cache/deltaai/vllm FLASHINFER_WORKSPACE_BASE=$L3D_DATA/cache/deltaai/flashinfer
export HF_HOME=$L3D_DATA/cache/deltaai/hf
mkdir -p $VLLM_CACHE_ROOT $FLASHINFER_WORKSPACE_BASE $HF_HOME
LOG=$L3D_DATA/logs/trackD
DBG=$L3D_DATA/debug/vlm
FR=$L3D_DATA/cache/first_frames_probe/place_empty_cup
OUT=$L3D_DATA/cache/vlm_plans/ai_probe_place_empty_cup.jsonl
mkdir -p $L3D_DATA/cache/vlm_plans $DBG $LOG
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
    [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 2000 ] && return 0; sleep 5
  done
  echo "GPU memory not freed"; nvidia-smi; exit 1
}

date; hostname; uname -m; nvidia-smi --query-gpu=name,memory.total --format=csv
$PY -c "import vllm,torch,transformers;print('vllm',vllm.__version__,'torch',torch.__version__,'transformers',transformers.__version__)"
# reasoner first, then pointer (plan --stage pointer needs the reasoner output): one start per model.
T0=$(date +%s)
start_srv reasoner 8100; date; echo "reasoner ready after $(( $(date +%s)-T0 )) s"
nvidia-smi --query-gpu=memory.used --format=csv | tee $LOG/ai_mem_reasoner.txt
$PY -m l3d.vlm.plan --frames $FR --out $OUT --stage reasoner --reasoner-url http://127.0.0.1:8100/v1 | tee $LOG/ai_plan_reasoner.log
date; echo "reasoner stage done after $(( $(date +%s)-T0 )) s"
stop_srv
T1=$(date +%s)
start_srv pointer 8101; date; echo "pointer ready after $(( $(date +%s)-T1 )) s"
nvidia-smi --query-gpu=memory.used --format=csv | tee $LOG/ai_mem_pointer.txt
$PY -m l3d.vlm.sanity --frames $FR --out $DBG --queries $L3D_DATA/cache/vlm_sanity/queries.json --pointer-url http://127.0.0.1:8101/v1 | tee $LOG/ai_sanity.log
$PY -m l3d.vlm.plan --frames $FR --out $OUT --stage pointer --pointer-url http://127.0.0.1:8101/v1 | tee $LOG/ai_plan_pointer.log
date; echo "pointer stages done after $(( $(date +%s)-T1 )) s"
stop_srv
$PY -m l3d.vlm.plan --frames $FR --out $OUT --stage assemble | tee $LOG/ai_plan_assemble.log
date

# ---- training-throughput benchmark: lgeom overfit on 1 GH200 at the real batch size (256) ----
set +u; module load python/miniforge3_pytorch/2.15.0; set -u
TPY=$L3D_DATA/envs/deltaai/train/bin/python
nvidia-smi --query-gpu=name,memory.used --format=csv
mkdir -p $L3D_DATA/logs/trackB $L3D_DATA/logs/deltaai
timeout 900 $TPY -m l3d.train --cfg configs/lgeom.yaml --overfit --steps 300 --device cuda --batch-size 256 --workers 0 \
  | tee $L3D_DATA/logs/deltaai/train_bench_$SLURM_JOB_ID.log
date; echo "PIPELINE DONE"
