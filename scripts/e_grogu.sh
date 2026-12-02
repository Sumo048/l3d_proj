#!/bin/bash
# Chunk E (E1 bring-up + E2 reactive vs one-shot) on grogu-2-5 (8x RTX A6000 48 GB, no scheduler inside the job).
# grogu copy of scripts/reactive_gpu.sh (dev 63849f4) + a one-shot arm run HERE on the same sim and the same prompt
# version (corrected arm prompt for both), so the pair needs no armfix caveat:
#   GPU0 reasoner  GPU1 pointer  GPU2-4 reactive sims (one task each)  GPU5-7 first frames, then one-shot rollouts
set -uo pipefail
export L3D_DATA=/scratch/asatpath/l3d
export L3D_REPO=/home/asatpath/msr_project/l3d_proj
cd "$L3D_REPO" || exit 1
export PYTHONPATH=$PWD PYTHONPYCACHEPREFIX=/scratch/asatpath/pycache HF_HUB_OFFLINE=1
export LD_LIBRARY_PATH=$L3D_DATA/envs/stdcxx   # gcc-12 libstdc++: cuRobo build + miniforge sqlite3 (vLLM) need GLIBCXX >= 3.4.30
export L3D_VLM_ENV=$L3D_DATA/envs/vlm
VPY=$L3D_VLM_ENV/bin/python; SPY="env LD_LIBRARY_PATH=$L3D_DATA/envs/stdcxx $L3D_DATA/envs/robotwin/bin/python"
export VLLM_CACHE_ROOT=$L3D_DATA/cache/grogu/vllm FLASHINFER_WORKSPACE_BASE=$L3D_DATA/cache/grogu/flashinfer HF_HOME=$L3D_DATA/cache/grogu/hf
export VLLM_USE_FLASHINFER_SAMPLER=0 PATH=$L3D_VLM_ENV/bin:$PATH
NVB=$(ls -d $L3D_VLM_ENV/lib/python3.12/site-packages/nvidia/cu13/bin 2>/dev/null || true); [ -n "$NVB" ] && export PATH=$NVB:$PATH
RUN=${RUN:-grogu1}
TASKS=${TASKS:-"click_bell press_stapler place_object_stand"}
SEEDS=${SEEDS:-0:5}; LEVEL=L0; EXECUTOR=P; MAX_TURNS=${MAX_TURNS:-10}; MAX_WALL=${MAX_WALL:-420}
LOG=$L3D_DATA/logs/trackD; EVAL=$L3D_DATA/results/eval; GIFS=$L3D_DATA/results/gifs/reactive/$RUN
mkdir -p $LOG $EVAL/e2_L0 $GIFS $VLLM_CACHE_ROOT $FLASHINFER_WORKSPACE_BASE $HF_HOME $L3D_DATA/cache/vlm_plans
RURL=http://127.0.0.1:8100/v1; PURL=http://127.0.0.1:8101/v1
SRV_R=""; SRV_P=""; SIMS=""
cleanup() {
  for p in $SIMS; do kill -KILL -- -$p 2>/dev/null || true; done
  for p in $SRV_R $SRV_P; do [ -n "$p" ] && { kill -TERM -- -$p 2>/dev/null || true; }; done
  sleep 5
  for p in $SRV_R $SRV_P; do [ -n "$p" ] && { kill -KILL -- -$p 2>/dev/null || true; }; done
}
trap cleanup EXIT
echo "git rev: $(git rev-parse --short HEAD) host: $(hostname) start: $(date) run: $RUN"
$VPY -c "import vllm,torch,transformers;print('vllm',vllm.__version__,'torch',torch.__version__,'cuda',torch.version.cuda,'transformers',transformers.__version__)" || exit 1

start_srv() {  # start_srv <var> <gpu> <model> <port>
  CUDA_VISIBLE_DEVICES=$2 setsid $VPY -m l3d.vlm.serve --model $3 --port $4 > $LOG/reactive_${RUN}_srv_$3.log 2>&1 &
  printf -v "$1" "%s" "$!"
}
ready() {
  for i in $(seq 1 360); do
    kill -0 $1 2>/dev/null || { echo "server $3 died"; tail -30 $LOG/reactive_${RUN}_srv_$3.log; return 1; }
    env -u LD_LIBRARY_PATH curl -sf localhost:$2/v1/models >/dev/null && return 0
    sleep 5
  done
  echo "server $3 timeout"; return 1
}
T0=$(date +%s)
start_srv SRV_R 0 reasoner 8100
start_srv SRV_P 1 pointer 8101

# ---- while the models load: E1 mock smoke (GPU2) and first frames for the one-shot arm (GPU5-7) ----
FIRST=${TASKS%% *}
( CUDA_VISIBLE_DEVICES=2 $SPY -m l3d.agent.rollout_reactive --mock --smoke --task $FIRST --level $LEVEL --seeds 0:1 \
    --executor $EXECUTOR --out $EVAL/reactive_${RUN}_mock.jsonl > $LOG/reactive_${RUN}_mock.log 2>&1 \
  && echo "MOCK SMOKE OK $(tail -1 $EVAL/reactive_${RUN}_mock.jsonl.smoke 2>/dev/null | cut -c1-300)" \
  || { echo "MOCK SMOKE FAILED"; tail -20 $LOG/reactive_${RUN}_mock.log; } ) &
SMOKE=$!
G=5; FPIDS=""
for t in $TASKS; do
  CUDA_VISIBLE_DEVICES=$G $SPY -m l3d.vlm.sim_frames --task $t --level $LEVEL --seeds $SEEDS \
      --out $L3D_DATA/cache/first_frames/$t/$LEVEL > $LOG/e_${RUN}_frames_$t.log 2>&1 &
  FPIDS="$FPIDS $!"; G=$((G+1))
done
wait $SMOKE
FR=0; for p in $FPIDS; do wait $p || FR=1; done
[ $FR = 0 ] && echo "FIRST FRAMES OK $(date)" || echo "FIRST FRAMES: a task failed (see $LOG/e_${RUN}_frames_*.log)"

ready $SRV_R 8100 reasoner || exit 1; echo "reasoner ready after $(( $(date +%s)-T0 )) s"
ready $SRV_P 8101 pointer || exit 1;  echo "pointer ready after $(( $(date +%s)-T0 )) s"
nvidia-smi --query-gpu=index,memory.used --format=csv

# ---- E2 reactive: one task per sim GPU (2, 3, 4) ----
G=2; PIDS=""
for t in $TASKS; do
  CUDA_VISIBLE_DEVICES=$G setsid $SPY -m l3d.agent.rollout_reactive --task $t --level $LEVEL --seeds $SEEDS \
      --executor $EXECUTOR --max-turns $MAX_TURNS --max-wall-s $MAX_WALL --out $EVAL/reactive_${RUN}_$t.jsonl \
      --reasoner-url $RURL --pointer-url $PURL --gif-dir $GIFS > $LOG/reactive_${RUN}_sim_$t.log 2>&1 &
  SIMS="$SIMS $!"; PIDS="$PIDS $!:$t"; G=$((G+1))
done

# ---- E2 one-shot: plan once from the first frame (full arm, same prompt version), then P on GPUs 5-7 ----
OPIDS=""; G=5
for t in $TASKS; do
  ( set -e
    PF=$L3D_DATA/cache/vlm_plans/${t}_${LEVEL}.jsonl
    $VPY -m l3d.vlm.plan --arm full --frames $L3D_DATA/cache/first_frames/$t/$LEVEL --out $PF --stage reasoner --reasoner-url $RURL
    $VPY -m l3d.vlm.plan --arm full --frames $L3D_DATA/cache/first_frames/$t/$LEVEL --out $PF --stage pointer --pointer-url $PURL
    $VPY -m l3d.vlm.plan --arm full --frames $L3D_DATA/cache/first_frames/$t/$LEVEL --out $PF --stage assemble
    CUDA_VISIBLE_DEVICES=$G $SPY -m l3d.eval.rollout --executor P --task $t --level $LEVEL --seeds $SEEDS \
        --plan_source vlm --vlm_arm full --out $EVAL/e2_L0/P_full_$t.jsonl
  ) > $LOG/e_${RUN}_oneshot_$t.log 2>&1 &
  OPIDS="$OPIDS $!:$t"; G=$((G+1))
done
for pt in $OPIDS; do wait ${pt%%:*} && echo "one-shot ${pt##*:} done" || echo "one-shot ${pt##*:} FAILED (see $LOG/e_${RUN}_oneshot_${pt##*:}.log)"; done
RC=0
for pt in $PIDS; do
  wait ${pt%%:*} || { echo "reactive ${pt##*:} exited non-zero"; RC=1; }
  grep -v -i warn $LOG/reactive_${RUN}_sim_${pt##*:}.log | tail -8
done
SIMS=""
cleanup; SRV_R=""; SRV_P=""
L3D_DATA=$L3D_DATA $SPY scripts/e_summary.py --run $RUN --out $L3D_DATA/results/e
echo "E DONE rc=$RC $(date)"
exit $RC
