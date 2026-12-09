#!/bin/bash
# Retry experiment: does an agent that can look again and retry still need sensed depth?
# Reactive agent, two arms on the SAME seeds, servers, sim install and budgets:
#   depth    : tools look / point / lift / surface_normal / execute_skill / done          (as scripts/e_grogu.sh)
#   no_depth : --no-depth  -> no lift / surface_normal; the nolift camera text (prompts.camera_description) is added to
#              the first user turn and the reasoner writes base-frame 3D points for execute_skill itself
# Everything else identical: L0, executor P, check_success off, MAX_TURNS=20, MAX_WALL=840, seeds 0:10.
# Layout (as e_grogu.sh): GPUS[0] + GPUS[2] reasoner (Qwen3.6-27B-FP8), GPUS[1] pointer (Embodied-R1.5), rest sims;
# one sim process per (task, arm) = 6 processes; each (task) uses the same reasoner server in both arms.
# Resumable (same RUN skips episodes on disk).   RUN=nd1 bash scripts/e_nodepth_grogu.sh
set -uo pipefail
export L3D_DATA=${L3D_DATA:-/scratch/asatpath/l3d}                 # node-local on grogu-2-5
export L3D_REPO=${L3D_REPO:-$(cd "$(dirname "$0")/.." && pwd)}    # this checkout (branch exp/e-nodepth)
cd "$L3D_REPO" || exit 1
export PYTHONPATH=$PWD PYTHONPYCACHEPREFIX=$L3D_DATA/pycache HF_HUB_OFFLINE=1
export LD_LIBRARY_PATH=$L3D_DATA/envs/stdcxx
export L3D_VLM_ENV=$L3D_DATA/envs/vlm
VPY=$L3D_VLM_ENV/bin/python; SPY="env LD_LIBRARY_PATH=$L3D_DATA/envs/stdcxx $L3D_DATA/envs/robotwin/bin/python"
export VLLM_CACHE_ROOT=$L3D_DATA/cache/grogu/vllm FLASHINFER_WORKSPACE_BASE=$L3D_DATA/cache/grogu/flashinfer HF_HOME=$L3D_DATA/cache/grogu/hf
export VLLM_USE_FLASHINFER_SAMPLER=0 PATH=$L3D_VLM_ENV/bin:$PATH
NVB=$(ls -d $L3D_VLM_ENV/lib/python3.12/site-packages/nvidia/cu13/bin 2>/dev/null || true); [ -n "$NVB" ] && export PATH=$NVB:$PATH
RUN=${RUN:-nd1}
TASKS=${TASKS:-"click_bell press_stapler place_object_stand"}
SEEDS=${SEEDS:-0:10}; LEVEL=L0; EXECUTOR=P; MAX_TURNS=${MAX_TURNS:-20}; MAX_WALL=${MAX_WALL:-840}
GPUS=(${GPUS:-0 1 2 3 4 5 6 7})        # GPUS[0], GPUS[2]: reasoners; GPUS[1]: pointer; rest: sims
SIM_GPUS=(${GPUS[@]:3})
LOG=$L3D_DATA/logs/trackD; EVAL=$L3D_DATA/results/eval
mkdir -p $LOG $EVAL $VLLM_CACHE_ROOT $FLASHINFER_WORKSPACE_BASE $HF_HOME
RURLS=(http://127.0.0.1:8100/v1 http://127.0.0.1:8102/v1); PURL=http://127.0.0.1:8101/v1
SRVS=""; SIMS=""
cleanup() {
  for p in $SIMS; do kill -KILL -- -$p 2>/dev/null || true; done
  for p in $SRVS; do kill -TERM -- -$p 2>/dev/null || true; done
  sleep 5
  for p in $SRVS; do kill -KILL -- -$p 2>/dev/null || true; done
}
trap cleanup EXIT
echo "git rev: $(git rev-parse --short HEAD) host: $(hostname) start: $(date) run: $RUN tasks: $TASKS seeds: $SEEDS turns: $MAX_TURNS wall: $MAX_WALL"
$VPY -c "import vllm,torch,transformers;print('vllm',vllm.__version__,'torch',torch.__version__,'transformers',transformers.__version__)" || exit 1

start_srv() {  # start_srv <gpu> <model> <port>
  CUDA_VISIBLE_DEVICES=$1 setsid $VPY -m l3d.vlm.serve --model $2 --port $3 > $LOG/nd_${RUN}_srv_$2_$3.log 2>&1 &
  SRVS="$SRVS $!"; LAST=$!
}
ready() {  # ready <pid> <port> <name>
  for i in $(seq 1 360); do
    kill -0 $1 2>/dev/null || { echo "server $3 died"; tail -30 $LOG/nd_${RUN}_srv_$3_$2.log; return 1; }
    env -u LD_LIBRARY_PATH curl -sf localhost:$2/v1/models >/dev/null && return 0
    sleep 5
  done
  echo "server $3 timeout"; return 1
}
T0=$(date +%s)
start_srv ${GPUS[0]} reasoner 8100; R1=$LAST
start_srv ${GPUS[2]} reasoner 8102; R2=$LAST
start_srv ${GPUS[1]} pointer 8101;  P1=$LAST

# wiring check of the no-depth path while models load (scripted reasoner; no servers)
CUDA_VISIBLE_DEVICES=${SIM_GPUS[0]} $SPY -m l3d.agent.rollout_reactive --mock --smoke --no-depth --task ${TASKS%% *} \
    --level $LEVEL --seeds 0:1 --executor $EXECUTOR --out $EVAL/reactive_${RUN}_mock.jsonl > $LOG/nd_${RUN}_mock.log 2>&1 \
  && echo "MOCK SMOKE (no-depth) OK" || { echo "MOCK SMOKE FAILED"; tail -20 $LOG/nd_${RUN}_mock.log; exit 1; }

ready $R1 8100 reasoner || exit 1; ready $R2 8102 reasoner || exit 1; ready $P1 8101 pointer || exit 1
echo "servers ready after $(( $(date +%s)-T0 )) s"
nvidia-smi --query-gpu=index,memory.used --format=csv

i=0; PIDS=""
for t in $TASKS; do
  RURL=${RURLS[$((i % 2))]}
  for arm in depth no_depth; do
    G=${SIM_GPUS[$((i % ${#SIM_GPUS[@]}))]}; i=$((i+1))
    if [ $arm = depth ]; then R=${RUN}d; FLAG=""; else R=${RUN}n; FLAG="--no-depth"; fi
    mkdir -p $L3D_DATA/results/gifs/reactive/$R
    CUDA_VISIBLE_DEVICES=$G setsid $SPY -m l3d.agent.rollout_reactive --task $t --level $LEVEL --seeds $SEEDS $FLAG \
        --executor $EXECUTOR --max-turns $MAX_TURNS --max-wall-s $MAX_WALL --model_tag reactive_$arm \
        --out $EVAL/reactive_${R}_$t.jsonl --reasoner-url $RURL --pointer-url $PURL \
        --gif-dir $L3D_DATA/results/gifs/reactive/$R > $LOG/nd_${R}_sim_$t.log 2>&1 &
    SIMS="$SIMS $!"; PIDS="$PIDS $!:$t/$arm"
  done
done
RC=0
for pt in $PIDS; do
  wait ${pt%%:*} || { echo "${pt##*:} exited non-zero"; RC=1; }
  echo "${pt##*:} finished $(date +%T)"
done
SIMS=""
cleanup; SRVS=""
$SPY scripts/e_nodepth_summary.py --dir $EVAL --depth-run ${RUN}d --nodepth-run ${RUN}n --tasks "${TASKS// /,}" \
    --out $L3D_DATA/results/e_nodepth/$RUN
echo "E-NODEPTH DONE rc=$RC $(date)"
exit $RC
