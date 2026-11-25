#!/usr/bin/env bash
# One fixed GPU test run for track C: expert (E) vs open-loop planner (P) on place_empty_cup and click_bell,
# L0, seeds 0:10 (sim seeds 100000..100009), per-episode wall timeout; then aggregate. Exits when done.
#   srun -A bjmd-delta-gpu -p gpuA40x4-interactive --gpus=1 -t 00:40:00 --mem=48g -c 8 -J l3d_trackC_test bash scripts/trackC_gpu_test.sh
# set -e only around setup; an episode failure never aborts the rest (rollout records errors per episode).
export L3D_DATA=${L3D_DATA:-/work/hdd/bjmd/sbhattacharya5/l3d} PYTHONPYCACHEPREFIX=$HOME/.pycache
export PYTHONPATH=$PWD:$PYTHONPATH
PY=$L3D_DATA/envs/robotwin/bin/python
LOG=$L3D_DATA/logs/trackC; OUT=$L3D_DATA/results/eval
RUN=${RUN:-c_gpu_test}; SEEDS=${SEEDS:-0:10}; TASKS=${TASKS:-place_empty_cup,click_bell}; LIM=${LIM:-240}
set -e
mkdir -p $LOG $OUT
nvidia-smi -L
$PY -c "import l3d.eval.rollout, l3d.eval.executors, l3d.obs, l3d.labels.oracle; print('imports ok')"
set +e
for EX in E P; do
  echo "== $EX"
  $PY -m l3d.eval.rollout --executor $EX --task $TASKS --level L0 --seeds $SEEDS --plan_source oracle \
      --wall_limit_s $LIM --out $OUT/$RUN.jsonl 2>&1 | tee $LOG/$RUN.$EX.log | grep -E "^\[|done:|Error|Traceback" | tail -40
done
echo "== aggregate"
$PY -m l3d.eval.aggregate $OUT/$RUN.jsonl --per_task --out_prefix $OUT/$RUN --n_boot 2000 | tail -40
$PY - <<PYEOF
import json, collections
t = collections.defaultdict(list)
for l in open("$OUT/$RUN.jsonl"):
    try: r = json.loads(l)
    except Exception: continue
    t[(r["task"], r["executor"])].append(r)
for (task, ex), rs in sorted(t.items()):
    v = [r for r in rs if r.get("valid", True)]
    print(f"{task:18s} {ex}: success {sum(r['success'] for r in v)}/{len(v)} (invalid {len(rs)-len(v)})  "
          f"sec/episode mean {sum(r['wall_s'] for r in rs)/max(1,len(rs)):.1f}")
PYEOF
echo "== rollout GIFs (status page; failure-isolated, not eval data)"
PYTHONPATH=$PWD timeout 900 $PY scripts/record_rollout_gifs.py --tasks $TASKS --executors E,P --seed 0 2>&1 | grep -E "^(GIF|GIFFAIL|SKIP)|Error" | tail -12
echo TRACKC_TEST_DONE
