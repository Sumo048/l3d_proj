#!/usr/bin/env bash
# End-to-end demo, fixed command sequence for ONE Delta GPU job (A100/A40, 1 GPU). Exits when done. Two modes:
#   srun -A bjmd-delta-gpu -p gpuA100x4-interactive --gpus=1 -t 01:00:00 --mem=64g -c 8 bash scripts/demo_gpu.sh frames
#   srun ... bash scripts/demo_gpu.sh demo <L-geom best.pt> [vlm|oracle]
# frames : first frames for 3 train tasks x 2 seeds (L0, eval seeds 0:2), written to cache/first_frames/<task>/L0/.
#          Then checks the VLM plans; if missing prints the DeltaAI command and exits 2.
# demo   : needs the VLM plans (unless oracle); runs scripts/demo_pipeline.py (executor H) per task x seed -> 6 GIFs.
export L3D_DATA=${L3D_DATA:-/work/hdd/bjmd/sbhattacharya5/l3d} PYTHONPYCACHEPREFIX=$HOME/.pycache
export PYTHONPATH=$PWD:$PYTHONPATH
PY=$L3D_DATA/envs/robotwin/bin/python
TASKS="place_container_plate press_stapler place_empty_cup"; LEVEL=L0; SEEDS="0:2"
MODE=${1:-frames}
echo "git rev: $(git rev-parse HEAD 2>/dev/null)  host: $(hostname)  start: $(date)  mode: $MODE"
nvidia-smi -L

plans_ok() {  # every task's demo plan file has an ok entry for seeds 0 and 1
  $PY - "$L3D_DATA" $LEVEL $TASKS <<'EOF'
import json, os, sys
d, lv, tasks = sys.argv[1], sys.argv[2], sys.argv[3:]
bad = []
for t in tasks:
    p = f"{d}/cache/vlm_plans/demo_{t}_{lv}.jsonl"
    ok = {json.loads(l)["frame_id"]: json.loads(l)["status"] for l in open(p)} if os.path.exists(p) else {}
    for s in (0, 1):
        if ok.get(f"{lv}_s{s:06d}") != "ok":
            bad.append((t, s, ok.get(f"{lv}_s{s:06d}", "missing")))
for b in bad:
    print("NO PLAN:", b)
sys.exit(1 if bad else 0)
EOF
}

if [ "$MODE" = frames ]; then
  for t in $TASKS; do
    echo "== first frames $t"
    timeout 1200 $PY -m l3d.vlm.sim_frames --task $t --level $LEVEL --seeds $SEEDS --out $L3D_DATA/cache/first_frames/$t/$LEVEL/ 2>&1 | tail -8
  done
  if plans_ok; then echo "VLM plans already present; next: bash scripts/demo_gpu.sh demo <ckpt>"; echo DEMO_FRAMES_DONE; exit 0; fi
  cat <<EOT
== VLM plans missing. The VLM runs on DeltaAI. On a DeltaAI login node run, from the repo checkout:
   bash scripts/sync_mirror.sh
   sbatch slurm/deltaai/vlm_plan.sbatch
   # wait for "VLM PLAN DONE" in $L3D_DATA/logs/trackD/ai_plan_<jobid>.out, then on a Delta GPU run:
   bash scripts/demo_gpu.sh demo <L-geom best.pt>
EOT
  echo DEMO_FRAMES_DONE_PLANS_MISSING; exit 2
fi

if [ "$MODE" = demo ]; then
  CKPT=${2:?usage: demo_gpu.sh demo <ckpt> [vlm|oracle]}; SRC=${3:-vlm}
  [ -f "$CKPT" ] || { echo "checkpoint not found: $CKPT"; exit 1; }
  if [ "$SRC" = vlm ] && ! plans_ok; then echo "VLM plans missing: run 'bash scripts/demo_gpu.sh frames' and the printed DeltaAI command first"; exit 2; fi
  for t in $TASKS; do for s in 0 1; do
    echo "== demo $t seed $s ($SRC)"
    timeout 1500 $PY scripts/demo_pipeline.py --task $t --level $LEVEL --seed $s --executor H --ckpt $CKPT --plan_source $SRC 2>&1 | grep -v -i warn | tail -12
  done; done
  ls -la $L3D_DATA/results/gifs/pipeline_*; echo DEMO_DONE; exit 0
fi
echo "unknown mode $MODE (frames|demo)"; exit 1
