#!/usr/bin/env bash
# Chunk B on trinity (no scheduler, one node): independent of the Delta/DeltaAI queue.
#   GPUS="0 1 2 3" NPAR=24 bash scripts/chunk_b_trinity.sh <stage>     (from the repo root)
# Stages, run in order (each is resumable: labels/rollouts skip finished episodes, training resumes latest.pt):
#   labels   30 label units (10 train tasks x 3 shards x 20 eps, L0), same commands as scripts/make_label_units.py
#   convert  labels -> train_cache
#   train    v2 L-blind and L-geom (configs/*_v2.yaml), training seeds $TRAIN_SEEDS (default 0 1 2), one GPU each
#   b1       L-blind + L-geom (seed 0) contact-noise sweep at L0/L1 (scripts/b1_driver.sh); L0 0 cm = A1 cells = gate G1
#   b2       field ablation for $BEST (L-blind|L-geom): centre, approach, closing, target at L0 (all = B1 0 cm)
#   finals   100 seed indices at L0, 0 cm: P and $BEST seeds s0 s1 s2 (--model_tag s<k>)
set -u
source /scratch/lnayak/l3d_env.sh
cd "$(dirname "$0")/.."
GPUS=(${GPUS:-0}); NPAR=${NPAR:-12}
PY=$L3D_DATA/envs/robotwin/bin/python
LOG=$L3D_DATA/logs/chunkb; JOBS=$LOG/jobs; mkdir -p "$LOG" "$JOBS" "$L3D_DATA/logs/trackB"
TASKS="pick_diverse_bottles place_empty_cup place_container_plate place_object_stand place_shoe move_can_pot place_bread_basket click_bell press_stapler beat_block_hammer"
ck() { echo "$L3D_DATA/ckpt/$1_v2_s$2/best.pt"; }   # ck lgeom 0
exname() { case $1 in lblind) echo L-blind;; lgeom) echo L-geom;; esac; }

# Write one job script per line of "<name>\t<cmd>" on stdin; run NPAR at a time, GPUs round robin.
run_jobs() {
  local stage=$1 i=0 name cmd jd; jd=$(mktemp -d "$JOBS/$stage.XXXX")   # own dir per call: concurrent calls must not run each other's jobs
  while IFS=$'\t' read -r name cmd; do
    g=${GPUS[$((i % ${#GPUS[@]}))]}; i=$((i+1))
    printf '#!/bin/bash\nexport CUDA_VISIBLE_DEVICES=%s\ncd %q\n{ echo "=== %s gpu=%s start=$(date -Is)"; %s; echo "=== rc=$? end=$(date -Is)"; } >> %q 2>&1\n' \
      "$g" "$PWD" "$name" "$g" "$cmd" "$LOG/$stage/$name.log" > "$jd/$(printf %03d $i)_$name.sh"   # index keeps submit order
  done
  mkdir -p "$LOG/$stage"
  echo "=== $stage: $i jobs, npar=$NPAR, gpus=${GPUS[*]}, start $(date -Is)"
  ls "$jd"/*.sh | xargs -P "$NPAR" -n 1 bash
  echo "=== $stage: end $(date -Is) STAGE_DONE"
}

case ${1:?stage} in
labels)
  for t in $TASKS; do for k in 0 1 2; do
    printf '%s\t%s\n' "${t}_s$k" "$PY -m l3d.labels.generate --task $t --episodes 20 --shard $k/3 --level L0 --out $L3D_DATA/data/labels"
  done; done | run_jobs labels ;;
convert)
  $PY -m l3d.data.convert --src "$L3D_DATA/data/labels" --dst "$L3D_DATA/data/train_cache" --workers 16 ;;
train)
  for s in ${TRAIN_SEEDS:-0 1 2}; do for n in lgeom lblind; do
    printf '%s\t%s\n' "${n}_s$s" "$PY -m l3d.train --cfg configs/${n}_v2.yaml --device cuda --batch-size 256 --out-dir $L3D_DATA/ckpt/${n}_v2_s$s --seed $s"
  done; done | run_jobs train ;;
b1)
  EXECUTORS="L-blind L-geom" CKPT_LBLIND=$(ck lblind 0) CKPT_LGEOM=$(ck lgeom 0) RUN_E=0 \
    B1_LOG=$L3D_DATA/logs/b1_learned GPUS="${GPUS[*]}" NPAR=$NPAR bash scripts/b1_driver.sh ;;
b2)
  B=${BEST:?BEST=lblind|lgeom}; E=$(exname "$B"); OUT=$L3D_DATA/results/eval/b2; mkdir -p "$OUT"
  for f in centre approach closing target; do for t in $TASKS; do
    S=0:20; [ "$t" = click_bell ] && S=0:50
    printf '%s\t%s\n' "${f}_$t" "$PY -m l3d.eval.rollout --executor $E --task $t --level L0 --fields $f --seeds $S --plan_source oracle --ckpt $(ck "$B" 0) --out $OUT/L0_${t}_${E}_$f.jsonl"
  done; done | run_jobs b2 ;;
finals)
  B=${BEST:?BEST=lblind|lgeom}; E=$(exname "$B"); OUT=$L3D_DATA/results/eval/b3; mkdir -p "$OUT"
  for t in $TASKS; do
    for sh in 0 1 2 3; do   # 4 shards per (task, arm) so the long cells spread over processes
      S=0:100; [ "$t" = click_bell ] && S=0:250
      printf '%s\t%s\n' "P_${t}_$sh" "$PY -m l3d.eval.rollout --executor P --task $t --level L0 --seeds $S --shard $sh/4 --plan_source oracle --out $OUT/L0_${t}_P_sh$sh.jsonl"
      for s in 0 1 2; do
        printf '%s\t%s\n' "${B}s${s}_${t}_$sh" "$PY -m l3d.eval.rollout --executor $E --task $t --level L0 --seeds $S --shard $sh/4 --plan_source oracle --ckpt $(ck "$B" $s) --model_tag s$s --out $OUT/L0_${t}_${E}_s${s}_sh$sh.jsonl"
      done
    done
  done | run_jobs finals ;;
*) echo "unknown stage $1"; exit 2 ;;
esac
