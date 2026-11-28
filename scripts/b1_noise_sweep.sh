#!/usr/bin/env bash
# B1 contact-noise sweep for one (level, task): P on oracle events at 0/0.5/1/2/4 cm contact noise,
# plus the expert E on the same seeds as the reference. Screening (20 seed indices; click_bell more,
# since many of its seeds draw the other bell and are invalid). Resumable: rollout skips done episodes.
#   usage: bash scripts/b1_noise_sweep.sh <L0|L1> <task> <gpu>
# Learned arms (L-blind, L-geom) are added with EXECUTORS="P L-blind L-geom" CKPT_LBLIND=... CKPT_LGEOM=...
set -u
unset LD_LIBRARY_PATH
L=$1; T=$2; G=$3
export L3D_DATA=${L3D_DATA:?set L3D_DATA}
export CUDA_VISIBLE_DEVICES=$G PYTHONPATH=$PWD
export PYTHONPYCACHEPREFIX=${PYTHONPYCACHEPREFIX:-$L3D_DATA/.pycache}
PY=$L3D_DATA/envs/robotwin/bin/python
OUT=$L3D_DATA/results/eval/b1
NOISES=${NOISES:-"0 0.5 1 2 4"}
EXECUTORS=${EXECUTORS:-P}
SEEDS=${SEEDS:-0:20}
if [ "$T" = click_bell ]; then SEEDS=${SEEDS_BELL:-$([ "$L" = L0 ] && echo 0:50 || echo 0:35)}; fi
mkdir -p "$OUT"
echo "=== B1 $L $T gpu=$G seeds=$SEEDS host=$(hostname) start=$(date -Is)"
for n in $NOISES; do
  for ex in $EXECUTORS; do
    ck=""
    case $ex in L-blind) ck="--ckpt ${CKPT_LBLIND:?}";; L-geom) ck="--ckpt ${CKPT_LGEOM:?}";; esac
    $PY -m l3d.eval.rollout --executor "$ex" --task "$T" --level "$L" --noise_cm "$n" --fields all \
        --seeds "$SEEDS" --plan_source oracle $ck --out "$OUT/${L}_${T}_${ex}.jsonl"
  done
done
# expert reference (plan-free, noise does not apply)
[ "${RUN_E:-1}" = 1 ] && $PY -m l3d.eval.rollout --executor E --task "$T" --level "$L" --seeds "$SEEDS" \
    --out "$OUT/${L}_${T}_E.jsonl"
echo "=== B1 $L $T end=$(date -Is)"
