#!/usr/bin/env bash
# Runs B1 for every (level, task) cell, NPAR at a time, spread over the GPUs in $GPUS (round robin).
#   GPUS="1 2 3 4" NPAR=12 bash scripts/b1_driver.sh        (from the repo root; L3D_DATA set)
# L1 skips place_empty_cup and beat_block_hammer (fixed object, no held-out instance).
set -u
GPUS=(${GPUS:-0})
NPAR=${NPAR:-4}
LOG=${B1_LOG:-$L3D_DATA/logs/b1}; mkdir -p "$LOG"
TASKS_L0="click_bell pick_diverse_bottles place_empty_cup place_container_plate place_object_stand place_shoe move_can_pot place_bread_basket press_stapler beat_block_hammer"
TASKS_L1="click_bell pick_diverse_bottles place_container_plate place_object_stand place_shoe move_can_pot place_bread_basket press_stapler"
i=0; jobs_txt=""
for t in $TASKS_L0; do jobs_txt+="L0 $t ${GPUS[$((i % ${#GPUS[@]}))]}"$'\n'; i=$((i+1)); done
for t in $TASKS_L1; do jobs_txt+="L1 $t ${GPUS[$((i % ${#GPUS[@]}))]}"$'\n'; i=$((i+1)); done
echo "=== driver start $(date -Is) cells=$i npar=$NPAR gpus=${GPUS[*]}"
printf "%s" "$jobs_txt" | xargs -P "$NPAR" -L 1 sh -c 'bash scripts/b1_noise_sweep.sh "$0" "$1" "$2" > "'"$LOG"'/$0_$1.log" 2>&1; echo "cell $0 $1 rc=$?"'
echo "=== driver end $(date -Is) B1_DRIVER_DONE"
