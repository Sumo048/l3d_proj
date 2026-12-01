#!/usr/bin/env bash
# Run a "<name>\t<cmd>" job list with a fixed number of processes per GPU (no scheduler on trinity).
#   bash scripts/slot_runner.sh <jobs.tsv> <logdir> <gpu> [<gpu> ...]
# Each argument after logdir is one slot; repeat a GPU index to give it several slots (e.g. "6 6 6 0 0").
# Every slot pulls the next job from a shared counter (flock), so a GPU never runs more processes than its slots.
# One learned-executor rollout peaks at ~5.6 GB GPU memory in B1 and up to ~7.4 GB in B2/B3 (measured 2026-11-29):
# size slots to the free memory, with headroom for the other users' jobs.
set -u
JOBF=$1; LOGDIR=$2; shift 2; SLOTS=("$@")
# <jobs.tsv>.slots, if present, overrides the slot list (lets a later pass of chunk_b_node.sh run with fewer slots)
[ -s "$JOBF.slots" ] && read -ra SLOTS < "$JOBF.slots"
mkdir -p "$LOGDIR"; Q=$JOBF.next; echo 0 > "$Q"
N=$(wc -l < "$JOBF")
echo "=== slot_runner start $(date -Is) jobs=$N slots=${#SLOTS[@]} (${SLOTS[*]}) host=$(hostname)"
worker() {
  local g=$1 n line name cmd
  while true; do
    n=$(flock "$Q.lock" bash -c 'n=$(cat "$1"); echo $((n+1)) > "$1"; echo $n' _ "$Q")
    [ "$n" -ge "$N" ] && break
    line=$(sed -n "$((n+1))p" "$JOBF"); name=${line%%$'\t'*}; cmd=${line#*$'\t'}
    { echo "=== $name gpu=$g start=$(date -Is)"; CUDA_VISIBLE_DEVICES=$g bash -c "$cmd"; echo "=== rc=$? end=$(date -Is)"; } \
      >> "$LOGDIR/$name.log" 2>&1
    echo "job $((n+1))/$N $name gpu=$g done $(date +%T)"
  done
}
for g in "${SLOTS[@]}"; do worker "$g" & done
wait
echo "=== slot_runner end $(date -Is) SLOTS_DONE"
