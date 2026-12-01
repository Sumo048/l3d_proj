#!/usr/bin/env bash
# One node's share of a chunk B stage, with infra-failure cleanup and rerun (up to 3 passes).
#   SPLIT=19/27/a BEST=L-geom bash scripts/chunk_b_node.sh <b1|b2|finals|b2,finals> <gpu-slot> [<gpu-slot> ...]
# Comma-separated stages share one job list (in that order), so slots freed by one stage pick up the next.
# SPLIT=A/T/a takes lines with NR%T < A of the priority-ordered job list, A/T/b the rest (two nodes share one list).
set -u
source /scratch/lnayak/l3d_env.sh
cd "$(dirname "$0")/.."
ST=$1; shift
PY=$L3D_DATA/envs/robotwin/bin/python
W=$L3D_DATA/logs/chunkb/${ST//,/+}; mkdir -p "$W"
OUTS=()
: > "$W/all.tsv"
for st in ${ST//,/ }; do
  $PY scripts/chunk_b_jobs.py "$st" ${BEST:+--best $BEST} >> "$W/all.tsv"
  o=$L3D_DATA/results/eval/$( [ "$st" = finals ] && echo b3 || echo "$st" ); mkdir -p "$o"; OUTS+=("$o")
done
IFS=/ read -r A T S <<< "${SPLIT:-1/1/a}"
if [ "$S" = a ]; then awk -v A="$A" -v T="$T" 'NR%T < A' "$W/all.tsv"; else awk -v A="$A" -v T="$T" 'NR%T >= A' "$W/all.tsv"; fi > "$W/mine.tsv"
for pass in 1 2 3; do
  echo "=== $ST pass $pass $(date -Is) jobs=$(wc -l < "$W/mine.tsv")"
  bash scripts/slot_runner.sh "$W/mine.tsv" "$W/logs" "$@"
  r=$($PY scripts/drop_infra_rows.py $(for o in "${OUTS[@]}"; do ls "$o"/*.jsonl 2>/dev/null; done) | tee -a "$W/infra.log" | awk '/INFRA_REMOVED/{print $2}')
  echo "=== $ST pass $pass infra rows removed: $r"
  [ "${r:-0}" = 0 ] && break
done
echo "=== $ST node done $(date -Is) NODE_DONE"
