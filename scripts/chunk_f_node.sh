#!/usr/bin/env bash
# Chunk F1 stage on one trinity node, with infra-failure cleanup and rerun (up to 3 passes).
#   bash scripts/chunk_f_node.sh <oracle|vlm> <gpu-slot> [<gpu-slot> ...]
# Job list from scripts/chunk_f_jobs.py; slots as in scripts/slot_runner.sh (repeat a GPU index for several slots).
set -u
source /scratch/lnayak/l3d_env.sh
cd "$(dirname "$0")/.."
ST=$1; shift
PY=$L3D_DATA/envs/robotwin/bin/python
W=$L3D_DATA/logs/chunkf/$ST; O=$L3D_DATA/results/eval/f1; mkdir -p "$W" "$O"
$PY scripts/chunk_f_jobs.py "$ST" > "$W/jobs.tsv"
for pass in 1 2 3; do
  echo "=== $ST pass $pass $(date -Is) jobs=$(wc -l < "$W/jobs.tsv")"
  bash scripts/slot_runner.sh "$W/jobs.tsv" "$W/logs" "$@"
  r=$($PY scripts/drop_infra_rows.py $(ls "$O"/*.jsonl 2>/dev/null) | tee -a "$W/infra.log" | awk '/INFRA_REMOVED/{print $2}')
  echo "=== $ST pass $pass infra rows removed: $r"
  [ "${r:-0}" = 0 ] && break
done
echo "=== $ST node done $(date -Is) NODE_DONE"
