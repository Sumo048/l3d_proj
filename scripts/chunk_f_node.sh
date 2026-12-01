#!/usr/bin/env bash
# Chunk F1 stage on one trinity node, with infra-failure cleanup and rerun (up to 3 passes).
#   [NAME=f1x] [JOBSETS="<args>|<args>"] bash scripts/chunk_f_node.sh <oracle|vlm|frames|f2> <gpu-slot> [<gpu-slot> ...]
# Job list from scripts/chunk_f_jobs.py <stage> <args>, once per '|'-separated JOBSETS entry (default: no extra args);
# slots as in scripts/slot_runner.sh (repeat a GPU index for several slots). The oracle stage first drops no_plan rows
# whose label now exists (scripts/drop_stale_noplan.py), so the resumed commands play those seeds.
set -u
source /scratch/lnayak/l3d_env.sh
cd "$(dirname "$0")/.."
ST=$1; shift
PY=$L3D_DATA/envs/robotwin/bin/python
W=$L3D_DATA/logs/chunkf/${NAME:-$ST}; O=$L3D_DATA/results/eval/$( [ "$ST" = f2 ] && echo f2 || echo f1 ); mkdir -p "$W" "$O"
: > "$W/jobs.tsv"
IFS='|' read -ra SETS <<< "${JOBSETS:-}"; [ ${#SETS[@]} -eq 0 ] && SETS=("")
for js in "${SETS[@]}"; do $PY scripts/chunk_f_jobs.py "$ST" $js >> "$W/jobs.tsv"; done
[ "$ST" = oracle ] && $PY scripts/drop_stale_noplan.py $(ls "$O"/*_oracle*.jsonl 2>/dev/null) | tee -a "$W/stale.log"
if [ "$ST" = frames ]; then   # first frames only: no rollout rows, and never rewrite result files other drivers append to
  bash scripts/slot_runner.sh "$W/jobs.tsv" "$W/logs" "$@"; echo "=== $ST node done $(date -Is) NODE_DONE"; exit 0
fi
for pass in 1 2 3; do
  echo "=== $ST pass $pass $(date -Is) jobs=$(wc -l < "$W/jobs.tsv")"
  bash scripts/slot_runner.sh "$W/jobs.tsv" "$W/logs" "$@"
  r=$($PY scripts/drop_infra_rows.py $(ls "$O"/*.jsonl 2>/dev/null) | tee -a "$W/infra.log" | awk '/INFRA_REMOVED/{print $2}')
  echo "=== $ST pass $pass infra rows removed: $r"
  [ "${r:-0}" = 0 ] && break
done
echo "=== $ST node done $(date -Is) NODE_DONE"
