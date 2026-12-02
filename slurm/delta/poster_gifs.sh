#!/bin/bash
#SBATCH -A bjmd-delta-gpu
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48g
#SBATCH --time=01:00:00
#SBATCH -J l3d_poster_gifs
#SBATCH -o /work/hdd/bjmd/sbhattacharya5/l3d/logs/poster_gifs_%j.out
# Poster illustrations (NOT eval data; writes no result rows): planner P on ground-truth (oracle) contact events in
# RoboTwin's domain-randomised scenes (level L2 = demo_randomized: random background and table texture, cluttered
# table, random light). Head-camera GIFs (same 320x276 format as results/gifs/e2) + one still PNG per episode.
# Several copies may be queued on different partitions: the first to start takes the lock and cancels the rest.
set -uo pipefail
export L3D_DATA=${L3D_DATA:-/work/hdd/bjmd/sbhattacharya5/l3d}
cd ${L3D_REPO:-$HOME/repos/l3d/.claude/worktrees/main-dev} || exit 1
mkdir -p $L3D_DATA/locks
exec 9>$L3D_DATA/locks/poster_gifs.lock
flock -n 9 || { echo "another copy holds the lock; exiting"; exit 0; }
[ -n "${SLURM_JOB_NAME:-}" ] && scancel -u $USER --name="$SLURM_JOB_NAME" --state=PENDING 2>/dev/null || true
PY=$L3D_DATA/envs/robotwin/bin/python
OUT=$L3D_DATA/results/gifs/poster_l2
LOG=$L3D_DATA/logs/poster_gifs; mkdir -p $OUT $LOG
echo "host $(hostname) start $(date) git $(git rev-parse --short HEAD)"; nvidia-smi -L
declare -A EPS=([place_empty_cup]="place_empty_cup:6,place_empty_cup:11,place_empty_cup:12"
                [click_bell]="click_bell:5,click_bell:6,click_bell:11"
                [place_object_stand]="place_object_stand:6,place_object_stand:0,place_object_stand:2,place_object_stand:3")
PIDS=""
for t in "${!EPS[@]}"; do
  WARP_CACHE_PATH=$L3D_DATA/cache/warp/$(hostname -s)/poster_$t CUDA_VISIBLE_DEVICES=0 \
    $PY scripts/record_rollout_gifs.py --executors P --plan_source oracle --level L2 --p_robust \
      --oracle_place_ref rest --episodes "${EPS[$t]}" --wall_limit_s 300 --still --out $OUT > $LOG/$t.log 2>&1 &
  PIDS="$PIDS $!"
done
for p in $PIDS; do wait $p; done
grep -h -E "^GIF|GIFFAIL|SKIP" $LOG/*.log
ls -la $OUT
echo "POSTER GIFS DONE $(date)"
