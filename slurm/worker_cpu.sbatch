#!/bin/bash
#SBATCH --job-name=l3d_worker_cpu
#SBATCH --account=bjmd-delta-cpu
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64g
#SBATCH --time=08:00:00
#SBATCH --output=/work/hdd/bjmd/sbhattacharya5/l3d/logs/workers/%x_%j.out
# Override at submit time, e.g. sbatch --partition=cpu-interactive --time=00:15:00 --cpus-per-task=4 --mem=8g
export L3D_DATA=${L3D_DATA:-/work/hdd/bjmd/sbhattacharya5/l3d}
export L3D_REPO=${L3D_REPO:-$HOME/repos/l3d/.claude/worktrees/main-dev}
cd "$L3D_REPO" || exit 1
exec /usr/bin/python3 scripts/worker.py
