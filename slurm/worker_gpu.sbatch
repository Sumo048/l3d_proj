#!/bin/bash
#SBATCH --job-name=l3d_worker_gpu
#SBATCH --account=bjmd-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=64
#SBATCH --mem=200g
#SBATCH --time=24:00:00
#SBATCH --output=/work/hdd/bjmd/sbhattacharya5/l3d/logs/workers/%x_%j.out
# Override at submit time, e.g. sbatch --gpus-per-node=1 --cpus-per-task=16 --mem=48g --time=04:00:00 slurm/worker_gpu.sbatch
export L3D_DATA=${L3D_DATA:-/work/hdd/bjmd/sbhattacharya5/l3d}
export L3D_REPO=${L3D_REPO:-$HOME/repos/l3d/.claude/worktrees/main-dev}
cd "$L3D_REPO" || exit 1
# exec so SIGTERM from slurm (scancel / walltime) reaches python directly
exec /usr/bin/python3 scripts/worker.py --gpu
