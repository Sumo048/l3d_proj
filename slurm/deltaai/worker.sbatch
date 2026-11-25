#!/bin/bash
#SBATCH -A bjmd-dtai-gh
#SBATCH -p ghx4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=144
#SBATCH --mem=440g
#SBATCH --time=02:00:00
#SBATCH -J l3d_worker_ai
#SBATCH -o /work/hdd/bjmd/sbhattacharya5/l3d/logs/workers/%x_%j.out
# DeltaAI (aarch64 GH200) GPU worker. Submit from the DeltaAI login node:
#   ssh -o BatchMode=yes gh-login.delta.ncsa.illinois.edu 'cd $L3D_DATA/code_mirror && sbatch slurm/deltaai/worker.sbatch'
# (run scripts/sync_mirror.sh on Delta first). Only 1 interactive job per user; ~2 SU per GPU-hour, so a full
# 4-GPU window costs ~16 SU. With only 2 train units ready, submit with --gpus-per-node=2 to avoid 2 idle GPUs.
# Claims only aarch64 units (l3d.manifest.arch_ok). Exits as soon as nothing is ready and nothing is running.
set -eu
export L3D_DATA=/work/hdd/bjmd/sbhattacharya5/l3d
export L3D_REPO=$L3D_DATA/code_mirror          # DeltaAI cannot see /u
mkdir -p $L3D_DATA/logs/workers
cd "$L3D_REPO"
set +u; module load python/miniforge3_pytorch/2.15.0; set -u
# system python3 on DeltaAI is 3.6; the worker (stdlib only) runs with the train env's python (3.12).
PY=$L3D_DATA/envs/deltaai/train/bin/python
# worker.py reads the time left via `squeue -h -j $SLURM_JOB_ID -o %L`; if that fails it would run with no walltime
# guard, so pass an explicit fallback (job limit minus a margin) in that case.
LEFT=$(squeue -h -j "$SLURM_JOB_ID" -o %L 2>/dev/null || true)
echo "squeue %L = '$LEFT'"
EXTRA=""
[ -z "$LEFT" ] && EXTRA="--walltime-min 115"
echo "worker python: $($PY --version) host $(hostname) arch $(uname -m)"
# exec so SIGTERM from slurm (scancel / walltime) reaches the worker, which releases running units back to pending.
exec $PY scripts/worker.py --gpu --gpus ${SLURM_GPUS_ON_NODE:-4} --cpus ${SLURM_CPUS_ON_NODE:-144} --mem-gb 430 $EXTRA
