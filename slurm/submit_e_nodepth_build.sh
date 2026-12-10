#!/bin/bash
# Build the L3D stack on this node's /scratch (scripts/setup_grogu.sh), then run the paired depth / no-depth
# reactive experiment (scripts/e_nodepth_grogu.sh). Node-local data: re-submit to the SAME node (-w) to resume.
#   sbatch -w grogu-1-20 slurm/submit_e_nodepth_build.sh
#SBATCH --job-name=l3d_e_nodepth
#SBATCH --output=logs/%j_e_nodepth.out
#SBATCH --error=logs/%j_e_nodepth.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:6
#SBATCH --mem=120G
#SBATCH --time=05:00:00
#SBATCH --partition=shubhamlong
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs
export L3D_DATA=${L3D_DATA:-/grogu/user/$USER/l3d}   # NFS archive: node /scratch is full on grogu-1-20
echo "job $SLURM_JOB_ID on $(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv
bash scripts/setup_grogu.sh || { echo "SETUP FAILED"; exit 1; }
# GPU ids as this job sees them (0..n-1 under device cgroups); keep only GPUs where a CUDA context can be created
# (on grogu-1-20 two allocated GPUs returned "busy or unavailable" to vLLM, 2026-12-09)
N=$(nvidia-smi -L | wc -l); GOOD=""
for g in $(seq 0 $((N-1))); do
  CUDA_VISIBLE_DEVICES=$g timeout 120 env LD_LIBRARY_PATH=$L3D_DATA/envs/stdcxx $L3D_DATA/envs/robotwin/bin/python -c \
    "import torch; torch.zeros(1).cuda(); torch.cuda.synchronize()" >/dev/null 2>&1 && GOOD="$GOOD $g" || echo "GPU $g unusable"
done
export GPUS="${GOOD# }"
echo "GPUS=$GPUS"
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv
[ $(echo $GPUS | wc -w) -ge 4 ] || { echo "fewer than 4 usable GPUs"; exit 1; }
bash scripts/e_nodepth_grogu.sh
