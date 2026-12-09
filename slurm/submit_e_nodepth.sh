#!/bin/bash
# Paired depth / no-depth reactive run (scripts/e_nodepth_grogu.sh) on the node that holds the L3D envs.
# The envs live on node-local /scratch (grogu-2-5 for /scratch/asatpath/l3d), so pin the node with -w.
#   sbatch -w grogu-2-5 slurm/submit_e_nodepth.sh            (L3D_DATA / RUN can be overridden via --export)
#SBATCH --job-name=e_nodepth
#SBATCH --output=logs/%j_e_nodepth.out
#SBATCH --error=logs/%j_e_nodepth.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH --partition=all
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
mkdir -p logs
bash scripts/e_nodepth_grogu.sh
