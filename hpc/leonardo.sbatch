#!/bin/bash
#SBATCH --job-name=cpso2
#SBATCH --partition=dcgp_usr_prod
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=112
#SBATCH --exclusive
#SBATCH --time=06:00:00
#SBATCH --output=slurm-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# One process per node. The driver selects 32 distinct physical cores on one socket.
srun --cpu-bind=none python3 study2/run.py "${1:-pilot}" "${2:-results/leonardo-pilot}" \
  --max-p 32 --bind --shards "${SLURM_ARRAY_TASK_COUNT:-1}" --index "${SLURM_ARRAY_TASK_ID:-0}"
