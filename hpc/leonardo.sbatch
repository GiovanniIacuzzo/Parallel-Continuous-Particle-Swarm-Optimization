#!/bin/bash
#SBATCH --job-name=cpso
#SBATCH --partition=dcgp_usr_prod
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=02:00:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
srun --cpu-bind=cores python cpso.py parallel "${1:-smoke}" --max-p 32 --bind
