#!/bin/bash
#SBATCH --job-name=direction2-constructs
#SBATCH --account=edu
#SBATCH --partition=short,burst
#SBATCH --qos=free
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --no-requeue
#SBATCH --dependency=singleton
set -euo pipefail
cd /insomnia001/depts/edu/users/wt2358/projects/allm-dgsc
exec 9>outputs/.direction2-suite.lock
flock -n 9
export JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=.95
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/direction2-constructs-$SLURM_JOB_ID"
exec /insomnia001/depts/edu/users/wt2358/envs/allm-direction2/bin/python -u -m scripts.direction2_constructs_retry run --study "$1" --devices "$2"
