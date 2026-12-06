#!/bin/bash
#SBATCH --job-name=direction2-prefix
#SBATCH --account=edu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --no-requeue
#SBATCH --dependency=singleton
set -euo pipefail
cd /insomnia001/depts/edu/users/wt2358/projects/allm-dgsc
exec 9>>outputs/.direction2-suite.lock
flock -n 9
export JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=.95
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/direction2-prefix-$SLURM_JOB_ID"
exec /insomnia001/depts/edu/users/wt2358/envs/allm-direction2/bin/python -B -u "$1/workflow.py" run
