#!/bin/bash
#SBATCH --job-name=direction2-paired-quote
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --qos=burst
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=72G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --dependency=singleton
set -euo pipefail
cd /insomnia001/depts/edu/users/wt2358/projects/allm-dgsc
exec 9>outputs/.direction2-suite.lock
flock -n 9 || { echo 'Another Direction 2 workflow holds the GPU suite lock'; exit 1; }
export JAX_PLATFORMS=cuda,cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=.95
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/direction2-paired-${SLURM_JOB_ID}"
D2_PY=/insomnia001/depts/edu/users/wt2358/envs/allm-direction2/bin/python
exec "$D2_PY" -u -m exp_code.positional_intervention.run_paired_quote run --study "${1:?Provide frozen study directory}"
