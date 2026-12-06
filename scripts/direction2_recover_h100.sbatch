#!/bin/bash
#SBATCH --job-name=direction2-recovery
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
#SBATCH --output=/insomnia001/depts/edu/users/wt2358/projects/allm-dgsc/outputs/direction2-recovery-h100-%j.out
#SBATCH --error=/insomnia001/depts/edu/users/wt2358/projects/allm-dgsc/outputs/direction2-recovery-h100-%j.err
set -euo pipefail
cd /insomnia001/depts/edu/users/wt2358/projects/allm-dgsc
exec 9>outputs/.direction2-suite.lock
flock -n 9 || { echo 'Another Direction 2 workflow holds the execution lock'; exit 1; }
export JAX_PLATFORMS=cuda,cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=.95
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/direction2-matplotlib-${SLURM_JOB_ID}"
/insomnia001/depts/edu/users/wt2358/envs/allm-direction2/bin/python -u \
  -m exp_code.positional_intervention.hardware_recovery \
  --prior outputs/direction2-r6000-14034065/batch \
  --policy configs/direction2_h100_recovery.json \
  --output "outputs/direction2-recovery-h100-${SLURM_JOB_ID}"
