#!/bin/bash
#SBATCH --job-name=direction2-constructs
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --qos=burst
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
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/direction2-constructs-${SLURM_JOB_ID}"
d2_python=/insomnia001/depts/edu/users/wt2358/envs/allm-direction2/bin/python
study=$1
n_devices=$2
run="$study/job-$SLURM_JOB_ID"
mkdir "$run"
cp "$0" "$run/launch.sbatch"
scontrol show job -o "$SLURM_JOB_ID" > "$run/allocation.txt"
for worker in 1 2; do
    left=$("$d2_python" -c 'from datetime import datetime;import json,sys,time;print(int(datetime.fromisoformat(json.load(open(sys.argv[1]))["gpu_deadline"]).timestamp()-time.time())-15)' "$study/design.json")
    (( left > 0 ))
    timeout --kill-after=10s "${left}s" "$d2_python" -u -m scripts.direction2_constructs_worker --study "$study" --run "$run" --worker "$worker" --devices "$n_devices"
done
