#!/bin/bash
#SBATCH --job-name=direction2-viability
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --qos=burst
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --no-requeue
#SBATCH --dependency=singleton
set -euo pipefail
cd /insomnia001/depts/edu/users/wt2358/projects/allm-dgsc
exec 9>outputs/.direction2-suite.lock
flock -n 9
export JAX_PLATFORMS=cuda,cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=.95
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/direction2-viability-${SLURM_JOB_ID}"
D2_PY=/insomnia001/depts/edu/users/wt2358/envs/allm-direction2/bin/python
D2_TIME=$("$D2_PY" -c 'import datetime,json,time; print(int(datetime.datetime.fromisoformat(json.load(open("configs/direction2_viability.json"))["gpu_deadline"]).timestamp()-time.time())-45)')
(( D2_TIME > 0 ))
D2_JOB="$2/job-${SLURM_JOB_ID}"
mkdir "$D2_JOB"
cp "$0" "$D2_JOB/launch.sbatch"
scontrol show job -o "$SLURM_JOB_ID" > "$D2_JOB/allocation.txt"
if [[ "$1" == device ]]; then
    cp exp_code/positional_intervention/viability_device.py "$D2_JOB/device_source.py"
    cp configs/direction2_viability.json "$D2_JOB/design.json"
    exec timeout --kill-after=25s "${D2_TIME}s" "$D2_PY" -u -m exp_code.positional_intervention.viability_device --devices "$3" --output "$D2_JOB/loading"
fi
exec timeout --kill-after=25s "${D2_TIME}s" "$D2_PY" -u -m exp_code.positional_intervention.run_viability --action "$1" --study "$2" --devices "$3"
