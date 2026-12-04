#!/bin/bash
#SBATCH --job-name=direction2-repro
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
# Output/error paths are supplied with sbatch for the new study directory.
set -uo pipefail
cd /insomnia001/depts/edu/users/wt2358/projects/allm-dgsc || exit 1
exec 9>outputs/.direction2-suite.lock
flock -n 9 || { echo 'Another Direction 2 workflow is active'; exit 1; }
D2_FREEZE=${1:?Provide the frozen study JSON}
D2_OUTPUT=${2:?Provide a new study output root}
D2_RUN="$D2_OUTPUT/job-${SLURM_JOB_ID}"
D2_ANALYSIS="$D2_OUTPUT/analysis-${SLURM_JOB_ID}"
D2_PY=/insomnia001/depts/edu/users/wt2358/envs/allm-direction2/bin/python
export JAX_PLATFORMS=cuda,cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=.95
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/direction2-repro-${SLURM_JOB_ID}"
D2_SIGNAL=none
trap 'D2_SIGNAL=TERM' TERM
trap 'D2_SIGNAL=INT' INT
"$D2_PY" -u -m exp_code.positional_intervention.run_reproducibility \
  --freeze "$D2_FREEZE" --output "$D2_RUN"
D2_COLLECTION_RC=$?
if [[ "$D2_SIGNAL" != none && "$D2_COLLECTION_RC" == 0 ]]; then D2_COLLECTION_RC=143; fi
env JAX_PLATFORMS=cpu "$D2_PY" -u -m exp_code.positional_intervention.report_reproducibility \
  --run "$D2_RUN" --freeze "$D2_FREEZE" --output "$D2_ANALYSIS" \
  --collection-exit-code "$D2_COLLECTION_RC" --signal "$D2_SIGNAL"
D2_REPORT_RC=$?
"$D2_PY" - "$D2_OUTPUT/batch-exit-${SLURM_JOB_ID}.json" "$D2_COLLECTION_RC" "$D2_REPORT_RC" "$D2_SIGNAL" <<'PY'
import datetime,json,os,sys
from pathlib import Path
path=Path(sys.argv[1]);path.write_text(json.dumps(dict(
    utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),job_id=os.environ['SLURM_JOB_ID'],
    collection_exit_code=int(sys.argv[2]),report_exit_code=int(sys.argv[3]),signal=sys.argv[4],
    note='Batch exit record; final scheduler state must be read from sacct.'),indent=2)+'\n')
PY
if [[ "$D2_COLLECTION_RC" != 0 ]]; then exit "$D2_COLLECTION_RC"; fi
exit "$D2_REPORT_RC"
