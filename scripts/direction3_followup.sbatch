#!/bin/bash
#SBATCH --job-name=d3-followup-repeat
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --qos=burst
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=72G
#SBATCH --time=14-00:00:00
#SBATCH --dependency=singleton
#SBATCH --no-requeue
set -euo pipefail

study=$(realpath "${1:?provide the fresh study directory}")
python=${2:?provide the absolute Python executable}
checkpoint=${3:?provide the checkpoint directory}
cd "$study/source"
export PYTHONPATH="$PWD:$PWD/dg"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=.95
export MALLOC_ARENA_MAX=2 OMP_NUM_THREADS=4
export JAX_COMPILATION_CACHE_DIR="$study/jax-cache"
flags=(--checkpoint "$checkpoint" --study "$study")
stage=preflight
record() {
  printf '{"job_id":"%s","stage":"%s","exit_code":%s,"utc":"%s"}\n' \
    "$SLURM_JOB_ID" "$stage" "$1" "$(date -u +%FT%TZ)" > "$study/status.json.tmp"
  mv "$study/status.json.tmp" "$study/status.json"
}
trap 'record "$?"' EXIT
record null
"$python" -B -u "$study/direction3_followup.py" prepare "${flags[@]}"
stage=collection
record null
"$python" -B -u -m exp_code.dynamic_revision.run --batch --model-shards 1 \
  --plan "$study/effective-plan.json" --checkpoint "$checkpoint" --output "$study/run"
stage=audit
record null
"$python" -B -u "$study/direction3_followup.py" audit "${flags[@]}"
stage=complete
