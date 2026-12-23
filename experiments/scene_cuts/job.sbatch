#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00

set -euo pipefail
module load python/3.12.1
cd "$PROJECT_DIR/experiments/scene_cuts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$CUT_OUT/matplotlib"
case "$1" in
    scan)
        "$CUT_ENV/bin/python" -u run.py "$CUT_OUT" --limit "$CUT_LIMIT" \
            --shards "$CUT_SHARDS" --shard "$SLURM_ARRAY_TASK_ID"
        ;;
    report)
        "$CUT_ENV/bin/python" -u summarize.py "$CUT_OUT"
        ;;
    *) exit 2 ;;
esac
