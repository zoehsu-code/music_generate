#!/bin/bash
# Submit from the Lighthouse login node. Workers have no network requirements.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PROJECT_DIR="$PWD"
exp=experiments/scene_cuts
mode=${1:-pilot}
case "$mode" in
    pilot) limit=50; shards=1 ;;
    full)  limit=0;  shards=64 ;;
    *) echo "Usage: bash $exp/submit.sh [pilot|full] [run-id]" >&2; exit 2 ;;
esac
id=${2:-$(date +%Y%m%d_%H%M%S)}
[[ "$id" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
module load python/3.12.1
export CUT_ROOT="${CUT_ROOT:-/scratch/aimusic_project_root/xvming/OSSL_Event_Alignment}"
export OSSL_ROOT="${OSSL_ROOT:-$CUT_ROOT/data/OSSL-v2}"
export VIDEO_ROOT="${VIDEO_ROOT:-$CUT_ROOT/event_curves}"
export MUSIC_RESULT_ROOT="${MUSIC_RESULT_ROOT:-$CUT_ROOT/music_event_curves/msd_l7_wav_run01}"
export CUT_ENV="${CUT_ENV:-$CUT_ROOT/envs/scene-cuts-py312-v1}"
export CUT_OUT="$CUT_ROOT/analysis/scene_cuts/${mode}_$id"
export CUT_SHARDS="$shards" CUT_LIMIT="$limit"
for path in "$OSSL_ROOT/splits/train.txt" "$OSSL_ROOT/train/video" "$VIDEO_ROOT/train" \
            "$MUSIC_RESULT_ROOT/train" musicfm-28176562-failures.json; do
    [[ -r "$path" ]] || { echo "Missing input: $path" >&2; exit 1; }
done
mkdir -p "$CUT_OUT/logs"
if [[ ! -x "$CUT_ENV/bin/python" ]]; then
    python3 -m venv "$CUT_ENV"
fi
python_bin="$CUT_ENV/bin/python"
"$python_bin" -m pip install --disable-pip-version-check -q -r "$exp/requirements.txt"
"$python_bin" -c 'import cv2, scenedetect, matplotlib'
"$python_bin" -m unittest discover -v -s "$exp"
"$python_bin" -m pip freeze > "$CUT_OUT/packages.txt"
git rev-parse HEAD > "$CUT_OUT/git_revision.txt"
opts=(--account=aimusic_project --partition=aimusic_project --export=ALL --parsable
      --output="$CUT_OUT/logs/%x-%A_%a.log")
echo "Output: $CUT_OUT"
echo "Resume after all jobs stop: bash $exp/submit.sh $mode $id"
array=$(sbatch "${opts[@]}" --job-name=cut-scan --array="0-$((shards-1))%8" "$exp/job.sbatch" scan)
array=${array%%;*}
echo "Scan job: $array"
report=$(sbatch "${opts[@]}" --job-name=cut-report --dependency="afterok:$array" \
    --kill-on-invalid-dep=yes "$exp/job.sbatch" report)
echo "Summary job: $report"
