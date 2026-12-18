#!/bin/bash
# Vocals-vs-beat study end to end: genres -> genre eval sets + selection -> Demucs features (GPU array)
# and v3 maps for the genre sets (GPU) -> measurements -> report.
# Usage: submit_tracking.sh      env: TRACK_R / TRACK_G / TRACK_T = the runs to generate genre-set maps with
#        (default: the base runs), TRACK_SYSTEM (default v3-rel), TRACK_SHARDS (default 6)
set -euo pipefail
repo="$(cd "$(dirname "$0")/../../.." && pwd)"
snap="$("$repo/scripts/amarel/v3/snapshot.sh" tracking)"
cd "$snap"
RUNS=/scratch/$USER/osu_project/runs
R="${TRACK_R:-$RUNS/v3-rhythm-base}" G="${TRACK_G:-$RUNS/v3-placement-base}" T="${TRACK_T:-$RUNS/v3-timing-base}"
sys="${TRACK_SYSTEM:-v3-rel}" shards="${TRACK_SHARDS:-6}"
sets=$(sbatch --parsable scripts/amarel/v3/tracking_cpu.sbatch genres sets)
feat=$(sbatch --parsable --dependency="afterok:$sets" --array="0-$((shards - 1))" scripts/amarel/v3/tracking_features.sbatch "$shards")
gen=()
systems="val300:${TRACK_VAL_SYSTEM:-v3-full-tidy}"
for g in hiphop anime pop rock electronic; do
  gen+=("$(V3_EVAL_ARGS="--set genre_$g" sbatch --parsable --export=ALL --dependency="afterok:$sets" \
           --exclude="gpuk[001-018],halk[0001-0159],gpu029,gpu020" \
           scripts/amarel/v3/eval_generate.sbatch "$sys" "$R" "$G" "$T")")
  systems="$systems genre_$g:$sys"
done
dep="afterok:$feat"; for j in "${gen[@]}"; do dep="$dep:$j"; done
ana=$(TRACK_SYSTEMS="$systems" sbatch --parsable --export=ALL --dependency="$dep" scripts/amarel/v3/tracking_cpu.sbatch analyse report)
echo "snapshot=$snap sets=$sets features=$feat generate=${gen[*]} analyse=$ana"
