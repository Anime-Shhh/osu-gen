#!/bin/bash
# Vocals-vs-beat study, CPU steps, run in order. Usage: sbatch tracking_cpu.sbatch STEP [STEP ...]
#   genres     osu! API search pass -> osu_api/genres.json (~15 min at 50/min)
#   sets       held-out genre eval sets + the analysis selection
#   analyse    per-chart measurements (systems from $TRACK_SYSTEMS, "SET:SYSTEM ...")
#   report     evals/tracking/report.md
#SBATCH --job-name=v3-trackcpu
#SBATCH --partition=main
#SBATCH --account=general
#SBATCH --exclude=gpuk[001-018],halk[0001-0159]
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/asj102/osu_project/logs/v3-trackcpu-%j.log
set -euo pipefail
source "$SLURM_SUBMIT_DIR/scripts/amarel/v3/common.sh"
export PYTHONPATH="$OSU_PROJECT_ROOT/pylibs-demucs${PYTHONPATH:+:$PYTHONPATH}"
for step in "$@"; do
  case "$step" in
    genres)  python -m src.v3.data.osu_api genres "$V3_DATA_ROOT" ;;
    sets)    python -m src.v3.eval.tracking_dataset make-sets --n "${TRACK_SET_N:-60}"
             python -m src.v3.eval.tracking_dataset select --per-genre "${TRACK_PER_GENRE:-150}" \
               --eval-sets "${TRACK_EVAL_SETS:-val300,genre_hiphop,genre_anime,genre_pop,genre_rock,genre_electronic}" ;;
    analyse) python -m src.v3.eval.tracking_dataset analyse --systems ${TRACK_SYSTEMS:-} ;;
    report)  OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK" \
               python -m src.v3.eval.tracking_dataset report > /dev/null
             echo "report: $V3_DATA_ROOT/evals/tracking/report.md" ;;
    *) echo "unknown step $step"; exit 2 ;;
  esac
done
