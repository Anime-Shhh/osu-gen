#!/bin/bash
# Vocals-vs-beat study, GPU step: Demucs stems -> per-stem onset features for every selected song.
# Resumable per song (one .npz each). Usage: sbatch --array=0-5 tracking_features.sbatch 6
#SBATCH --job-name=v3-trackfeat
#SBATCH --partition=gpu
#SBATCH --account=general
#SBATCH --exclude=gpuk[001-018],halk[0001-0159],gpu029,gpu020
#SBATCH --gres=gpu:1
#SBATCH --constraint=adalovelace|ampere
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/asj102/osu_project/logs/v3-trackfeat-%A_%a.log
set -euo pipefail
source "$SLURM_SUBMIT_DIR/scripts/amarel/v3/common.sh"
export PYTHONPATH="$OSU_PROJECT_ROOT/pylibs-demucs${PYTHONPATH:+:$PYTHONPATH}" TORCH_HOME="$OSU_PROJECT_ROOT/torch-home"
python -m src.v3.eval.tracking_dataset features --shards "${1:?shards}"
