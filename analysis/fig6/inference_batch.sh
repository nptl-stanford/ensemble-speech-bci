#!/bin/bash
#SBATCH --job-name=fig6_inference
#SBATCH --partition=henderj,owners
#SBATCH --time=3:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=32G
#SBATCH --gpus=1
#SBATCH --array=0-88
#SBATCH --constraint="GPU_MEM:80GB|GPU_MEM:141GB"
#SBATCH --output=/oak/stanford/groups/henderj/sean777/ensemble_speech_bci/logs/%x_%A_%a.out
#SBATCH --error=/oak/stanford/groups/henderj/sean777/ensemble_speech_bci/logs/%x_%A_%a.err

set -euo pipefail

# Submit from the repository root or analysis/fig6.
# T15 uses 0-88. For other datasets, pass --array=0-78 and the dataset name.
FIG6="${SLURM_SUBMIT_DIR:-$PWD}"
if [[ -d "$FIG6/analysis/fig6" ]]; then FIG6="$FIG6/analysis/fig6"; fi
source "$FIG6/sweep.sh"

ROOT="/oak/stanford/groups/henderj/sean777/ensemble_speech_bci"
SAVE_DIR="$ROOT/analysis/fig6/outputs/$PARTICIPANT/$sweep"
INFERENCE_FILE="$SAVE_DIR/ensemble_json/test_seed_${seed}.jsonl"
MODEL_BASE="$ROOT/analysis/fig6/trained_models/$PARTICIPANT/$sweep/seed_${seed}"

if [[ ! -f "$INFERENCE_FILE" ]]; then
  echo "ERROR: missing test inputs: $INFERENCE_FILE" >&2
  exit 2
fi

if [[ ! -d "$MODEL_BASE" ]]; then
  echo "ERROR: model base dir not found: $MODEL_BASE"
  exit 2
fi

MODEL_DIR="$(ls -d "$MODEL_BASE"/checkpoint-* 2>/dev/null | sort -V | tail -n 1 || true)"
if [[ -z "$MODEL_DIR" ]]; then
  echo "ERROR: no checkpoint-* found under: $MODEL_BASE"
  exit 2
fi

echo "inference_file=$INFERENCE_FILE"
echo "save_dir=$SAVE_DIR"
echo "model_dir=$MODEL_DIR"

cd "$ROOT"
singularity exec --nv --cleanenv --no-home \
  -B /oak/stanford/groups/henderj/sean777:/oak/stanford/groups/henderj/sean777 \
  /oak/stanford/groups/henderj/sean777/b2txt_v2/playground \
  bash --noprofile --norc -c "
    set -euo pipefail
    export PYTHONNOUSERSITE=1
    unset PYTHONPATH
    source /oak/stanford/groups/henderj/sean777/b2txt_v2/llm_ft_env/bin/activate
    export HF_HOME=/scratch/users/sean777/cache/b2l/huggingface
    export HF_HUB_CACHE=/scratch/users/sean777/cache/b2l/huggingface/hub
    export HF_ASSETS_CACHE=/scratch/users/sean777/cache/b2l/huggingface/assets
    export HF_DATASETS_CACHE=/scratch/users/sean777/cache/b2l/huggingface/datasets
    export HF_DATASETS_CACHE=/scratch/users/sean777/cache/b2l/huggingface/datasets
    export ENS_ROOT=/oak/stanford/groups/henderj/sean777/ensemble_speech_bci
    export ENS_ENV_ROOT=/oak/stanford/groups/henderj/sean777/b2txt_v2/llm_ft_env
    export PYTHONPATH=\$ENS_ENV_ROOT
    cd \"$ROOT\"
    python -m merger.merger_inference \
      --save_dir \"$SAVE_DIR\" \
      --model_dir \"$MODEL_DIR\" \
      --seed \"$seed\" 
  "
