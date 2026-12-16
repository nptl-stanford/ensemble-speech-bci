#!/bin/bash
#SBATCH --job-name=merger_inf
#SBATCH --partition=henderj,owners,gpu
#SBATCH --time=1:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=32G
#SBATCH --gpus=1
#SBATCH --array=1-20
#SBATCH --constraint="GPU_MEM:80GB|GPU_MEM:141GB"
#SBATCH --output=/oak/stanford/groups/henderj/sean777/ensemble_speech_bci/logs/%x_%A_%a.out
#SBATCH --error=/oak/stanford/groups/henderj/sean777/ensemble_speech_bci/logs/%x_%A_%a.err

set -euo pipefail

ROOT="/oak/stanford/groups/henderj/sean777/ensemble_speech_bci/"

cd "$ROOT"

DATASETS=(
  "t12_rnn"
  "t15_rnn"
  "t16_rnn"
  "t12_all_rnn_ft"
)

TASK_ID="$SLURM_ARRAY_TASK_ID"
dataset_idx=$(( (TASK_ID - 1) / 5 ))
seed=$(( (TASK_ID - 1) % 5 + 1 ))
dataset="${DATASETS[$dataset_idx]}"

MODEL_BASE="$ROOT/analysis/fig4/trained_models/${dataset}_merger/seed_${seed}"
MODEL_DIR="$(ls -d "$MODEL_BASE"/checkpoint-* 2>/dev/null | sort -V | tail -n 1 || true)"
SAVE_DIR="$ROOT/analysis/fig4/outputs/${dataset}"

echo "dataset=$dataset task=$TASK_ID seed=$seed model=$MODEL_DIR"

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
    export ENS_ROOT=/oak/stanford/groups/henderj/sean777/ensemble_speech_bci
    export ENS_ENV_ROOT=/oak/stanford/groups/henderj/sean777/b2txt_v2/llm_ft_env
    export PYTHONPATH=\$ENS_ENV_ROOT
    cd \"$ROOT\"
    python -m merger.merger_inference \
      --save_dir \"$SAVE_DIR\" \
      --model_dir \"$MODEL_DIR\" \
      --seed \"$seed\"
  "