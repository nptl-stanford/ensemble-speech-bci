#!/bin/bash
#SBATCH --job-name=merger_ft
#SBATCH --partition=owners,gpu,henderj
#SBATCH --time=6:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=32G
#SBATCH --gpus=1
#SBATCH --array=1-20
#SBATCH --constraint="GPU_SKU:H100_SXM5"
#SBATCH --output=/oak/stanford/groups/henderj/sean777/ensemble_speech_bci/logs/%x_%A_%a.out
#SBATCH --error=/oak/stanford/groups/henderj/sean777/ensemble_speech_bci/logs/%x_%A_%a.err

set -euo pipefail

ROOT="/oak/stanford/groups/henderj/sean777/ensemble_speech_bci/"

DATASETS=(
  "t12_competition_rnn"
  "t15_competition_rnn"
  "t16_rnn"
  "t12_ft_rnn"
)

TASK_ID="$SLURM_ARRAY_TASK_ID"
dataset_idx=$(( (TASK_ID - 1) / 5 ))
seed=$(( (TASK_ID - 1) % 5 + 1 ))

ARGS_PATH="$ROOT/analysis/fig4/args/merger/${DATASETS[$dataset_idx]}.yaml"

echo "args=$ARGS_PATH task=$TASK_ID seed=$seed"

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
    export ENS_ROOT=/oak/stanford/groups/henderj/sean777/ensemble_speech_bci
    export ENS_ENV_ROOT=/oak/stanford/groups/henderj/sean777/b2txt_v2/llm_ft_env
    export PYTHONPATH=\$ENS_ENV_ROOT
    cd \"$ROOT\"
    python -m merger.finetune_main \
      --args \"$ARGS_PATH\" \
      --seed \"$seed\"
  "