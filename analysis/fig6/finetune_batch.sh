#!/bin/bash
#SBATCH --job-name=sweep
#SBATCH --partition=owners,henderj,gpu
#SBATCH --time=6:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=32G
#SBATCH --gpus=1
#SBATCH --array=0-69
#SBATCH --constraint="GPU_SKU:H100_SXM5"
#SBATCH --output=/oak/stanford/groups/henderj/sean777/ensemble_speech_bci/logs/%x_%A_%a.out
#SBATCH --error=/oak/stanford/groups/henderj/sean777/ensemble_speech_bci/logs/%x_%A_%a.err

set -euo pipefail

PARTICIPANT="t15_rnn"
ROOT="/oak/stanford/groups/henderj/sean777/ensemble_speech_bci"
cd "$ROOT"

TASK_ID="$SLURM_ARRAY_TASK_ID"

############################
# FIRST 20: how many base decoders
############################
if (( TASK_ID < 20 )); then
  SWEEP_TYPE="decoders"
  N_LIST=(2 5 8 20)
  SEED_MIN=1
  SEED_MAX=5

  SEED_COUNT=5
  n_idx=$(( TASK_ID / SEED_COUNT ))
  seed=$(( SEED_MIN + (TASK_ID % SEED_COUNT) ))
  n="${N_LIST[$n_idx]}"

############################
# NEXT 50: how much data
############################
else
  SWEEP_TYPE="datapoints"
  # Extend to 800 only for t15
  if [[ "$PARTICIPANT" == "t15_rnn" ]]; then
    N_LIST=(20 50 100 200 440 800)
  else
    N_LIST=(20 50 100 200 440)
  fi
  SEED_MIN=1
  SEED_MAX=10

  OFFSET=$(( TASK_ID - 20 ))
  SEED_COUNT=10
  n_idx=$(( OFFSET / SEED_COUNT ))
  seed=$(( SEED_MIN + (OFFSET % SEED_COUNT) ))
  n="${N_LIST[$n_idx]}"
fi

ARGS_PATH="$ROOT/analysis/fig6/args/${PARTICIPANT}/${SWEEP_TYPE}_${n}.yaml"

echo "task=$TASK_ID sweep=$SWEEP_TYPE participant=$PARTICIPANT n=$n seed=$seed"
echo "args=$ARGS_PATH"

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
    python -m merger.finetune_main \
      --args \"$ARGS_PATH\" \
      --seed \"$seed\" 
  "