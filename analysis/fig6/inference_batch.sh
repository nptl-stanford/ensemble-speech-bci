#!/bin/bash
#SBATCH --job-name=16iseries
#SBATCH --partition=henderj,owners
#SBATCH --time=3:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=32G
#SBATCH --gpus=1
#SBATCH --array=0-69
#SBATCH --constraint="GPU_MEM:80GB|GPU_MEM:141GB"
#SBATCH --output=/oak/stanford/groups/henderj/sean777/ensemble_speech_bci/logs/%x_%A_%a.out
#SBATCH --error=/oak/stanford/groups/henderj/sean777/ensemble_speech_bci/logs/%x_%A_%a.err

set -euo pipefail

PARTICIPANT="t16_rnn"
ROOT="/oak/stanford/groups/henderj/sean777/ensemble_speech_bci"
cd "$ROOT"

########################################

cd "$ROOT"

TASK_ID="$SLURM_ARRAY_TASK_ID"

############################
# FIRST 20: howmanymergers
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
# NEXT 50: howmuchdata
############################
else
  SWEEP_TYPE="datapoints"

  if [[ "$PARTICIPANT" == "t15_rnn" ]]; then
    N_LIST=(20 50 100 200 440 800)   # requires #SBATCH --array=0-79
  else
    N_LIST=(20 50 100 200 440)       # t16, t12_all
  fi

  SEED_MIN=1
  SEED_MAX=10

  OFFSET=$(( TASK_ID - 20 ))
  SEED_COUNT=10
  n_idx=$(( OFFSET / SEED_COUNT ))
  seed=$(( SEED_MIN + (OFFSET % SEED_COUNT) ))
  n="${N_LIST[$n_idx]}"
fi

echo "task=$TASK_ID sweep=$SWEEP_TYPE participant=$PARTICIPANT n=$n seed=$seed"


########################################
# Inference file path (CHANGES EVERY TIME)
########################################
if [[ "$SWEEP_TYPE" == "decoders" ]]; then
  INFERENCE_FILE="$ROOT/analysis/fig6/outputs/${PARTICIPANT}/decoders_${n}/ensemble_json"
else 
  INFERENCE_FILE="$ROOT/analysis/fig6/outputs/${PARTICIPANT}/datapoints_${n}/ensemble_json"
fi

if [[ ! -e "$INFERENCE_FILE" ]]; then
  echo "ERROR: inference_file path not found: $INFERENCE_FILE"
  exit 2
fi

########################################
# Model dir: pick latest checkpoint under trained_mergers
########################################
if [[ "$SWEEP_TYPE" == "datapoints" ]]; then
  MODEL_BASE="$ROOT/analysis/fig6/trained_models/${PARTICIPANT}/datapoints_${n}/seed_${seed}"
else
  MODEL_BASE="$ROOT/analysis/fig6/trained_models/${PARTICIPANT}/decoders_${n}/seed_${seed}"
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

########################################
# Save dir
########################################
if [[ "$SWEEP_TYPE" == "datapoints" ]]; then
  # SAVE_DIR="$ROOT/experiments/merger_analysis/outputs/${PARTICIPANT}/datapoints_${n}"
  SAVE_DIR="$ROOT/analysis/fig6/outputs/${PARTICIPANT}/datapoints_${n}"
else
  SAVE_DIR="$ROOT/analysis/fig6/outputs/${PARTICIPANT}/decoders_${n}"
fi

echo "inference_file=$INFERENCE_FILE"
echo "save_dir=$SAVE_DIR"
echo "model_dir=$MODEL_DIR"

########################################
# Run inside Singularity
########################################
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

