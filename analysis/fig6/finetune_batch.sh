#!/bin/bash
#SBATCH --job-name=sweep
#SBATCH --partition=owners,henderj,gpu
#SBATCH --time=6:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=32G
#SBATCH --gpus=1
#SBATCH --array=0-88
#SBATCH --constraint="GPU_SKU:H100_SXM5"
#SBATCH --output=/oak/stanford/groups/henderj/sean777/ensemble_speech_bci/logs/%x_%A_%a.out
#SBATCH --error=/oak/stanford/groups/henderj/sean777/ensemble_speech_bci/logs/%x_%A_%a.err

set -euo pipefail

# Submit from the repository root or analysis/fig6.
# T15 uses 0-88. For other datasets, pass --array=0-78 and the dataset name.
FIG6="${SLURM_SUBMIT_DIR:-$PWD}"
if [[ -d "$FIG6/analysis/fig6" ]]; then FIG6="$FIG6/analysis/fig6"; fi
source "$FIG6/sweep.sh"

ROOT="/oak/stanford/groups/henderj/sean777/ensemble_speech_bci"
ARGS_PATH="$ROOT/analysis/fig6/args/$PARTICIPANT/$sweep.yaml"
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
