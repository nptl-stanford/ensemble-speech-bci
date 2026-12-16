#!/bin/bash
#
#SBATCH --job-name=r16v_tta
#SBATCH --partition=henderj,owners,gpu
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=32G
#SBATCH --gpus=1
#SBATCH --constraint="GPU_SKU:H100_SXM5|GPU_SKU:A100_PCIE|GPU_SKU:A100_SXM4"
#SBATCH --output=/oak/stanford/groups/henderj/sean777/ensemble_speech_bci/logs/job_%j.out
#SBATCH --error=/oak/stanford/groups/henderj/sean777/ensemble_speech_bci/logs/job_%j.err

# Usage: sbatch --job-name=r15vtta rescore_inference.sh val
#        sbatch --job-name=r15ttta rescore_inference.sh test
set -e -o pipefail

ROOT=/oak/stanford/groups/henderj/sean777/ensemble_speech_bci

ml python/3.9.0 nccl/2.23.4 cuda/12.6.1 cudnn/9.4.0 gcc/10.1.0
source /home/users/sean777/venvs/neuralDecoder_env/bin/activate
cd "$ROOT"

python -m analysis.fig4.ensemble.rescore_inference \
    --participant "t16" \
    --save_dir "/oak/stanford/groups/henderj/sean777/ensemble_speech_bci/analysis/fig4/outputs/t16_rnn_pseudoensemble/white_noise" \
    --split "val" \
    --start 1 \
    --end 50

