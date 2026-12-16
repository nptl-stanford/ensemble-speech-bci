#!/bin/bash
#
#SBATCH --job-name=r12v
#SBATCH --partition=henderj,owners,gpu
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=32G
#SBATCH --gpus=1
#SBATCH --constraint="GPU_SKU:H100_SXM5"
#SBATCH --output=/oak/stanford/groups/henderj/sean777/ensemble_speech_bci/logs/job_%j.out
#SBATCH --error=/oak/stanford/groups/henderj/sean777/ensemble_speech_bci/logs/job_%j.err

ml python/3.9.0 nccl/2.23.4 cuda/12.6.1 cudnn/9.4.0 gcc/10.1.0
source /home/users/sean777/venvs/neuralDecoder_env/bin/activate
cd /oak/stanford/groups/henderj/sean777/ensemble_speech_bci

python -m analysis.fig4.ensemble.rescore_inference \
    --participant "t12_all" \
    --save_dir "/oak/stanford/groups/henderj/sean777/ensemble_speech_bci/analysis/fig4/outputs/t12_all_rnn_ft_pseudoensemble/white_noise" \
    --split "val"
