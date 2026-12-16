#!/bin/bash
#
#SBATCH --job-name=n16v_tta
#SBATCH --partition=bigmem,owners
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=24G
#SBATCH --output=/oak/stanford/groups/henderj/sean777/ensemble_speech_bci/logs/job_%j.out
#SBATCH --error=/oak/stanford/groups/henderj/sean777/ensemble_speech_bci/logs/job_%j.err

ml python/3.9.0 nccl/2.23.4 cuda/12.6.1 cudnn/9.4.0 gcc/10.1.0
source /home/users/sean777/venvs/neuralDecoder_env/bin/activate

cd /oak/stanford/groups/henderj/sean777/ensemble_speech_bci

python -m analysis.fig4.ensemble.ngram_inference \
    --participant "t16" \
    --save_dir "/oak/stanford/groups/henderj/sean777/ensemble_speech_bci/analysis/fig4/outputs/t16_rnn_pseudoensemble/white_noise" \
    --split "val" \
    --start 1 \
    --end 51
