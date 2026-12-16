#!/bin/bash
#
#SBATCH --job-name=n12all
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
    --participant "t12" \
    --save_dir "/oak/stanford/groups/henderj/sean777/ensemble_speech_bci/analysis/supp2/outputs/t12_all_rnn" \
    --split "val" \
    --start 1 \
    --end 2
python -m analysis.fig4.ensemble.ngram_inference \
    --participant "t12" \
    --save_dir "/oak/stanford/groups/henderj/sean777/ensemble_speech_bci/analysis/supp2/outputs/t12_all_rnn" \
    --split "test" \
    --start 1 \
    --end 2

python -m analysis.fig4.ensemble.ngram_inference \
    --participant "t12" \
    --save_dir "/oak/stanford/groups/henderj/sean777/ensemble_speech_bci/analysis/supp2/outputs/t12_only_right_rnn" \
    --split "val" \
    --start 1 \
    --end 2
python -m analysis.fig4.ensemble.ngram_inference \
    --participant "t12" \
    --save_dir "/oak/stanford/groups/henderj/sean777/ensemble_speech_bci/analysis/supp2/outputs/t12_only_right_rnn" \
    --split "test" \
    --start 1 \
    --end 2

python -m analysis.fig4.ensemble.ngram_inference \
    --participant "t12" \
    --save_dir "/oak/stanford/groups/henderj/sean777/ensemble_speech_bci/analysis/supp2/outputs/t12_only_left_rnn" \
    --split "val" \
    --start 1 \
    --end 2
python -m analysis.fig4.ensemble.ngram_inference \
    --participant "t12" \
    --save_dir "/oak/stanford/groups/henderj/sean777/ensemble_speech_bci/analysis/supp2/outputs/t12_only_left_rnn" \
    --split "test" \
    --start 1 \
    --end 2