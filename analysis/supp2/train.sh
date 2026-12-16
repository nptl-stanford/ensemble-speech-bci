#!/bin/bash
#
#SBATCH --job-name=t
#SBATCH --partition=owners,henderj,gpu
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=32G
#SBATCH --gpus=1
#SBATCH --constraint="GPU_SKU:H100_SXM5"
#SBATCH --output=/oak/stanford/groups/henderj/sean777/ensemble_speech_bci/logs/job_%j.out
#SBATCH --error=/oak/stanford/groups/henderj/sean777/ensemble_speech_bci/logs/job_%j.err

set -euo pipefail

# Run training
ml python/3.9.0 nccl/2.23.4 cuda/12.6.1 cudnn/9.4.0 gcc/10.1.0
source /home/users/sean777/venvs/neuralDecoder_env/bin/activate

python -m train.train_batch \
    --args /oak/stanford/groups/henderj/sean777/ensemble_speech_bci/analysis/supp2/args/t12_all_only_left.yaml \
    --seed 1

python -m train.train_batch \
    --args /oak/stanford/groups/henderj/sean777/ensemble_speech_bci/analysis/supp2/args/t12_all.yaml \
    --seed 1

python -m train.train_batch \
    --args /oak/stanford/groups/henderj/sean777/ensemble_speech_bci/analysis/supp2/args/t12_all_only_right.yaml \
    --seed 1

python /oak/stanford/groups/henderj/sean777/ensemble_speech_bci_paper/analysis/fig4/ensemble/phoneme_inference.py \
    --model_dir /oak/stanford/groups/henderj/sean777/ensemble_speech_bci/analysis/supp2/trained_models/t12_only_left_rnn \
    --data_dir /oak/stanford/groups/henderj/sean777/ensemble_speech_bci/data/t12_left_only \
    --save_dir /oak/stanford/groups/henderj/sean777/ensemble_speech_bci/analysis/supp2/outputs/t12_only_left_rnn \
    --start 1 --end 2
python /oak/stanford/groups/henderj/sean777/ensemble_speech_bci_paper/analysis/fig4/ensemble/phoneme_inference.py \
    --model_dir /oak/stanford/groups/henderj/sean777/ensemble_speech_bci/analysis/supp2/trained_models/t12_all_rnn \
    --data_dir /oak/stanford/groups/henderj/sean777/ensemble_speech_bci/data/t12 \
    --save_dir /oak/stanford/groups/henderj/sean777/ensemble_speech_bci/analysis/supp2/outputs/t12_all_rnn \
    --start 1 --end 2
python /oak/stanford/groups/henderj/sean777/ensemble_speech_bci_paper/analysis/fig4/ensemble/phoneme_inference.py \
    --model_dir /oak/stanford/groups/henderj/sean777/ensemble_speech_bci/analysis/supp2/trained_models/t12_only_right_rnn \
    --data_dir /oak/stanford/groups/henderj/sean777/ensemble_speech_bci/data/t12_right_only \
    --save_dir /oak/stanford/groups/henderj/sean777/ensemble_speech_bci/analysis/supp2/outputs/t12_only_right_rnn \
    --start 1 --end 2