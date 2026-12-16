#!/bin/bash
#
#SBATCH --job-name=train_400
#SBATCH --partition=owners,henderj,gpu
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=32G
#SBATCH --gpus=1
#SBATCH --array=0-399
#SBATCH --constraint="GPU_SKU:A100_SXM4|GPU_SKU:A100_PCIE|GPU_SKU:H100_SXM5"
#SBATCH --output=/oak/stanford/groups/henderj/sean777/ensemble_speech_bci/logs/job_%j.out
#SBATCH --error=/oak/stanford/groups/henderj/sean777/ensemble_speech_bci/logs/job_%j.err

set -e

SEEDS=100
ARGS_DIR=/oak/stanford/groups/henderj/sean777/ensemble_speech_bci/analysis/fig4/args/rnn
ARGS_FILES=(
    "$ARGS_DIR/t12_all.yaml"
    "$ARGS_DIR/t12.yaml"
    "$ARGS_DIR/t15.yaml"
    "$ARGS_DIR/t16.yaml"
)

TASK_ID=$SLURM_ARRAY_TASK_ID

seed=$(( (TASK_ID % SEEDS) + 1 ))
args_index=$(( TASK_ID / SEEDS ))
args_file=${ARGS_FILES[$args_index]}

echo "Running seed=$seed args=$args_file"

ml python/3.9.0 nccl/2.23.4 cuda/12.6.1 cudnn/9.4.0 gcc/10.1.0
source /home/users/sean777/venvs/neuralDecoder_env/bin/activate

# Run training
python -m train.train_batch \
    --args "$args_file" \
    --seed "$seed"

# Run finetuning only for t12_all
if [[ "$args_file" == "$ARGS_DIR/t12_all.yaml" ]]; then
    echo "Finetuning seed=$seed args=$args_file"

    python -m train.train_batch \
        --args "$ARGS_DIR/t12_ft.yaml" \
        --seed "$seed" \
        --finetune
fi