# Shared by finetune_batch.sh and inference_batch.sh.
# Use --array=0-88 for t15_rnn (default), --array=0-78 for the other datasets.
PARTICIPANT="${1:-t15_rnn}"
sizes=(20 50 100 200 440)
case "$PARTICIPANT" in
  t15_rnn) sizes+=(800) ;;
  t12_rnn|t12_all_rnn_ft|t16_rnn) ;;
  *) echo "Unknown Figure 6 dataset: $PARTICIPANT" >&2; exit 2 ;;
esac

task=$SLURM_ARRAY_TASK_ID
full_start=$((20 + 10 * ${#sizes[@]}))
if (( task < 20 )); then
  decoders=(2 5 8 20)
  sweep="decoders_${decoders[task / 5]}"
  seed=$((task % 5 + 1))
elif (( task < full_start )); then
  sweep="datapoints_${sizes[(task - 20) / 10]}"
  seed=$((task % 10 + 1))
elif (( task < full_start + 9 )); then
  # Figure 4 supplies the first full-data run.
  sweep=datapoints_all
  seed=$((task - full_start + 2))
else
  echo "Task $task is out of range for $PARTICIPANT" >&2
  exit 2
fi
echo "task=$task participant=$PARTICIPANT sweep=$sweep seed=$seed"
