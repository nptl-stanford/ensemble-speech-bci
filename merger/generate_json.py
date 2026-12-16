import traceback
import sys 
from datasets import load_dataset
from merger.finetune_helpers import generate_datapoints
import os 
import argparse
from shared_modules.io import write_json

parser = argparse.ArgumentParser(description="")
parser.add_argument("--prompt_file", type=str, default="/oak/stanford/groups/henderj/sean777/ensemble_speech_bci/merger/prompt.txt")
parser.add_argument("--ground_truth_dir", type=str) 
parser.add_argument("--load_dir", type=str)
parser.add_argument("--n_models", type=int, default=10)
args = parser.parse_args()

ground_truth_file = {
    "train": os.path.join(args.ground_truth_dir, "train_transcriptions.txt"),
    "val": os.path.join(args.ground_truth_dir, "val_transcriptions.txt"),
    "heldout_train": None,
    "test": None,
    "test_with_label": None
}

for seed in range(0, 5): 
    for split in ["val", "test"]:
        datapoints = generate_datapoints(
            args.prompt_file, 
            load_dir=args.load_dir, 
            split=split, 
            seed_start=seed*args.n_models+1, 
            seed_end=(seed+1)*args.n_models+1, 
            ground_truth_file=ground_truth_file[split],
        )
        write_json(
            datapoints, 
            os.path.join(args.load_dir, "ensemble_json", f"{split}_seed_{seed+1}.jsonl")
        )
        print(f'Saved to {os.path.join(args.load_dir, "ensemble_json", f"{split}_seed_{seed+1}.jsonl")}')