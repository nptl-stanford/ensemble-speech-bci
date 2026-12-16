import os 
import argparse
import sys 
sys.path.append("../..")
from shared_modules.io import write_json
from merger.finetune_helpers import generate_pseudoensemble_datapoints

parser = argparse.ArgumentParser(description="")
parser.add_argument("--prompt_file", type=str, default="/oak/stanford/groups/henderj/sean777/ensemble_speech_bci/merger/prompt.txt")
parser.add_argument("--ground_truth_dir", type=str) 
parser.add_argument("--load_dir", type=str)
parser.add_argument("--perturbation_load_dir", type=str)
args = parser.parse_args()

ground_truth_file = {
    "train": os.path.join(args.ground_truth_dir, "train_transcriptions.txt"),
    "val": os.path.join(args.ground_truth_dir, "val_transcriptions.txt"),
    "heldout_train": None,
    "test": None,
    "test_with_label": None
}

for seed in range(1, 6):
    for split in ["val", "test"]:
        datapoints = generate_pseudoensemble_datapoints(
            prompt_dir=args.prompt_file,
            baseline_dir=args.load_dir,
            perturbation_dir=args.perturbation_load_dir,
            split=split,
            baseline_seed=seed*10-9,
            n_perturbations=9,
            ground_truth_file=ground_truth_file[split],
        )
        write_json(
            datapoints, 
            os.path.join(args.perturbation_load_dir, "ensemble_json", f"{split}_seed_{seed}.jsonl")
        )
        print(f'Saved to {os.path.join(args.perturbation_load_dir, "ensemble_json", f"{split}_seed_{seed}.jsonl")}')