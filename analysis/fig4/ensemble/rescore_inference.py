import sys
import os
sys.path.insert(0, os.path.abspath("../.."))
import argparse 
import yaml
import logging 
import torch 
import pickle
import time 
from tqdm import tqdm 
from omegaconf import OmegaConf
from typing import Optional, Sequence, Tuple, Union, Dict

from models.rnn import *
from inference.rescoring import * 

parser = argparse.ArgumentParser(description="")
parser.add_argument("--save_dir", type=str, help="Path to args yaml file")
parser.add_argument("--participant", type=str, help="Participant ID")
parser.add_argument("--split", type=str, help="Participant ID")
parser.add_argument("--start", type=int, default=1, help="Participant ID")
parser.add_argument("--end", type=int, default=100, help="Participant ID")
args = parser.parse_args()

def list2txt(list_to_save, save_path): 
    with open(save_path, "w") as f: 
        for i, line in enumerate(list_to_save): 
            if i == len(list_to_save) - 1: 
                f.write(line)
            else: 
                f.write(line + "\n")

def txt2list(file_path): 
    if not file_path.endswith('.txt'): 
        raise ValueError 

    with open(file_path, 'r') as file:
        lines = [line.strip() for line in file.readlines()]
    if lines[-1] == '': 
        lines = lines[:-1]

    return lines 

acoustic_scales = {
    "t12": 0.5, 
    "t15": 0.325,
    "t16": 0.25,
    "t12_all": 0.5, 
}
blank_penalties = {
    "t12": 7.0, 
    "t15": 90.0,
    "t16": 6.0,
    "t12_all": 7.0
}
alphas = {
    "t12": 0.5,
    "t15": 0.5,
    "t16": 0.7,
    "t12_all": 0.5, 
}

model, tokenizer = build_opt(
    model_name='facebook/opt-6.7b', 
    cache_dir="/scratch/users/sean777/huggingface", 
    device='cuda', 
    load_in_8bit=False
)

import pickle 

for split in [args.split]: #, 'test']: 
    for seed in range(int(args.start), int(args.end) + 1):
        print(f"Starting rescoring for seed {seed}, split {split}")
        try:
            os.makedirs(f"{args.save_dir}/{split}/rescore", exist_ok=True)
            os.makedirs(f"{args.save_dir}/{split}/transcriptions", exist_ok=True)

            with open(f"{args.save_dir}/{split}/ngram/seed_{seed}.pkl", "rb") as f: 
                nbest_predictions = pickle.load(f)

            print(f"Successfully read {args.save_dir}/{split}/ngram/seed_{seed}.pkl")
            baseline_predictions, nbest_scores, baseline_confidences = rescore_with_llm(
                nbest_predictions, 
                model,
                tokenizer, 
                acoustic_scale=acoustic_scales[args.participant],
                alpha=alphas[args.participant],
                length_penalty=0.0,
                current_context_str=None,
                return_confidence=True,
                device='cuda'
            )

            with open(f"{args.save_dir}/{split}/rescore/seed_{seed}.pkl", "wb") as f:
                pickle.dump([nbest_scores, baseline_confidences], f)

            list2txt(
                baseline_predictions, 
                f"{args.save_dir}/{split}/transcriptions/seed_{seed}.txt"
            )
            print(f"Saved output to {args.save_dir}/{split}/transcriptions/seed_{seed}.txt")
        except: 
            continue 