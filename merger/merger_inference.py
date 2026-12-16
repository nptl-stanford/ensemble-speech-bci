import os
import re
import sys 
import torch
import argparse
from unsloth import FastLanguageModel
from datasets import load_dataset
from transformers import AutoTokenizer
sys.path.append(".")
sys.path.append("..")
sys.path.append("../merger")
from merger.finetune_helpers import (
    MODEL_TAGS,
    build_inference_prompt,
    clean_transcription, 
    formatting_func, 
    get_longest_sequence_len,
    inference,
    inference_fast
)
from shared_modules.io import txt2list, list2csv, list2txt
from shared_modules.edit_distance import wer, is_degen

parser = argparse.ArgumentParser(description="")
parser.add_argument("--model_dir", type=str)
parser.add_argument("--seed", type=str)
parser.add_argument("--save_dir", type=str)
parser.add_argument("--ckpt", type=str, default="6")
parser.add_argument("--ground_truth", type=str, default=None)
parser.add_argument("--inference", type=str, default="full")
parser.add_argument("--context", type=int, default=2048)
parser.add_argument("--participant", type=str, default="")
parser.add_argument("--model_family", choices=["qwen3", "llama3"], default="qwen3")
parser.add_argument("--save_subdir", type=str, default="test/final")
args = parser.parse_args()

dataset = load_dataset(
    "json", 
    data_files={"test": f"{args.save_dir}/ensemble_json/test_seed_{args.seed}.jsonl"}, 
    num_proc=1
)
format_tokenizer = None
if args.model_family == "llama3":
    format_tokenizer = AutoTokenizer.from_pretrained(
        args.model_dir, cache_dir="/scratch/users/sean777/llms"
    )
dataset = dataset.map(
    formatting_func, batched=True,
    fn_kwargs={"tokenizer": format_tokenizer, "model_family": args.model_family},
)

# set context length
max_len = max(
    get_longest_sequence_len(
        dataset["test"], 
        model_name=args.model_dir, 
        cache_dir="/scratch/users/sean777/llms"
    ), 
    int(args.context)
)
training_args_path = os.path.join(args.model_dir, "training_args.bin")
training_args = torch.load(
    training_args_path,
    map_location="cpu",
    weights_only=False,
)
value = getattr(training_args, "max_length", None)
if value is not None:
    max_len = max(max_len, int(value))
value = getattr(training_args, "max_seq_length", None)
if value is not None:
    max_len = max(max_len, int(value))

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = args.model_dir,
    max_seq_length = int(max_len * 1.1),
    load_in_4bit = True,     # 4bit uses much less memory
    load_in_8bit = False,    # A bit more accurate, uses 2x memory
    full_finetuning = False, # We have full finetuning now!
    device_map = {"": 0},
    cache_dir = "/scratch/users/sean777/llms"
)

FastLanguageModel.for_inference(model) 

model.eval()

n = len(dataset['test'])

output = []; output_sequences = []; n_degen = 0
for i, prompt in enumerate(dataset['test']): 
    if args.model_family == "llama3":
        inference_prompt = build_inference_prompt(prompt['message'], tokenizer, args.model_family)
    else:
        output_key = "\n\n</think>\n\n"
        prompt_end = prompt['text'].find(output_key) + len(output_key)
        inference_prompt = prompt['text'][:prompt_end]
    
    if args.inference == "full":
        out = inference(model, tokenizer, inference_prompt, model_family=args.model_family)
    elif args.inference == "fast":
        out = inference_fast(model, tokenizer, inference_prompt, max_len, model_family=args.model_family)

    answer = clean_transcription(out["answer"])
    if is_degen(answer):
        answer = re.search(
            r"^Transcription 1: (.*)$",
            prompt["message"][1],
            re.MULTILINE
        ).group(1).strip()
        n_degen += 1
        print("Degenerate output detected. Falling back to baseline.")

    answer = clean_transcription(answer)
    output.append(out)
    output_sequences.append(answer)
    print(f"Trial #{i+1}/{n} : {answer}")

print(f"Degenerate outputs: {n_degen}/{n} ({100 * n_degen / n:.3f}%)")

model_tag = MODEL_TAGS[args.model_family]
list2txt(output_sequences, f"{args.save_dir}/{args.save_subdir}/seed_{args.seed}_{model_tag}_ckpt_{args.ckpt}.txt")
import pickle 
with open(f"{args.save_dir}/{args.save_subdir}/seed_{args.seed}_{model_tag}_ckpt_{args.ckpt}_all_stats.pkl", "wb") as f: 
    pickle.dump(output, f)
if args.participant == 't15':
    list2csv(output_sequences, f"{args.save_dir}/{args.save_subdir}/seed_{args.seed}_{model_tag}_ckpt_{args.ckpt}.csv")
