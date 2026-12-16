import sys 
import os
import argparse 
from omegaconf import OmegaConf
from unsloth import FastLanguageModel
import torch
from trl import SFTConfig, SFTTrainer
from datasets import load_dataset
from unsloth.chat_templates import train_on_responses_only
from transformers import AutoTokenizer
sys.path.append("..")
sys.path.append("../merger")
from merger.finetune_helpers import formatting_func, get_longest_sequence_len, response_markers

parser = argparse.ArgumentParser(description="")
parser.add_argument("--args", type=str)
parser.add_argument("--seed", type=str)
parser.add_argument("--context", type=int, default=2048)
parser.add_argument("--resume", action="store_true")
parser.add_argument("--model_family", choices=["qwen3", "llama3"], default="qwen3")
args = parser.parse_args()

if __name__ == "__main__": 
    model_args = OmegaConf.load(args.args)

    os.makedirs(model_args['save_dir'], exist_ok=True)

    print(f"Loading from {model_args['json_dir']}/val_seed_{args.seed}.jsonl")
    dataset = load_dataset("json", data_files={
        "train": f"{model_args['json_dir']}/val_seed_{args.seed}.jsonl", 
        "test": f"{model_args['json_dir']}/test_seed_{args.seed}.jsonl",
    }, num_proc=1)
    format_tokenizer = None
    if args.model_family == "llama3":
        format_tokenizer = AutoTokenizer.from_pretrained(
            model_args['model'], cache_dir=model_args['cache_dir']
        )
    dataset = dataset.map(
        formatting_func, batched=True,
        fn_kwargs={"tokenizer": format_tokenizer, "model_family": args.model_family},
    )
    dataset = dataset.remove_columns(["message"])

    max_len = get_longest_sequence_len(
        dataset["train"], 
        model_name=model_args['model'], 
        cache_dir=model_args['cache_dir']
    )
    context = max(int(args.context), int(max_len * 1.25))
    if args.context != context: 
        print(f"Detected training example of length {max_len} (> given context length of {args.context})")
        print(f"Resizing to {args.context} -> {context}")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = model_args['model'],
        max_seq_length = context,
        load_in_4bit = True,   
        load_in_8bit = False, 
        full_finetuning = False,
        cache_dir = model_args['cache_dir']
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r              = model_args['r'], 
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                          "gate_proj", "up_proj", "down_proj",],
        lora_alpha     = model_args['lora_alpha'],
        lora_dropout   = model_args['lora_dropout'],
        bias           = model_args['bias'], 
        use_gradient_checkpointing = "unsloth",
        random_state   = 3407,
        use_rslora     = False,  
        loftq_config   = None,
    )

    output_dir = os.path.join(model_args["save_dir"], f"seed_{args.seed}")
    print(f"Will save to {output_dir}")
    trainer = SFTTrainer(
        model          = model,
        tokenizer      = tokenizer,
        train_dataset  = dataset['train'],
        eval_dataset   = dataset["test"],
        max_seq_length = context,
        args=SFTConfig(
            dataset_text_field="text",
            per_device_train_batch_size=model_args['batch_size'],
            gradient_accumulation_steps=model_args['gradient_accumulation_steps'],
            warmup_steps=model_args['warmup_steps'],
            num_train_epochs=model_args.get('num_train_epochs', 6),
            learning_rate=model_args['learning_rate'],
            logging_steps=1,
            optim="adamw_8bit",
            weight_decay=model_args['weight_decay'],
            lr_scheduler_type=model_args['lr_scheduler_type'],
            seed=3407,
            output_dir=output_dir,
            report_to="none",
            logging_strategy="epoch",
            save_safetensors=True,
            save_strategy=model_args.get('save_strategy', "epoch"),
            save_total_limit=100,
        ),
    )

    instruction_part, response_part = response_markers(args.model_family)
    trainer = train_on_responses_only(
        trainer,
        instruction_part=instruction_part,
        response_part=response_part,
    )

    if args.resume:
        print(f"Checkpoint will be overwritten in {output_dir}")
        print(f"Training from scratch")
        trainer.train()
        
    try: 
        print(f"Attempting to resume from checkpoint in {output_dir}")
        trainer.train(resume_from_checkpoint=True)
    except: 
        print(f"No checkpoint in {output_dir}")
        print(f"Training from scratch")
        trainer.train()
