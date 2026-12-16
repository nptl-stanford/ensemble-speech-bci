import sys 
import os
import torch 
import json 
import re
import numpy as np
sys.path.append("../..")
from shared_modules.io import list2txt, txt2list
import math
from transformers import AutoTokenizer
MODEL_TAGS = {"qwen3": "qwen3_32b", "llama3": "llama31_8b"}

def clean_transcription(transcription): 
    transcription = str(transcription).strip()
    transcription = re.sub(r'[^a-zA-Z\- \']', '', transcription)
    transcription = transcription.replace('--', '').lower()
    transcription = transcription.replace('\n', ' ')
    return transcription

def clean_phoneme(phoneme):
    return phoneme.rstrip().removesuffix(" |")

def generate_datapoints(prompt_dir, load_dir, split, seed_start, seed_end, ground_truth_file=None): 
    """
    Args:
        load_dir   : directory to load the transcriptions and phonemes 
        seed_start : seed number to start. inclusive.
        seed_end   : seed number to end, exclusive. 
    """
    system_prompt = txt2list(prompt_dir)[0] + "\n"
    n_models = seed_end - seed_start
    ground_truths = None 
    if ground_truth_file is not None: 
        ground_truths = [clean_transcription(t) for t in txt2list(ground_truth_file)]
    lens = []
    phonemes = []; transcriptions = []

    seeds = list(range(seed_start, seed_end))
    for i in seeds: 
        transcript = txt2list(f"{load_dir}/{split}/transcriptions/seed_{i}.txt")
        phoneme = [clean_phoneme(p) for p in txt2list(f"{load_dir}/{split}/phonemes/seed_{i}.txt")]
        phonemes.append(phoneme)
        transcriptions.append(transcript)
        lens.append(len(phoneme))
        lens.append(len(transcript))

    # check lengths 
    if len(np.unique(lens)) != 1: 
        print("Lens are different")
    assert len(np.unique(lens)) == 1  

    user_prompts = []
    for example_num in range(len(transcript)): 
        user_prompt = "" 
        for model_num in range(n_models): 
            user_prompt += f"Transcription {model_num+1}: " + transcriptions[model_num][example_num] + ".\n"
        for model_num in range(n_models): 
            user_prompt += f"Phoneme {model_num+1}: " + phonemes[model_num][example_num] + ".\n"
        user_prompts.append(user_prompt)
    datapoints = []
    for example_num in range(len(transcript)): 
        full_prompt = system_prompt
        if example_num > 0: 
            full_prompt += ("\n" + user_prompts[example_num - 1])
        if ground_truths is not None: 
            datapoints.append((
                full_prompt,
                user_prompts[example_num], 
                ground_truths[example_num]
            ))
        else: 
            datapoints.append((
                full_prompt,
                user_prompts[example_num], 
                ''
            ))
    return datapoints


def response_markers(model_family="qwen3"):
    """Boundaries used by Unsloth's response-only loss masking."""
    if model_family == "qwen3":
        return "<|im_start|>system\n", "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    if model_family == "llama3":
        return (
            "<|start_header_id|>user<|end_header_id|>\n\n",
            "<|start_header_id|>assistant<|end_header_id|>\n\n",
        )
    raise ValueError(f"Unsupported model_family: {model_family!r}")


def _format_example(example, tokenizer=None, model_family="qwen3", for_inference=False):
    """The system field already contains the existing unlabeled ICL context."""
    response_markers(model_family)
    if model_family == "qwen3":
        prompt = (
            "<|im_start|>system\n"
            + example[0]
            + "<|im_end|>\n<|im_start|>user\n" 
            + example[1]
            + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        return prompt if for_inference else prompt + example[2] + "<|im_end|>"
    if tokenizer is None:
        raise ValueError("Llama formatting requires its tokenizer.")
    messages = [
        {"role": "system", "content": example[0]},
        {"role": "user", "content": example[1]},
    ]
    if not for_inference:
        messages.append({"role": "assistant", "content": example[2]})
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=for_inference,
    )


def formatting_func(examples, tokenizer=None, model_family="qwen3"):
    return {"text": [
        _format_example(example, tokenizer, model_family)
        for example in examples["message"]
    ]}


def build_inference_prompt(example, tokenizer=None, model_family="qwen3"):
    """Start the assistant response without including any target or closing token."""
    return _format_example(example, tokenizer, model_family, for_inference=True)


def get_longest_sequence_len(dataset, model_name, cache_dir=None):
    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
    max_len = max(
        len(tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"])
        for text in dataset["text"]
    )
    return max_len


def extract_assistant_answer(decoded: str, model_family="qwen3") -> str:
    if model_family == "llama3":
        return decoded.strip()
    marker = "assistant\n<think>\n\n</think>\n\n"
    if marker in decoded: 
        return decoded.split(marker, 1)[1].strip()
    return decoded.strip()

def _generation_kwargs(tokenizer, model_family):
    if model_family == "llama3":
        return {"eos_token_id": [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|eot_id|>")]}
    return {}


@torch.no_grad()
def inference_fast(model, tokenizer, prompt: str, max_length: int = 2048,
                   model_family="qwen3") -> str:
    # Llama's chat template already includes BOS; preserve Qwen's tokenizer defaults.
    tokenizer_kwargs = {"add_special_tokens": False} if model_family == "llama3" else {}
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_length,
                       **tokenizer_kwargs).to("cuda")
    prompt_len = inputs.input_ids.shape[1]

    sequences = model.generate(
        **inputs,
        max_new_tokens=200,
        do_sample=False,
        use_cache=True,
        cache_implementation="static",
        return_dict_in_generate=False,
        output_scores=False,
        **_generation_kwargs(tokenizer, model_family),
    )

    gen_token_ids = sequences[:, prompt_len:]
    gen_text = tokenizer.decode(gen_token_ids[0], skip_special_tokens=True)
    answer = extract_assistant_answer(gen_text, model_family)
    return {"answer": answer, "gen_text": gen_text}

@torch.no_grad()
def inference(model, tokenizer, prompt: str, model_family="qwen3") -> str:
    tokenizer_kwargs = {"add_special_tokens": False} if model_family == "llama3" else {}
    inputs = tokenizer(
        prompt, return_tensors='pt', padding=True, truncation=True,
        **tokenizer_kwargs,
    ).to('cuda')
    prompt_len = inputs.input_ids.shape[1]
    out = model.generate(
        **inputs,
        max_new_tokens=400,
        output_scores=True,
        do_sample = False,
        use_cache=True, 
        return_dict_in_generate=True,
        **_generation_kwargs(tokenizer, model_family),
    )
    # Full sequences (prompt + generated)
    sequences = out.sequences   # [batch, prompt_len + gen_len]
    scores = out.scores         # tuple length gen_len, each [batch, vocab]
    token_logprobs = model.compute_transition_scores(
        sequences,
        scores,
        normalize_logits=True,
    )
    # Generated token ids only
    gen_token_ids = sequences[:, prompt_len:]       # [batch, gen_len]
    # Convert to tokens (string pieces) aligned 1:1 with ids
    gen_tokens = [tokenizer.convert_ids_to_tokens(row) for row in gen_token_ids.tolist()]
    gen_logprobs = token_logprobs.tolist()
    # Decode generated text (keep special tokens out, but note: this can drop tokens vs token list)
    gen_text = tokenizer.decode(gen_token_ids[0], skip_special_tokens=True)
    answer = extract_assistant_answer(gen_text, model_family)
    # Package a per-token list for batch item 0
    token_table = [{"token": t, "logprob": lp} for t, lp in zip(gen_tokens[0], gen_logprobs[0])]
    # Optional summary stats
    total_logprob = float(sum(gen_logprobs[0]))
    avg_logprob = total_logprob / max(1, len(gen_logprobs[0]))
    return {
        "answer": answer,
        "gen_text": gen_text,
        "tokens": token_table,
        "total_logprob": total_logprob,
        "avg_logprob": avg_logprob,
        "gen_token_ids": gen_token_ids[0].tolist(),
    }

def load_candidate_pair(
    transcription_file,
    phoneme_file,
):
    transcription = txt2list(transcription_file)
    phoneme = [clean_phoneme(p) for p in txt2list(phoneme_file)]

    assert len(transcription) == len(phoneme), (
        f"Length mismatch:\n"
        f"  {transcription_file}: {len(transcription)}\n"
        f"  {phoneme_file}: {len(phoneme)}"
    )

    return transcription, phoneme

def generate_pseudoensemble_datapoints(
    baseline_dir,
    perturbation_dir,
    split,
    method=None,
    parameter=None,
    prompt_dir="/oak/stanford/groups/henderj/sean777/ensemble_speech_bci/merger/prompt.txt",
    baseline_seed=1,
    n_perturbations=9,
    ground_truth_file=None,
):
    valid_methods = {
        "input_dropout",
        "mc_dropout",
        "white_noise",
    }

    system_prompt = txt2list(prompt_dir)[0] + "\n"

    ground_truths = None
    if ground_truth_file is not None:
        ground_truths = [clean_transcription(transcription) for transcription in txt2list(ground_truth_file)]

    transcriptions = []
    phonemes = []

    # Candidate 1: baseline
    baseline_transcription_file = f"{baseline_dir}/{split}/transcriptions/seed_{baseline_seed}.txt"
    baseline_phoneme_file = f"{baseline_dir}/{split}/phonemes/seed_{baseline_seed}.txt"
    transcription, phoneme = load_candidate_pair(
        baseline_transcription_file,
        baseline_phoneme_file,
    )
    transcriptions.append(transcription)
    phonemes.append(phoneme)

    # Candidates 2-10: perturbations
    for perturbation_num in range(baseline_seed, baseline_seed + n_perturbations):
        filename = f"seed_{perturbation_num}.txt"
        transcription_file = f"{perturbation_dir}/{split}/transcriptions/{filename}"
        phoneme_file = f"{perturbation_dir}/{split}/phonemes/{filename}"
        transcription, phoneme = load_candidate_pair(transcription_file, phoneme_file)
        transcriptions.append(transcription)
        phonemes.append(phoneme)

    # Make sure every candidate contains the same examples
    candidate_lengths = [len(candidate) for candidate in transcriptions + phonemes]
    if len(set(candidate_lengths)) != 1:
        raise ValueError(f"Candidate files have different lengths: {candidate_lengths}")

    n_examples = candidate_lengths[0]
    n_candidates = len(transcriptions)

    if ground_truths is not None and len(ground_truths) != n_examples:
        raise ValueError(f"Ground truth has {len(ground_truths)} examples, but candidate files have {n_examples}.")

    # Construct user prompts
    user_prompts = []

    for example_num in range(n_examples):
        prompt_lines = []
        for candidate_num in range(n_candidates):
            prompt_lines.append(f"Transcription {candidate_num + 1}: {transcriptions[candidate_num][example_num]}.")
        for candidate_num in range(n_candidates):
            prompt_lines.append(f"Phoneme {candidate_num + 1}: {phonemes[candidate_num][example_num]}.")
        user_prompts.append("\n".join(prompt_lines) + "\n")

    # Construct datapoints
    datapoints = []
    for example_num in range(n_examples):
        ground_truth = ground_truths[example_num] if ground_truths is not None else ""
        full_prompt = system_prompt 
        if example_num > 0: 
            full_prompt += ("\n" + user_prompts[example_num - 1])
        datapoints.append((
            full_prompt,
            user_prompts[example_num],
            ground_truth,
        ))

    return datapoints
