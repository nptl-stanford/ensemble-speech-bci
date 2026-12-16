import asyncio 
import gc 
import os 
import sys 
import time
import numpy as np 
import sys 
import random
sys.path.append("../..")
from shared_modules.io import txt2list
import jsonlines
from openai import OpenAI, AsyncOpenAI

client = OpenAI()
async_client = AsyncOpenAI()

def finetune(ft_file, client=client, model="gpt-4.1-mini-2025-04-14", n_epochs=3): 
    # upload file to client
    file_object = client.files.create(
        file=open(ft_file, "rb"),
        purpose="fine-tune"
    )
    # create job
    finetune_job = client.fine_tuning.jobs.create(
        training_file=file_object.id, 
        model=model,
        hyperparameters={
            "n_epochs": n_epochs
        }
    )
    return finetune_job

def clean_phoneme(phoneme):
    return phoneme.rstrip().removesuffix(" |")

async def api_request(model_id, system_prompt, candidates, client=async_client): 
    """
    Makes an asynchronous request to the openai API.
    """
    response = await client.chat.completions.create(
        model=model_id,
        messages=[
            {"role": "system", "content": system_prompt}, 
            {"role": "user", "content": candidates}
        ],
        logprobs=True
    )
    return response 

async def api_fetch(model_ids, system_prompt, candidates, base_prediction, verbose=False, client=async_client): 
    """
    Fetches outputs from the openai API and returns the output with the highest likelihood (logprob)
    """
    stats = []
    start_T = time.time() 
    # asynchronously gather results 
    tasks = [api_request(model_id, system_prompt, candidates, client) for model_id in model_ids]
    # try getting results 
    try: 
        results = await asyncio.gather(*tasks)
        # print(f'Took {(time.time() - start_T):.3f} s to retrieve results from API.')
        
        best_ensemble = ''
        base_ensemble = ''
        stat = []

        max_logprobs = -np.inf 

        for rn, response in enumerate(results): 
            output = response.choices[0].message.content
            logprob = np.sum([prob.logprob for prob in response.choices[0].logprobs.content])
            stat.append((output, logprob))

            # swap output if logprobs is higher
            if logprob > max_logprobs: 
                max_logprobs = logprob
                best_ensemble = output 
            base_ensemble = output
        stats.append(stat)

        if verbose: 
            print(f"Best out of 3 : {best_ensemble}")
            print(f"Single merger : {base_ensemble}")
            print(f"Baseline      : {base_prediction}")
            print('------')

        return best_ensemble, base_ensemble, stats
     # if errors out, log and use first 
    except Exception as e: 
        print(e)
        return '', '', ''

def build_gpt_inputs(
    load_dir,
    seed,
    split,
    n_models=10,
    prompt_path="/oak/stanford/groups/henderj/sean777/ensemble_speech_bci/merger/prompt.txt",
    return_system_prompt=False
):
    """
    Returns three parallel lists:
        system_prompts[i]   = system prompt for trial i
        candidates[i]       = ensemble candidate prompt for trial i
        base_predictions[i] = prediction from the first base model for trial i
    """
    phonemes = []
    transcriptions = []

    for i in range((seed - 1) * n_models + 1, seed * n_models + 1):
        transcript = txt2list(f"{load_dir}/{split}/transcriptions/seed_{i}.txt")
        phoneme = [clean_phoneme(p) for p in txt2list(f"{load_dir}/{split}/phonemes/seed_{i}.txt")]
        transcriptions.append(transcript)
        phonemes.append(phoneme)

    system_prompt = txt2list(prompt_path)[0]
    n_datapoints = len(transcriptions[0])

    candidates = []
    for example_num in range(n_datapoints):
        user_prompt = ""
        for model_num in range(n_models):
            user_prompt += f"Transcription candidate {model_num + 1}: {transcriptions[model_num][example_num]}.\n"
        for model_num in range(n_models):
            user_prompt += f"Phoneme candidate {model_num + 1}: {phonemes[model_num][example_num]}.\n"
        candidates.append(user_prompt)
    system_prompts = []
    base_predictions = []
    for example_num in range(len(candidates)):
        if example_num == 0: 
            current_system_prompt = system_prompt
        else:
            current_system_prompt = system_prompt + "\n" + candidates[example_num - 1]
        system_prompts.append(current_system_prompt)
        # First base decoder prediction
        base_predictions.append(transcriptions[0][example_num])
    if return_system_prompt:
        return system_prompt, system_prompts, candidates, base_predictions
    return system_prompts, candidates, base_predictions

def generate_gpt_jsons(
    load_dir,
    data_dir,
    save_dir,
    split="val",
    max_seed=3,
    n_models=10,
    prompt_path="/oak/stanford/groups/henderj/sean777/ensemble_speech_bci/merger/prompt.txt",
):
    os.makedirs(f"{save_dir}/ensemble_json", exist_ok=True)
    ground_truths = txt2list(f"{data_dir}/{split}_transcriptions.txt")

    for seed in range(1, max_seed + 1):
        system_prompts, candidates, base_predictions = build_gpt_inputs(
            load_dir=load_dir,
            seed=seed,
            split=split,
            n_models=n_models,
            prompt_path=prompt_path,
        )

        with jsonlines.open(f"{save_dir}/ensemble_json/seed_{seed}.jsonl", mode="w") as writer:
            for example_num in range(len(candidates)):
                messages = [
                    {"role": "system", "content": system_prompts[example_num]},
                    {"role": "user", "content": candidates[example_num]},
                    {"role": "assistant", "content": ground_truths[example_num]},
                ]
                writer.write({"messages": messages})