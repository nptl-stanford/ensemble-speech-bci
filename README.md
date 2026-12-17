# Deep ensembles improve speech decoding accuracy in brain-computer interfaces 
Seonghyun Yoon, Donald T. Avansino, Sasidhar Madugula, Alisa D. Levin, Chaofei Fan, Benyamin Abramovich Krasa, Akansha Singh, Christina Vo, Nick V. Hahn, Nicholas S. Card, Zachery Fogg, Maitreyee Wairagkar, Samuel R. Nason-Tomaszewski, Brandon G. Jacques, Payton H. Bechefsky, Carrina Iacobacci, Darrel R. Deo, Leigh R. Hochberg, David M. Brandman, Sergey D. Stavisky, Nicholas Au Yong, Chethan Pandarinath, Jaimie M. Henderson, Francis R. Willett

![Ensemble-based speech BCI](ensemble_speech_bci.png?raw=true "Ensemble-based speech BCI")

## Overview
This repository is associated with the paper [Yoon et al. 2027]() and [public dataset](https://doi.org/10.5281/zenodo.24860828). The code contains relevant analyses to ingest the public data and produce results described in the manuscript. 

## Repository structure 
| Directory | Description | 
|-----------|-------------|
| `analysis/` | analysis scripts to generate main text and supplemental figures | 
| `data/` | folder to place the donwloaded data in |
| `dataset/` | functions for loading and ingesting neural data |
| `train/` | functions for base decoder training |
| `inference/` | functions for base decoder inference |
| `merger/` | functions for merger LLM training and inference |
| `models/` | base decoder backbone |
| `shared_modules/` | helper functions for data ingesting, plotting, and analyses |

## Data
In addition to the [two public datasets](https://doi.org/10.5281/zenodo.24860828) released with this paper (T12 bilateral and T16), the study uses two public datasets: [T12 (Brain-to-Text '24)](https://datadryad.org/dataset/doi:10.5061/dryad.x69p8czpq) and [T15 (Brain-to-Text '25)](https://datadryad.org/dataset/doi:10.5061/dryad.dncjsxm85). The study also uses a [5-gram language model](https://datadryad.org/dataset/doi:10.5061/dryad.x69p8czpq).

After downloading all of the data, place them in the `data/` directory. Run `data/unzip_and_select_chans.py`, which will uncompress the T12 bilateral and T16 datasets, and select the phoneme-tuned electrodes of interest. Refer to `neuralData_readme.txt` for details of the arrays. In addition, the script `hdf5_formatting.py` formats the T12 competition dataset, and also prepends its zero-padded copy to the T12 bilateral dataset. 

## Workflow

### 1. Train the base decoders

The main entrypoint for training base decoders is in `train/train_batch.sh`. Dataset and decoder configurations are in `analysis/fig4/args/`.

### 2. Generate candidate hypotheses

For each trial, generate ten candidate transcriptions and their corresponding phoneme sequences. Base decoder inference code can be found under `analysis/fig4/` for both ensembling and pseudoensembling, with helper implementations in `inference/`.

### 3. Hypothesis aggregation

Prepare the JSONL files for merger LLM training, using `merger/generate_json_*.py`. This writes five pairs of JSONL files to `ensemble_json/` under the save directory. Each `val_seed_*.jsonl` file includes reference transcriptions for fine-tuning. The corresponding `test_seed_*.jsonl` file leaves the answer field empty for inference.

Then, fine-tuning and inference can be performed using:

| Method | Fine-tuning | Inference |
|---|---|---|
| Qwen3-32B | `finetune_main.py --model_family qwen3` | `merger/inference_batch.sh` |
| Llama-3.1-8B | `finetune_main.py --model_family llama3` | `merger_inference.py --model_family llama3` |
| GPT-4.1 family | `merger/gpt_helpers.py` | `merger/gpt_helpers.py` (`api_fetch()`) |
| ROVER | No training required | `merger/rover.py` |

### 4. Evaluation

Use the `per()` and `wer()` functions in `shared_modules/edit_distance.py` to compute phoneme and word error rates for datasets with public test labels. For the held-out test sets, submit predictions to the [Brain-to-Text '24 benchmark](https://eval.ai/web/challenges/challenge-page/2099) for `t12_competition` and the [Brain-to-Text '25 benchmark](https://www.kaggle.com/competitions/brain-to-text-25) for `t15_competition`. The test labels for these datasets are withheld.
