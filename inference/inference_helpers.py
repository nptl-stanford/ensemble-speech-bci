import torch
import numpy as np
import h5py
import time
import re
try:
    get_ipython
    from tqdm.notebook import tqdm
except (NameError, ImportError):
    from tqdm import tqdm
import re

import sys 
from dataset.data_augmentations import GaussSmoother
from train.masking import create_noncausal_attention_mask
from datetime import datetime

LOGIT_TO_PHONEME = [
    'BLANK',
    'AA', 'AE', 'AH', 'AO', 'AW',
    'AY', 'B',  'CH', 'D', 'DH',
    'EH', 'ER', 'EY', 'F', 'G',
    'HH', 'IH', 'IY', 'JH', 'K',
    'L', 'M', 'N', 'NG', 'OW',
    'OY', 'P', 'R', 'S', 'SH',
    'T', 'TH', 'UH', 'UW', 'V',
    'W', 'Y', 'Z', 'ZH',
    ' | ',
]

def _extract_transcription(input):
    endIdx = np.argwhere(input == 0)[0, 0]
    trans = ''
    for c in range(endIdx):
        trans += chr(input[c])
    return trans

def load_h5py_file(file_path):
    data = {
        'neural_features': [],
        'n_time_steps': [],
        'seq_class_ids': [],
        'seq_len': [],
        'transcriptions': [],
        'sentence_label': [],
        'session': [],
        'block_num': [],
        'trial_num': [],
        'corpus': [],
    }
    # Open the hdf5 file for that day
    with h5py.File(file_path, 'r') as f:

        keys = list(f.keys())

        # For each trial in the selected trials in that day
        for key in keys:
            g = f[key]

            neural_features = g['input_features'][:]
            n_time_steps = g.attrs['n_time_steps']
            seq_class_ids = g['seq_class_ids'][:] if 'seq_class_ids' in g else None
            seq_len = g.attrs['seq_len'] if 'seq_len' in g.attrs else None
            transcription = g['transcription'][:] if 'transcription' in g else None
            sentence_label = g.attrs['sentence_label'][:] if 'sentence_label' in g.attrs else None
            session = g.attrs['session']
            block_num = g.attrs['block_num']
            trial_num = g.attrs['trial_num']

            data['neural_features'].append(neural_features)
            data['n_time_steps'].append(n_time_steps)
            data['seq_class_ids'].append(seq_class_ids)
            data['seq_len'].append(seq_len)
            data['transcriptions'].append(transcription)
            data['sentence_label'].append(sentence_label)
            data['session'].append(session)
            data['block_num'].append(block_num)
            data['trial_num'].append(trial_num)

    return data

def rearrange_speech_logits_pt(logits):
    # original order is [BLANK, phonemes..., SIL]
    # rearrange so the order is [BLANK, SIL, phonemes...]
    logits = np.concatenate((logits[:, :, 0:1], logits[:, :, -1:], logits[:, :, 1:-1]), axis=-1)
    return logits

# single decoding step function.
# smooths data and puts it through the model.
def runSingleDecodingStep(x, input_layer, model, model_args, device, gauss_smoother):
    
    # Use autocast for efficiency
    with torch.autocast(device_type = "cuda", enabled = model_args['use_amp'], dtype = torch.bfloat16):
        x = gauss_smoother(x)

        with torch.no_grad():
            if model_args['model']['model_type'] == 'rnn':
                # RNN GRU decoder
                logits = model(
                    x = x,
                    day_idx = torch.tensor([input_layer], device=device),
                    states = None, # no initial states
                    return_state = False,
                )

            elif model_args['model']['model_type'] == 'transformer':
                # Transformer decoder

                # Create attention mask if not causal
                if not model_args['model']['is_causal']:
                    # calculate adjusted lens for CTC loss
                    # This is the number of patches that can be extracted from the data
                    n_time_steps = torch.tensor([x.shape[1]], device=device)
                    adjusted_lens = (
                        (n_time_steps - model_args['model']['patch_size']) / model_args['model']['patch_stride'] + 1
                        ).to(torch.int32)
                    
                    # Create non-causal attention mask
                    attention_mask = create_noncausal_attention_mask(adjusted_lens)

                else:
                    # if causal, attention mask is none
                    attention_mask = None

                # Forward pass through the transformer model
                logits = model(
                    x = x,
                    day_idx = torch.tensor([input_layer], device=device),
                    attention_mask = attention_mask,
                )

    # convert logits from bfloat16 to float32
    logits = logits.float().cpu().numpy()

    return logits

def remove_punctuation(sentence):
    # Remove punctuation
    sentence = re.sub(r'[^a-zA-Z\- \']', '', sentence)
    sentence = sentence.replace('- ', ' ').lower()
    sentence = sentence.replace('--', '').lower()
    sentence = sentence.replace(" '", "'").lower()

    sentence = sentence.strip()
    sentence = ' '.join([word for word in sentence.split() if word != ''])

    return sentence

def parse_date(s):
    return datetime.strptime(s.split(".")[1] + "." + s.split(".")[2] + "." + s.split(".")[3], "%Y.%m.%d")