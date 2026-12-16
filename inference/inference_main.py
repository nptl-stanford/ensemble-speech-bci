import os
import numpy as np
import sys 
import argparse 
import yaml
import logging 
import torch 
import pickle
import lm_decoder
from tqdm import tqdm 
from omegaconf import OmegaConf
from typing import Optional, Sequence, Tuple, Union, Dict

from models.rnn import *
from train.trainer import *  
from inference.inference_helpers import *
from inference.ngram import * 
from inference.rescoring import * 

BUFFER_SIZE = 10000

class PhonemeDecoder:
    def __init__(
        self, 
        model_path: str, 
        initialize_dataset: bool = False, 
        log_outputs: bool = False
    ): 
        """Initializes the phoneme decoder. Provide directory to model checkpoint."""
        with open(f"{model_path}/checkpoint/args.yaml", 'r') as f: 
            self.args = yaml.load(f, Loader=yaml.SafeLoader)
        
        # Initialize model wrapper 
        self.model  = BrainToTextDecoder_Trainer(
            self.args, 
            initialize_dataset=initialize_dataset, 
            log_outputs=log_outputs
        )
        self.logger = self.model.logger
        self.device = self.model.device
        self.model.model.eval()

        self.logger.info(f"Loaded brain to text phoneme decoder")

        self.model.load_model_checkpoint(f"{self.args['checkpoint_dir']}/best_checkpoint")

        feature_subset = self.args['dataset']['feature_subset']
        self.feature_subset = np.array(feature_subset) if feature_subset is not None else None

        self.perturbation_matrix = None

    def load_data(
        self, 
        filename: str, 
        sessions: Optional[Sequence[str]] = None, 
        data_dir: Optional[str] = None,
        seed: int = None
    ):
        """
        Paraameters
        -----------
        filename : str 
            Name of the data_*.hdf5 format file (e.g., test, val, ...)
        sessions : list, Optional
            list of sessions to use. If not provided, will default to the sessions provided in the 
            training args.yaml file
        data_dir : str, Optional
            The directory to load data from
        seed : int, Optional 
            random seed for initializing data
        
        Returns
        -------
            test_data         : (dict) Dictionary of 'session': data
            total_test_trials : (int) Total number of trials

        Example
        -------
        >>> train_data, _ = model.load_data(
        ...    'train', 
        ...    sessions=['t12.2025.08.19', 't12.2025.08.31'], 
        ...    data_dir='/oak/stanford/groups/henderj/some_dir_to_data'
        ... )
        -------

        """
        test_data = {}
        total_test_trials = 0 
        
        # use default values if none is provided 
        if data_dir is None: 
            data_dir = self.args["dataset"]["dataset_dir"]
        if sessions is None: 
            sessions = self.args["dataset"]["sessions"]
            if filename == 'train': 
                sessions = [s[0] for s in sessions]
            elif filename == 'val': 
                sessions = [s[0] for s in sessions if s[1]]

        if seed is None: 
            seed = self.args['seed']

        # load data for each session
        with tqdm(total=len(sessions), desc='Loading neural data', unit='sessions') as pbar: 
            for session in sessions: 
                # Get file paths 
                eval_file = os.path.join(data_dir, session, 'data_' + filename + '.hdf5')

                data = load_h5py_file(eval_file)
                test_data[session] = data

                total_test_trials += len(test_data[session]["neural_features"])
                self.logger.info(f"Loaded {len(test_data[session]['neural_features'])} {filename} trials for session {session}.")

                pbar.update(1)
        pbar.close()

        self.logger.info(f'Total number of trials: {total_test_trials}')

        return test_data, total_test_trials

    def enable_dropout_layer(self, perturbation_level, perturbation_type): 
        for name, m in self.model.model.named_modules():
            if isinstance(m, torch.nn.Dropout): 
                if perturbation_type == "mc_dropout":
                    m.train()
                    m.p = perturbation_level
                elif perturbation_type == "mc_head_dropout" and "out" in name:
                    m.train()
                    m.p = perturbation_level

    @torch.inference_mode()
    def inference(
        self, test_data, 
        perturbation_level=None, 
        variable_strength=False,
        perturbation_type=None,
        seed=None
    ): 

        # create list of sessions
        trained_sessions = [s[0] for s in self.args['dataset']['sessions']]
        total_test_trials = sum([len(v['neural_features']) for k, v in test_data.items()])

        # check if input layer exists
        input_layer_exists = self.args['model'].get('use_full_day_proj', True) or self.args['model'].get('use_day_embed', True)
        if not input_layer_exists: 
            self.logger.info(f"No input layer found")

        if perturbation_type == "mc_dropout" or perturbation_type == "mc_head_dropout":
            self.enable_dropout_layer(perturbation_level, perturbation_type)

        out = {}
        # iterate over each phoneme sequence 
        with tqdm(total=total_test_trials, desc='Predicting phoneme sequences', unit='trial') as pbar: 
            for session, data in test_data.items(): 
                session_logits = []

                # if input layer is not necessary, just skip
                if not input_layer_exists: 
                    input_layer = -1

                # check if input layer exists for given session 
                elif session in trained_sessions: 
                    input_layer = trained_sessions.index(session) 
                    self.logger.info(f"[{session}] Loaded input layer #{input_layer}")

                # otherwise use the closest index
                else: 
                    target_date = parse_date(session)
                    dates = [parse_date(s) for s in trained_sessions]
                    input_layer = min(range(len(dates)), key=lambda i: abs(dates[i] - target_date))
                    self.logger.info(f"[{session}] Input layer not found! Using closest input layer #{input_layer}")

                # if variable strength perturbation 
                p_strength = perturbation_level
                if variable_strength: 
                    p_strength = perturbation_level[session]

                for trial in range(len(data['neural_features'])): 
                    # get neural input for the trial
                    neural_input = data['neural_features'][trial] 

                    if self.feature_subset is not None: 
                        neural_input = neural_input[:, self.feature_subset]

                    # add batch dimension
                    neural_input = np.expand_dims(neural_input, axis=0)

                    # convert to torch tensor
                    if self.args['use_amp']:
                        neural_input = torch.tensor(neural_input, device=self.device, dtype=torch.bfloat16)
                    else: 
                        neural_input = torch.tensor(neural_input, device=self.device, dtype=torch.float32)

                    # input perturbations
                    if perturbation_type == "white_noise": 
                        if self.perturbation_matrix is None: 
                            torch.manual_seed(seed)
                            _, T, C = neural_input.shape
                            self.perturbation_matrix = torch.randn(BUFFER_SIZE, C, device=self.device, dtype=torch.bfloat16)
                        _, T, C = neural_input.shape
                        if T > self.perturbation_matrix.shape[0]:
                            raise ValueError(f"Trial length {T} exceeds noise buffer length {self.perturbation_matrix.shape[0]}")
                        neural_input += self.perturbation_matrix[:T].unsqueeze(0) * p_strength
                    elif perturbation_type == "input_dropout":
                        _, T, C = neural_input.shape
                        if self.perturbation_matrix is None:
                            template_seed = self.args["seed"] if seed is None else seed
                            generator = torch.Generator(device=neural_input.device)
                            generator.manual_seed(template_seed)
                            self.perturbation_matrix = torch.rand((BUFFER_SIZE, C), device=neural_input.device, dtype=torch.float32, generator=generator)
                        if T > self.perturbation_matrix.shape[0]:
                            raise ValueError(f"Trial length {T} exceeds dropout mask buffer length {self.perturbation_matrix.shape[0]}")
                        dropout_mask = self.perturbation_matrix[:T].unsqueeze(0) >= p_strength
                        neural_input *= dropout_mask

                    # run decoding step
                    logits = runSingleDecodingStep(neural_input, input_layer, self.model.model, self.args, self.device, self.model.gauss_smooth)
                    session_logits.append(logits)

                    pbar.update(1)
                out[session] = session_logits

        pbar.close()

        return out

    @staticmethod
    def generate_best_phonemes(output, blank_penalty=np.exp(1)): 
        phoneme_predictions = {}
        for session, data in output.items(): 
            session_phoneme_predictions = []
            for trial in range(len(data)): 
                logits = data[trial][0].copy()
                logits[:, 0] /= np.log(blank_penalty)
                pred_seq = np.argmax(logits, axis=-1)
                # collapse consecutive duplicates first (CTC decoding)
                pred_seq = [int(pred_seq[i]) for i in range(len(pred_seq)) if i == 0 or pred_seq[i] != pred_seq[i-1]]
                # remove blanks (0)
                pred_seq = [p for p in pred_seq if p != 0]
                # convert to phonemes
                pred_seq = [LOGIT_TO_PHONEME[p] for p in pred_seq]
                # replace | with SIL 
                pred_seq = [p if p != ' | ' else '|' for p in pred_seq]
                # remove last SIL 
                # if len(pred_seq) > 0 and pred_seq[-1] == '|': 
                #     pred_seq = pred_seq[:-1]
                # add to data
                session_phoneme_predictions.append(" ".join(pred_seq))
            phoneme_predictions[session] = session_phoneme_predictions
            
        return phoneme_predictions


class LanguageModel: 
    def __init__(
        self,
        lm_cfg, 
        rescore_cfg
    ): 
        '''
        Parameters we care about in lm_cfg:
            model_path     : path to the n-gram model files
            acoustic_scale : acoustic score scale. Defaults to 0.5
            beam           : decoding beam size. Defaults to 18.0
            nbest          : number of candidates the ngram model should output. Defaults to 100
            max_active     : maximum number of active states in decoding. Defaults to 200.0
            min_active     : minimum number of active states in decoding. Defaults to 17.0
            lattice_beam   : lattice generation beam size. Defaults to 8.0
            length_penalty : length penalty term. Defaults to 0.0
            ctc_blank_skip_threshold : skip timestamps where blank token probability is over this value. Defaults to 1.0

        Parameters we care about in rescore_cfg: 
            model_name     : rescoring model name. Defaults to facebook/opt-6.7b
            cache_dir      : rescoring model cache. 
            device         : device to use. Defaults to 'cuda'. Other options are 'cpu' or 'auto'
            load_in_8bit   : whether to use 8-bit quantization
        '''
        self.lm_cfg = OmegaConf.create({
            "model_path": lm_cfg["model_path"],
            "acoustic_scale": lm_cfg.get("acoustic_scale", 0.5),
            "beam": lm_cfg.get("beam", 18.0),
            "nbest": lm_cfg.get("nbest", 100),
            "max_active": lm_cfg.get("max_active", 200.0), 
            "min_active": lm_cfg.get("min_active", 17.0),
            "lattice_beam": lm_cfg.get("lattice_beam", 8.0),
            "length_penalty": lm_cfg.get("length_penalty", 0.0),
            "ctc_blank_skip_threshold": lm_cfg.get("ctc_blank_skip_threshold", 1.0)
        })
        self.rescore_cfg = OmegaConf.create({
            "model_name": rescore_cfg.get("model_name", "facebook/opt-6.7b"),
            "cache_dir": rescore_cfg["cache_dir"],
            "device": rescore_cfg.get("device", "cuda"),
            "load_in_8bit": rescore_cfg.get("load_in_8bit", False)
        })

        self.initialize_logger()


    def initialize_logger(self): 
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(fmt="%(asctime)s: %(message)s"))
        self.logger = logging.getLogger()
        self.logger.setLevel(logging.INFO) 
        self.logger.handlers = [handler] 


    def load_ngram(self): 
        self.logger.info(f"Loading n-gram model from {self.lm_cfg.model_path}")

        self.ngram_decoder = build_lm_decoder(
            model_path=self.lm_cfg['model_path'],
            nbest=self.lm_cfg['nbest'],
            max_active=self.lm_cfg['max_active'],
            min_active=self.lm_cfg['min_active'],
            beam=self.lm_cfg['beam'],
            lattice_beam=self.lm_cfg['lattice_beam'],
            acoustic_scale=self.lm_cfg['acoustic_scale'],
            ctc_blank_skip_threshold=self.lm_cfg['ctc_blank_skip_threshold'],
            length_penalty=self.lm_cfg['length_penalty']
        )
        self.logger.info("n-gram model loaded")


    def update_ngram(self, new_lm_cfg):
        if hasattr(my_object, "ngram_decoder"):
            new_lm_cfg = OmegaConf.create(new_lm_cfg)

            overlap = new_lm_cfg.keys() & self.lm_cfg.keys()
            updates = {k: new_lm_cfg[k] for k in overlap if self.lm_cfg[k] != new_lm_cfg[k]}

            if updates:
                self.lm_cfg.update(updates)
                decode_opts = lm_decoder.DecodeOptions(
                    self.lm_cfg['max_active'],
                    self.lm_cfg['min_active'],
                    self.lm_cfg['beam'],
                    self.lm_cfg['lattice_beam'],
                    self.lm_cfg['acoustic_scale'],
                    self.lm_cfg['ctc_blank_skip_threshold'],
                    self.lm_cfg['length_penalty'],
                    self.lm_cfg['nbest']
                )
                self.ngram_decoder.SetOpt(decode_opts)

                self.logger.info("n-gram moodel updated")
            else:
                self.logger.warning("No changes to n-gram model")

        else: 
            self.logger.warning("n-gram model not found, returning")


    def load_llm(self, device=None):
        self.llm_model, self.tokenizer = build_opt(
            model_name=self.rescore_cfg['model_name'],
            cache_dir=self.rescore_cfg['cache_dir'],
            device=self.rescore_cfg['device'] if device is None else device,
            load_in_8bit=self.rescore_cfg['load_in_8bit']
        )
        self.logger.info(f"{self.rescore_cfg['model_name']} loaded")


    def ngram_inference(
        self, 
        test_data, 
        blank_penalty=7.0, 
        rescore=True,
        log_priors=None, 
        augment_nbest_predictions=True, 
        top_candidates_to_augment=20,
        score_penalty_percent=0.01
    ): 
        # Identify sessions and sort in correct order 
        sessions = list(test_data.keys())
        sessions.sort()

        # Extract logits into a list of [1 x timesteps x classes]
        logits = []
        for session in sessions: 
            logits.extend(test_data[session])

        # Process each logit -- automatically multithreaded 
        nbest_predictions = []
        for logit in tqdm(logits): 
            logit = rearrange_speech_logits_pt(logit)
            nbest = ngram_single_decoding(
                self.ngram_decoder, 
                logit[0], 
                blank_penalty=blank_penalty, 
                return_nbest=self.lm_cfg['nbest'] > 1,
                rescore=rescore,
                log_priors=log_priors
            )
            nbest_predictions.append(nbest)
        
        # If we need to augment 
        if augment_nbest_predictions: 
            nbest_predictions_augmented = [] 

            for nbest in nbest_predictions: 
                nbest_augmented = augment_nbest(
                    nbest=nbest, 
                    top_candidates_to_augment=top_candidates_to_augment,
                    acoustic_scale=self.lm_cfg['acoustic_scale'],
                    score_penalty_percent=score_penalty_percent
                )
                nbest_predictions_augmented.append(nbest_augmented)

            return nbest_predictions, nbest_predictions_augmented

        return nbest_predictions

    def llm_rescore(
        self, 
        nbest_predictions,
        alpha=0.55, 
        length_penalty=0.0, 
        current_context_str=None, 
        return_confidence=True
    ): 
        baseline_predictions = [] 
        nbest_scores = [] 
        baseline_confidences = []

        for nbest in tqdm(nbest_predictions):
            baseline_prediction, nbest_score, baseline_confidence = rescore_with_llm_single(
                model=self.llm_model, 
                tokenizer=self.tokenizer,
                device=self.rescore_cfg['device'],
                nbest=nbest,
                acoustic_scale=self.lm_cfg['acoustic_scale'],
                alpha=alpha,
                length_penalty=length_penalty,
                current_context_str=current_context_str,
                return_confidence=return_confidence
            )
            baseline_predictions.append(baseline_prediction)
            nbest_scores.append(nbest_score)
            baseline_confidences.append(baseline_confidence)

        return baseline_predictions, nbest_scores, baseline_confidences