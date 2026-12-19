import sys 
import torch 
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LambdaLR
import random
import time
import os
import numpy as np
import math
import pathlib
import logging
import json
import pickle
import torchaudio.functional as F
from omegaconf import OmegaConf

from train.masking import create_noncausal_attention_mask, make_pad_mask
from train.lr_decay_helpers import *

from dataset.dataset import BrainToTextDataset, train_test_split_indicies
from dataset.data_augmentations import GaussSmoother, apply_time_mask, apply_post_batch_training_augmentations, apply_channel_mask

torch.set_float32_matmul_precision('high') # makes float32 matmuls faster on some GPUs
torch.backends.cudnn.deterministic = True # makes training more reproducible
torch._dynamo.config.cache_size_limit = 128

from models.rnn import GRUDecoder

class BrainToTextDecoder_Trainer:
    """
    This class will initialize and train a brain-to-text phoneme decoder

    Code reference: Card et al., NEJM 2024
    https://github.com/Neuroprosthetics-Lab/nejm-brain-to-text/tree/main
    """

    def __init__(self, args, initialize_dataset=True, log_outputs=True):
        '''
        args : dictionary of training arguments
        '''

        # Trainer fields
        self.args = OmegaConf.create(args)
        self.logger = None 
        self.device = None
        self.model = None
        self.optimizer = None
        self.learning_rate_scheduler = None
        self.ctc_loss = None 

        self.best_val_PER = torch.inf # track best PER for checkpointing
        self.best_val_loss = torch.inf # track best loss for checkpointing

        self.train_dataset = None 
        self.val_dataset = None 
        self.train_loader = None 
        self.val_loader = None 

        self.data_augmentations = OmegaConf.create(self.args['dataset']['data_augmentations'])

        # Create output directory
        os.makedirs(self.args['output_dir'], exist_ok=True)

        # Create checkpoint directory
        if args['save_best_checkpoint'] or args['save_all_val_steps'] or args['save_final_model']: 
            os.makedirs(self.args['checkpoint_dir'], exist_ok=True)

        # Set up logging
        self.logger = logging.getLogger(__name__)
        for handler in self.logger.handlers[:]:  # make a copy of the list
            self.logger.removeHandler(handler)
        self.logger.setLevel(logging.INFO)
        formatter = logging.Formatter(fmt='%(asctime)s: %(message)s')

        # During training, save logs to file in output directory
        if log_outputs:
            fh = logging.FileHandler(str(pathlib.Path(self.args['output_dir'],'training_log')))
            fh.setFormatter(formatter)
            self.logger.addHandler(fh)

        # Always print logs to stdout
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(formatter)
        self.logger.addHandler(sh)

        # Configure device pytorch will use 
        if torch.cuda.is_available() and self.args['gpu_number'] is not None:
            self.device = f"cuda:{self.args['gpu_number']}"
        else: 
            self.device = "cpu"

        self.logger.info(f'Using device: {self.device}')

        # Set seed if provided 
        if self.args['seed'] != -1:
            np.random.seed(self.args['seed'])
            random.seed(self.args['seed'])
            torch.manual_seed(self.args['seed'])

        # Initialize the model 
        model_args = OmegaConf.create(self.args)

        # If we are loading from a checkpoint, use the checkpoint paths to retrieve pre-trained model parameters
        if self.args['init_from_checkpoint']: 
            model_args_path = os.path.join(self.args['init_from_checkpoint_path'], "args.yaml")
            model_args = OmegaConf.load(model_args_path)

        # Initialize model with base parameters
        if self.args['model']['model_type'] == 'rnn':
            self.model = GRUDecoder(model_args)
        else: 
            raise ValueError(f"Invalid decoder type: {self.args['model']['model_type']}")

        if initialize_dataset: 
            self.initialize_datasets()

        self.gauss_smooth = GaussSmoother(
            smooth_kernel_std = self.data_augmentations['smooth_kernel_std'],
            smooth_kernel_size = self.data_augmentations['smooth_kernel_size'],
            padding = 'same', 
        ).to(self.device)
 
        # create loss function
        self.ctc_loss = torch.nn.CTCLoss(
            blank = 0,
            reduction = self.args['ctc_reduction_type'],
            zero_infinity = True,
        )
        self.logger.info(f"Using CTC reduction type: {self.args['ctc_reduction_type']}")

        # Consistency Regularized loss
        self.use_cr_ctc_loss = self.args.get('use_cr_ctc_loss', False)

        if self.use_cr_ctc_loss:

            self.logger.info("Using Consistency Regularization")
            self.cr_alpha = self.args.cr.cr_alpha

            self.cr_reduction = self.args.cr.cr_reduction

            self.cr_alpha_decay_type = self.args.cr.cr_alpha_decay_type

            if self.cr_alpha_decay_type == 'decay_with_learning_rate':
                self.cr_alpha_lambda = lambda i: self.cr_alpha * (self.learning_rate_scheduler.get_last_lr()[0] /  self.args.lr_max)

            elif self.cr_alpha_decay_type == 'cosine_decay': 
                self.cr_alpha_lambda = lambda i: self.cr_alpha * get_cosine_decay_ratio(i, self.cr_alpha / self.args.cr.cr_alpha_min, self.args.cr.cr_cosine_decay_steps, self.args.cr.cr_cosine_warmup_steps)

            elif self.cr_alpha_decay_type == 'milestone_decay':
                self.cr_alpha_lambda = lambda i: self.cr_alpha * get_step_decay_ratio(i, self.args.cr.cr_step_decay_map)

            elif self.cr_alpha_decay_type == 'none':
                self.cr_alpha_lambda = lambda i: self.cr_alpha

        # If a checkpoint is provided, then load from checkpoint
        if self.args['init_from_checkpoint']:
            # if we are finetuning, we can just use weights and skip optimizer initialization
            self.load_model_checkpoint(
                os.path.join(self.args['init_from_checkpoint_path'], "best_checkpoint"), 
                model_only=self.args.get('finetuning', False)
            )

        # If we are fine-tuning, set new linear layers for the input 
        if self.args.get('finetuning', False) and self.args.get('reset_input_layers', False): 
            if args['model']['model_type'] == 'rnn': 
                self.model.reset_input_layers(args)
                self.logger.info("Added new input layers")

        # If we are either training from scratch, or fine-tuning
        if not self.args['init_from_checkpoint'] or self.args.get('finetuning', False):
            # Create optimizer, learning rate scheduler, and loss
            self.optimizer = self.create_optimizer()

            # create learning rate scheduler
            if self.args['lr_scheduler_type'] == 'linear_decay':
                self.learning_rate_scheduler = torch.optim.lr_scheduler.LinearLR(
                    optimizer = self.optimizer,
                    start_factor = 1.0,
                    end_factor = self.args['lr_min'] / self.args['lr_max'],
                    total_iters = self.args['lr_decay_steps'],
                )
            elif self.args['lr_scheduler_type'] in ['cosine_decay', 'step_decay']:
                self.learning_rate_scheduler = self.create_lr_scheduler(self.optimizer, self.args['lr_scheduler_type'])
            else:
                raise ValueError(f"Invalid learning rate scheduler type: {self.args['lr_scheduler_type']}")

        # Call torch.compile to speed up training
        if "cuda" in self.device and self.args.use_torch_compile:
            self.logger.info("Using torch.compile")
            self.model = torch.compile(self.model)

        self.logger.info(f"Initialized {self.args['model']['model_type']} decoding model")

        self.logger.info(self.model)

        # Log how many parameters are in the model
        total_params = sum(p.numel() for p in self.model.parameters())
        self.logger.info(f"Model has {total_params:,} parameters")

        # Determine how many day-specific parameters are in the model
        day_params = 0
        for name, param in self.model.named_parameters():
            if 'day' in name:
                day_params += param.numel()

        self.logger.info(f"Model has {day_params:,} day-specific parameters | {((day_params / total_params) * 100):.2f}% of total parameters")

        # Set model and/or input layers to not trainable if specified 
        for name, param in self.model.named_parameters():
            if self.args['model']['model_type'] == 'gru':
                if not self.args['model']['rnn_trainable'] and 'gru' in name:
                    param.requires_grad = False
                    self.logger.info(f"Setting {name} to not trainable")
                elif not self.args['model']['input_trainable'] and 'day' in name:
                    param.requires_grad = False
                    self.logger.info(f"Setting {name} to not trainable")

        self.logger.info("\n" + "="*80)
        print("Model parameters and trainable status:")
        for name, param in self.model.named_parameters():
            self.logger.info(f"{'T' if param.requires_grad else 'F'} | {name:60s} {tuple(param.shape)}")
        self.logger.info("="*80 + "\n")

        # Send model to device 
        self.model.to(self.device)

    def initialize_datasets(self): 
        # Load in train-test split if provided 
        if self.args.dataset.get('train_test_split', None) is not None:
            with open(self.args['dataset']['train_test_split'], 'r') as f:
                train_test_split = json.load(f)
            train_trials = train_test_split['train']
            test_trials = train_test_split['test']
            self.logger.info(f"Loaded train-test split from {self.args['dataset']['train_test_split']}")

        else:
            # Create datasets and dataloaders
            train_file_paths = [os.path.join(self.args["dataset"]["dataset_dir"],s[0],'data_train.hdf5') for s in self.args['dataset']['sessions']]
            val_file_paths = [os.path.join(self.args["dataset"]["dataset_dir"],s[0],'data_val.hdf5') 
                if os.path.exists(os.path.join(self.args["dataset"]["dataset_dir"],s[0],'data_val.hdf5')) 
                else os.path.join(self.args["dataset"]["dataset_dir"],s[0],'data_test.hdf5')
                for s in self.args['dataset']['sessions']
            ]

            # Ensure that there are no duplicate days
            if len(set(train_file_paths)) != len(train_file_paths):
                raise ValueError("There are duplicate sessions listed in the train dataset")
            if len(set(val_file_paths)) != len(val_file_paths):
                raise ValueError("There are duplicate sessions listed in the val dataset")

            # Split trials into train and test sets
            train_trials, _ = train_test_split_indicies(
                file_paths = train_file_paths, 
                dataset_probability_val = [1.0 for s in self.args['dataset']['sessions'] if s not in self.args['dataset'].get('exclude_sessions', [])],
                test_percentage = 0,
                seed = self.args['seed'],
                bad_trials_dict = None,
                )
            _, val_trials = train_test_split_indicies(
                file_paths = val_file_paths, 
                dataset_probability_val = [s[1] for s in self.args['dataset']['sessions']],
                test_percentage = 1,
                seed = self.args['seed'],
                bad_trials_dict = None,
                )

        # Save dictionaries to output directory to know which trials were train vs val 
        with open(os.path.join(self.args['output_dir'], 'train_val_trials.json'), 'w') as f: 
            json.dump({'train' : train_trials, 'val': val_trials}, f)

        # Determine if a only a subset of neural features should be used
        feature_subset = None
        if ('feature_subset' in self.args['dataset']) and self.args['dataset']['feature_subset'] != None: 
            feature_subset = self.args['dataset']['feature_subset']
            self.logger.info(f'Using only a subset of features: {feature_subset}')
        
        # Determine if we need to mask out a hemisphere
        if self.data_augmentations.get('apply_input_channel_masking', False): 
            self.days_to_channel_mask = torch.tensor(
                [int(idx) for idx, mask_bool in enumerate(self.data_augmentations['sessions_to_mask']) if mask_bool],
                device=self.device
            )
            self.logger.info(f"Masking for days {self.days_to_channel_mask}")

        # train dataset and dataloader
        self.train_dataset = BrainToTextDataset(
            trial_indicies = train_trials,
            split = 'train',
            days_per_batch = self.args['dataset']['days_per_batch'],
            n_batches = self.args['num_training_batches'],
            batch_size = self.args['batch_size'],
            must_include_days = self.args['dataset']['must_include_days'],
            random_seed = self.args['seed'],
            feature_subset = feature_subset,
            random_batch = self.args.dataset.get('random_batch', False),
            data_augmentations = self.data_augmentations,
            )
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size = None, # Dataset.__getitem__() already returns batches
            shuffle = self.args['dataset']['loader_shuffle'],
            num_workers = self.args['dataset']['num_dataloader_workers'],
            pin_memory = True 
        )

        # val dataset and dataloader
        self.val_dataset = BrainToTextDataset(
            trial_indicies = val_trials, 
            split = 'test',
            days_per_batch = None,
            n_batches = None,
            batch_size = self.args['batch_size'],
            must_include_days = None,
            random_seed = self.args['seed'],
            feature_subset = feature_subset,
            random_batch = False,
            data_augmentations = None, # no data augmentations for validation
            )
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size = None, # Dataset.__getitem__() already returns batches
            shuffle = False, 
            num_workers = 0,
            pin_memory = True 
        )

        self.logger.info("Successfully initialized datasets")

    def create_optimizer(self):
        '''
        Create the optimizer with special param groups 

        Biases and day weights should not be decayed

        Day weights should have a separate learning rate
        '''
        if self.args['model']['model_type'] == 'rnn':
            bias_norm_params = [p for name, p in self.model.named_parameters() if name.endswith('.bias')] #TODO: do not decay layernorm weights in expanded linderman prediction head
            day_params = [p for name, p in self.model.named_parameters() if 'day_' in name]
            other_params = [p for name, p in self.model.named_parameters() if 'day_' not in name and not name.endswith('.bias')]

        if len(day_params) != 0:
            param_groups = [
                    {'params': bias_norm_params, 'weight_decay': 0, 'group_type': 'bias_norm'},
                    {'params': day_params, 'lr': self.args['lr_max_day'], 'weight_decay': self.args['weight_decay_day'], 'group_type': 'day_layer'},
                    {'params': other_params, 'group_type': 'other'}
                ]
            self.logger.info("Optimizer (including day params) initializing")
        else: 
            param_groups = [
                    {'params': bias_norm_params, 'weight_decay': 0, 'group_type': 'bias_norm'},
                    {'params': other_params, 'group_type': 'other'}
                ]
            self.logger.info("Optimizer (no day params) initializing")
        
        if self.args.get('optim_type', 'adamw').lower() == 'adamw':
            optim = torch.optim.AdamW( 
                param_groups,
                lr = self.args['lr_max'],
                betas = (self.args['beta0'], self.args['beta1']),
                eps = self.args['adam_epsilon'],
                weight_decay = self.args['weight_decay'],
                fused = True
            )
            self.logger.info("Initialized AdamW optimizer")
        else: 
            optim = torch.optim.Adam( 
                self.model.parameters(),
                lr = self.args['lr_max'],
                betas = (self.args['beta0'], self.args['beta1']),
                eps = self.args['adam_epsilon'],
                weight_decay = self.args['weight_decay']
            )
            self.logger.info("Initialized Adam optimizer")
            
        return optim 


    def create_lr_scheduler(self, optim, decay_type):
        '''
        Create lr lambdas for each param group that implement cosine decay

        Different lr lambda decaying for day params vs rest of the model
        '''
        lr_lambdas = None

        if decay_type == 'cosine_decay':
                
            lr_max = self.args['lr_max']
            lr_min = self.args['lr_min']
            lr_cosine_decay_steps = self.args['lr_decay_steps'] if 'lr_decay_steps' in self.args else self.args['lr_cosine_decay_steps']

            lr_max_day =  self.args['lr_max_day']
            lr_min_day = self.args['lr_min_day']
            lr_cosine_decay_steps_day = self.args['lr_decay_steps_day'] if 'lr_decay_steps_day' in self.args else self.args['lr_cosine_decay_steps_day']

            lr_cosine_warmup_steps = self.args['lr_warmup_steps'] if 'lr_warmup_steps' in self.args else self.args['lr_cosine_warmup_steps']
            lr_cosine_warmup_steps_day = self.args['lr_warmup_steps_day'] if 'lr_warmup_steps_day' in self.args else self.args['lr_cosine_warmup_steps_day']

            if len(optim.param_groups) == 3:
                lr_lambdas = [
                    lambda step: get_cosine_decay_ratio(step, lr_min / lr_max, lr_cosine_decay_steps, lr_cosine_warmup_steps), # biases and rmsnorms 
                    lambda step: get_cosine_decay_ratio(step, lr_min_day / lr_max_day, lr_cosine_decay_steps_day,lr_cosine_warmup_steps_day,), # day params
                    lambda step: get_cosine_decay_ratio(step,lr_min / lr_max, lr_cosine_decay_steps, lr_cosine_warmup_steps), # rest of model weights
                ]
            elif len(optim.param_groups) == 2:
                lr_lambdas = [
                    lambda step: get_cosine_decay_ratio(step, lr_min / lr_max, lr_cosine_decay_steps, lr_cosine_warmup_steps), # biases and rmsnorms 
                    lambda step: get_cosine_decay_ratio(step,lr_min / lr_max, lr_cosine_decay_steps, lr_cosine_warmup_steps), # rest of model weights
                ]
            elif len(optim.param_groups) == 1:
                lr_lambdas = [lambda step: get_cosine_decay_ratio(step, lr_min / lr_max, lr_cosine_decay_steps, lr_cosine_warmup_steps)] # everything
            else:
                raise ValueError(f"Invalid number of param groups in optimizer: {len(optim.param_groups)}")
            
        elif decay_type == 'step_decay':
            
            step_map = self.args.lr_step_decay_map 

            if len(optim.param_groups) == 3:
                lr_lambdas = [
                    lambda step: get_step_decay_ratio(step, step_map), # biases 
                    lambda step: get_step_decay_ratio(step, step_map), # day params
                    lambda step: get_step_decay_ratio(step, step_map), # rest of model weights
                ]
            elif len(optim.param_groups) == 2:
                lr_lambdas = [
                    lambda step: get_step_decay_ratio(step, step_map), # biases 
                    lambda step: get_step_decay_ratio(step, step_map), # rest of model weights
                ]
            elif len(optim.param_groups) == 1:
                lr_lambdas = [lambda step: get_step_decay_ratio(step, step_map),], # everything
            
            else:
                raise ValueError(f"Invalid number of param groups in optimizer: {len(optim.param_groups)}")
            
        else: 
            raise ValueError(f"Invalid decay type: {decay_type}")
        
        return LambdaLR(optim, lr_lambdas, -1)

        
    def load_model_checkpoint(self, load_path, model_only=True):
        ''' 
        Load a training checkpoint
        '''
        checkpoint = torch.load(load_path, weights_only = False) # checkpoint is just a dict

        self.model.load_state_dict(checkpoint['model_state_dict'])

        if not model_only: 
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.learning_rate_scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            self.best_val_PER = checkpoint['val_PER'] # best phoneme error rate
            self.best_val_loss = checkpoint['val_loss'] if 'val_loss' in checkpoint.keys() else torch.inf
            
            # Send optimizer params back to GPU
            for state in self.optimizer.state.values():
                for k, v in state.items():
                    if isinstance(v, torch.Tensor):
                        state[k] = v.to(self.device)

        self.model.to(self.device)

        self.logger.info("Loaded model from checkpoint: " + load_path)

    def save_model_checkpoint(self, save_path, PER, loss):
        '''
        Save a training checkpoint
        '''

        checkpoint = {
            'model_state_dict' : self.model.state_dict(),
            'optimizer_state_dict' : self.optimizer.state_dict(),
            'scheduler_state_dict' : self.learning_rate_scheduler.state_dict(),
            'val_PER' : PER,
            'val_loss' : loss
        }
        
        torch.save(checkpoint, save_path)
        
        self.logger.info("Saved model to checkpoint: " + save_path)

        # Save the args file alongside the checkpoint
        with open(os.path.join(self.args['checkpoint_dir'], 'args.yaml'), 'w') as f:
            OmegaConf.save(config=self.args, f=f)

    def train(self): 
        ''' 
        Train the model 
        '''

        # Set model to train mode (specificially to make sure dropout layers are engaged)
        self.model.train()

        # create vars to track performance
        train_losses = []
        val_losses = []
        val_PERs = []
        val_results = []

        val_steps_since_improvement = 0

        # training params 
        save_best_checkpoint = self.args.get('save_best_checkpoint', True)
        early_stopping = self.args.get('early_stopping', True)

        early_stopping_val_steps = self.args['early_stopping_val_steps']

        train_start_time = time.time()

        # train for specified number of batches
        for i, batch in enumerate(self.train_loader):

            self.model.train()
            self.optimizer.zero_grad()

            # Train step
            start_time = time.time() 

            # Move data to device
            features = batch['input_features'].to(self.device)
            labels = batch['seq_class_ids'].to(self.device)
            n_time_steps = batch['n_time_steps'].to(self.device)
            phone_seq_lens = batch['phone_seq_lens'].to(self.device)
            day_indicies = batch['day_indicies'].to(self.device)

            # If using CR-CTC training, duplicate batch along batch dimension 
            if self.use_cr_ctc_loss:
                features = torch.cat([features, features], dim = 0)
                labels = torch.cat([labels, labels], dim = 0)
                n_time_steps = torch.cat([n_time_steps, n_time_steps], dim = 0)
                phone_seq_lens = torch.cat([phone_seq_lens, phone_seq_lens], dim = 0)
                day_indicies = torch.cat([day_indicies, day_indicies], dim = 0)

            # Apply augmentations to the training data
            features, n_time_steps = apply_post_batch_training_augmentations(features, n_time_steps, self.data_augmentations)

            # Gaussain smoothing 
            if self.data_augmentations.smooth_data:
                features = self.gauss_smooth(features)

            # calculate adjusted lens for CTC loss
            # This is the number of patches that can be extracted from the data
            adjusted_lens = ((n_time_steps - self.args['model']['patch_size']) / self.args['model']['patch_stride'] + 1).to(torch.int32)

            # Optionally apply time masking
            if self.data_augmentations.get('apply_input_time_masking', False):
                features = apply_time_mask(
                    x = features, 
                    n_time_steps = n_time_steps, 
                    max_mask_pct = self.data_augmentations.max_mask_pct, 
                    min_num_masks = self.data_augmentations.min_num_masks,
                    max_num_masks = self.data_augmentations.max_num_masks,
                    mask_token = self.model.time_mask_token
                )

            # Optionally apply hemispheric masking 
            if self.data_augmentations.get('apply_input_channel_masking', False): 
                features = apply_channel_mask(
                    x = features, 
                    mask_batch = torch.isin(day_indicies, self.days_to_channel_mask),
                    mask_channel = self.model.mask_hemisphere_channels,
                    mask_token = self.model.channel_mask_token
                )

            # Use autocast for efficiency
            with torch.autocast(device_type = "cuda", enabled = self.args['use_amp'], dtype = torch.bfloat16):

                # get phoneme predictions
                if self.args['model']['model_type'] == 'rnn':
                    logits = self.model(features, day_indicies)

                logits = logits.log_softmax(2)

                # Calculate CTC Loss
                ctc_loss_term = self.ctc_loss(
                    log_probs = torch.permute(logits, [1, 0, 2]),
                    targets = labels,
                    input_lengths = adjusted_lens,
                    target_lengths = phone_seq_lens
                    )
                if self.args['ctc_reduction_type'] == 'none':
                    ctc_loss_term = torch.mean(ctc_loss_term) # take mean loss over batches
                elif self.args['ctc_reduction_type'] == 'mean':
                    ctc_loss_term = torch.sum(ctc_loss_term)
                    pass # already handled inside of ctc loss
                elif self.args['ctc_reduction_type'] == 'sum':
                    ctc_loss_term /= phone_seq_lens.sum().clamp(min=1)

                if self.use_cr_ctc_loss:

                    batch_size = logits.shape[0]
                    exchanged_targets = torch.roll(logits.detach(), batch_size // 2, dims = 0)

                    cr_loss_term = torch.nn.functional.kl_div(
                        input = logits,
                        target = exchanged_targets,
                        reduction = "none",
                        log_target = True,
                    )

                    length_mask = make_pad_mask(adjusted_lens).unsqueeze(-1)
                    cr_loss_term = cr_loss_term.masked_fill(length_mask, 0.0)

                    if self.cr_reduction == 'sum':
                        cr_loss_term = cr_loss_term.sum()
                        cr_loss_term /= adjusted_lens.sum().clamp(min=1)

                    elif self.cr_reduction == 'mean':
                        cr_loss_term = cr_loss_term.mean()

                    loss = ctc_loss_term + (self.cr_alpha_lambda(i) * cr_loss_term)

                else: 
                    loss = ctc_loss_term

            loss.backward()

           # Clip gradient
            if self.args['grad_norm_clip_value'] > 0: 
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), 
                    max_norm = self.args['grad_norm_clip_value'],
                    error_if_nonfinite = True,
                    foreach = True
                )
            else:
                grad_norm = -1 # no gradient clipping

            self.optimizer.step()
            self.learning_rate_scheduler.step()
            
            # Save training metrics 
            train_step_duration = time.time() - start_time
            train_losses.append(loss.detach().item())

            # Incrementally log training progress
            if i % self.args['batches_per_train_log'] == 0:
                if self.use_cr_ctc_loss:
                    self.logger.info(f'Train batch {i}: ' +
                        f'loss: {(loss.detach().item()):.3f}, ' +
                        f'ctc loss: {ctc_loss_term.detach().item():.3f} cr loss: {cr_loss_term.detach().item():.3f} | {(self.cr_alpha_lambda(i) * cr_loss_term.detach().item()):.3f}, '
                        f'cr_alpha: {self.cr_alpha_lambda(i):.3f}, '   
                        f'grad norm: {grad_norm:.3f}, '
                        f'LR: {self.learning_rate_scheduler.get_last_lr()[0]:.5f}, ' 
                        f'time: {train_step_duration:.3f}'
                    )
                else: 
                    self.logger.info(f'Train batch {i}: ' +
                        f'loss: {(loss.detach().item()):.3f} ' +
                        f'grad norm: {grad_norm:.3f} '
                        f'LR: {self.learning_rate_scheduler.get_last_lr()[0]:.5f} ' 
                        f'time: {train_step_duration:.3f}'
                    )

            # Incrementally run a validation step
            if i % self.args['batches_per_val_step'] == 0 or i == ((self.args['num_training_batches'] - 1)):
                self.logger.info(f"Running Validation after training batch: {i}")
                
                # Calculate metrics on validation data
                start_time = time.time()
                val_metrics = self.validation(self.val_loader, return_logits = self.args['save_val_logits'], return_data = self.args['save_val_data'])
                val_step_duration = time.time() - start_time

                # Log info 
                self.logger.info(f'Val batch {i}: ' +
                        f'PER (avg): {val_metrics["avg_PER"]:.4f} ' +
                        f'CTC Loss (avg): {val_metrics["avg_loss"]:.4f} ' +
                        f'time: {val_step_duration:.3f}')
                
                if self.args['log_individual_day_val_PER']:
                    for day in val_metrics['day_PERs'].keys():
                        self.logger.info(f"{self.args['dataset']['sessions'][day][0]} val PER: {val_metrics['day_PERs'][day]['total_edit_distance'] / val_metrics['day_PERs'][day]['total_seq_length']:0.4f}")

                # Save metrics 
                val_PERs.append(val_metrics['avg_PER'])
                val_losses.append(val_metrics['avg_loss'])
                val_results.append(val_metrics)

                # Determine if new best day. Based on if PER is lower, or in the case of a PER tie, if loss is lower
                new_best = False
                if val_metrics['avg_PER'] < self.best_val_PER:
                    self.logger.info(f"New best validation PER {self.best_val_PER:.4f} --> {val_metrics['avg_PER']:.4f}")
                    self.best_val_PER = val_metrics['avg_PER']
                    self.best_val_loss = val_metrics['avg_loss']
                    new_best = True
                elif val_metrics['avg_PER'] == self.best_val_PER and (val_metrics['avg_loss'] < self.best_val_loss): 
                    self.logger.info(f"New best validation loss {self.best_val_loss:.4f} --> {val_metrics['avg_loss']:.4f}")
                    self.best_val_loss = val_metrics['avg_loss']
                    new_best = True
                else:
                    self.logger.info(f"Validation metrics did not improve. Current best PER: {self.best_val_PER:.4f}, Current best loss: {self.best_val_loss:.4f}")

                if new_best:

                    # Checkpoint if metrics have improved 
                    if save_best_checkpoint:
                        self.logger.info(f"Checkpointing model")
                        self.save_model_checkpoint(f'{self.args["checkpoint_dir"]}/best_checkpoint', self.best_val_PER, self.best_val_loss)

                    # Optionally save all "best so far" val steps seperately
                    if self.args['save_all_val_steps']:
                        self.save_model_checkpoint(f'{self.args["checkpoint_dir"]}/checkpoint_batch_{i}', self.best_val_PER, self.best_val_loss)

                    # save validation metrics to pickle file
                    if self.args['save_val_metrics']:
                        with open(f'{self.args["checkpoint_dir"]}/val_metrics.pkl', 'wb') as f:
                            pickle.dump(val_metrics, f) 

                    val_steps_since_improvement = 0
                    
                else:
                    val_steps_since_improvement += 1

                # Early stopping 
                if early_stopping and (val_steps_since_improvement >= early_stopping_val_steps):
                    self.logger.info(f'Overall validation PER has not improved in {early_stopping_val_steps} validation steps. Stopping training early at batch: {i}')
                    break
                
        # Log final training steps 
        training_duration = time.time() - train_start_time

        self.logger.info(f'Best avg val PER achieved: {self.best_val_PER:.5f}')
        self.logger.info(f'Total training time: {(training_duration / 60):.2f} minutes')

        # Save final model 
        if self.args['save_final_model']:
            self.save_model_checkpoint(f'{self.args["checkpoint_dir"]}/final_checkpoint_batch_{i}', val_PERs[-1])

        train_stats = {}
        train_stats['train_losses'] = train_losses
        train_stats['val_losses'] = val_losses 
        train_stats['val_PERs'] = val_PERs
        train_stats['val_metrics'] = val_results

        return train_stats

    def validation(self, loader, return_logits = False, return_data = False):
        '''
        Calculate metrics on the validation dataset
        '''
        self.model.eval()

        metrics = {}
        
        # Record metrics
        if return_logits: 
            metrics['logits'] = []
            metrics['n_time_steps'] = []

        if return_data: 
            metrics['input_features'] = []

        metrics['decoded_seqs'] = []
        metrics['true_seq'] = []
        metrics['phone_seq_lens'] = []
        metrics['transcription'] = []
        metrics['losses'] = []
        metrics['block_nums'] = []
        metrics['trial_nums'] = []
        metrics['day_indicies'] = []

        total_edit_distance = 0
        total_seq_length = 0

        # Calculate PER for each specific day
        day_per = {}
        for d in range(len(self.args['dataset']['sessions'])):
            if self.args['dataset']['sessions'][d][1] == 1: 
                day_per[d] = {'total_edit_distance' : 0, 'total_seq_length' : 0}

        for i, batch in enumerate(loader):        

            features = batch['input_features'].to(self.device)
            labels = batch['seq_class_ids'].to(self.device)
            n_time_steps = batch['n_time_steps'].to(self.device)
            phone_seq_lens = batch['phone_seq_lens'].to(self.device)
            day_indicies = batch['day_indicies'].to(self.device)

            # Determine if we should perform validation on this batch
            day = day_indicies[0].item()
            if self.args['dataset']['sessions'][day][1] == 0: 
                if self.args['log_val_skip_logs']:
                    self.logger.info(f"Skipping validation on day {day}")
                continue
            
            with torch.no_grad():

                with torch.autocast(device_type = "cuda", enabled = self.args['use_amp'], dtype = torch.bfloat16):
                    # Gaussain smoothing 
                    if self.data_augmentations.smooth_data:
                        features = self.gauss_smooth(features)

                    adjusted_lens = ((n_time_steps - self.args['model']['patch_size']) / self.args['model']['patch_stride'] + 1).to(torch.int32)

                    # get phoneme predictions
                    if self.args['model']['model_type'] == 'rnn':
                        logits = self.model(features, day_indicies)

                    # calculate loss
                    loss = self.ctc_loss(
                        torch.permute(logits.log_softmax(2), [1, 0, 2]),
                        labels,
                        adjusted_lens,
                        phone_seq_lens,
                    )
                    if self.args['ctc_reduction_type'] == 'none':
                        loss = torch.mean(loss) # take mean loss over batches
                    elif self.args['ctc_reduction_type'] == 'mean':
                        pass # already handled inside of ctc loss
                    elif self.args['ctc_reduction_type'] == 'sum':
                        loss /= phone_seq_lens.sum().clamp(min=1)

                metrics['losses'].append(loss.cpu().detach().numpy())

                # Calculate PER per day and also avg over entire validation set
                batch_edit_distance = 0 
                decoded_seqs = []
                for iterIdx in range(logits.shape[0]):
                    decoded_seq = torch.argmax(logits[iterIdx, 0 : adjusted_lens[iterIdx], :].clone().detach(),dim=-1)
                    decoded_seq = torch.unique_consecutive(decoded_seq, dim=-1)
                    decoded_seq = decoded_seq.cpu().detach().numpy()
                    decoded_seq = np.array([i for i in decoded_seq if i != 0])

                    trueSeq = np.array(
                        labels[iterIdx][0 : phone_seq_lens[iterIdx]].cpu().detach()
                    )
            
                    batch_edit_distance += F.edit_distance(decoded_seq, trueSeq)

                    decoded_seqs.append(decoded_seq)

            day = batch['day_indicies'][0].item()
                
            day_per[day]['total_edit_distance'] += batch_edit_distance
            day_per[day]['total_seq_length'] += torch.sum(phone_seq_lens).item()

            total_edit_distance += batch_edit_distance
            total_seq_length += torch.sum(phone_seq_lens)

            # Record metrics
            if return_logits: 
                metrics['logits'].append(logits.cpu().float().numpy()) # Will be in bfloat16 if AMP is enabled, so need to set back to float32
                metrics['n_time_steps'].append(adjusted_lens.cpu().numpy())

            if return_data: 
                metrics['input_features'].append(batch['input_features'].cpu().numpy()) 

            metrics['decoded_seqs'].append(decoded_seqs)
            metrics['true_seq'].append(batch['seq_class_ids'].cpu().numpy())
            metrics['phone_seq_lens'].append(batch['phone_seq_lens'].cpu().numpy())
            metrics['transcription'].append(batch['transcriptions'].cpu().numpy())
            metrics['losses'].append(loss.detach().item())
            metrics['block_nums'].append(batch['block_nums'].numpy())
            metrics['trial_nums'].append(batch['trial_nums'].numpy())
            metrics['day_indicies'].append(batch['day_indicies'].cpu().numpy())

        avg_PER = total_edit_distance / total_seq_length

        metrics['day_PERs'] = day_per
        metrics['avg_PER'] = avg_PER.item()
        metrics['avg_loss'] = np.mean(metrics['losses'])

        return metrics