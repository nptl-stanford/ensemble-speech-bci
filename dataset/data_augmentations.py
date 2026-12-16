import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.ndimage import gaussian_filter1d

class GaussSmoother(nn.Module): 
    """
    Applies a 1D Gaussian smoothing operation with PyTorch to smooth the data along the time axis.
    Args:
        inputs (tensor : B x T x N): A 3D tensor with batch size B, time steps T, and number of features N.
                                     Assumed to already be on the correct device (e.g., GPU).
        kernelSD (float): Standard deviation of the Gaussian smoothing kernel.
        padding (str): Padding mode, either 'same' or 'valid'.
        device (str): Device to use for computation (e.g., 'cuda' or 'cpu').
    Returns:
        smoothed (tensor : B x T x N): A smoothed 3D tensor with batch size B, time steps T, and number of features N.
    """
    def __init__(self, smooth_kernel_std = 2, smooth_kernel_size = 100, padding = 'same'): 
        super().__init__()
        self.padding = padding

        # Get Gaussian kernel
        inp = np.zeros(smooth_kernel_size, dtype=np.float32)
        inp[smooth_kernel_size // 2] = 1
        gaussKernel = gaussian_filter1d(inp, smooth_kernel_std)
        validIdx = np.argwhere(gaussKernel > 0.01)
        gaussKernel = gaussKernel[validIdx]
        gaussKernel = np.squeeze(gaussKernel / np.sum(gaussKernel))

        # Convert to tensor
        gaussKernel = torch.tensor(gaussKernel, dtype=torch.float32)
        gaussKernel = gaussKernel.view(1, 1, -1)  # [1, 1, kernel_size]
        self.register_buffer("gaussKernel", gaussKernel)  

    def forward(self, x: torch.Tensor) -> torch.Tensor: 
        # Prepare convolution
        B, T, C = x.shape
        x = x.permute(0, 2, 1)  # [B, C, T]

        kernel = self.gaussKernel.expand(C, 1, -1)  # [C, 1, kernel_size]

        # Perform convolution
        smoothed = F.conv1d(x, kernel, padding=self.padding, groups=C)
        return smoothed.permute(0, 2, 1)  # [B, T, C]



def random_cut(features, data_augmentations):
    ''' 
    Randomly cut timesteps from beginning and/or end of trial
    Applied to a single trial

    Args: 
        features:  (seq_len, num_channels) neural data, single trial

        data_augmentations: dict containing: 
            max_random_cut_start_pct (float): max pct of timesteps that can be cut from trial start 
            min_random_cut_start_pct (float): min pct of timesteps that will be cut from trial start
            max_random_cut_end_pct (float): max pct of timesteps that can be cut from trial end
            max_random_cut_end_pct (float): min pct of timesteps that will be cut from trial end
    '''
    if data_augmentations['min_random_cut_start_pct'] == data_augmentations['max_random_cut_start_pct']:
        start_cut_pct = data_augmentations['min_random_cut_start_pct']
    else:
        start_cut_pct = np.random.uniform(low = data_augmentations['min_random_cut_start_pct'], high = data_augmentations['max_random_cut_start_pct'])

    if data_augmentations['min_random_cut_end_pct'] == data_augmentations['max_random_cut_end_pct']:
        end_cut_pct = data_augmentations['min_random_cut_end_pct']
    else:
        end_cut_pct = np.random.uniform(low = data_augmentations['min_random_cut_end_pct'], high = data_augmentations['max_random_cut_end_pct'])

    features = features[int(features.shape[0] * start_cut_pct): features.shape[0] - int(features.shape[0] * end_cut_pct ) , :]

    return features


def channel_zeroing(features, data_augmentations):
    '''
    Randomly zero channels for entire trial

    If a given channel is zeroed, both SPB and TX are zeroed
    Args: 
        features: (batch_size, seq_len, num_channels) neural data

        data_augmentations: dict containing: 
            channel_zeroing_prob: (float) probability that a given channel will be masked  
            sbp_only: (bool) whether the features are only sbp, since we want to zero both sbp and tx for a channel
    '''
    if data_augmentations['sbp_only']:
        mask = torch.rand((features.shape[0], 1, features.shape[-1]), device = features.device) > data_augmentations['channel_zeroing_prob']
    else: 
        mask = torch.rand((features.shape[0], 1, (features.shape[-1] // 2)), device =  features.device) > data_augmentations['channel_zeroing_prob']
        mask = mask.repeat(1,1,2)
    
    return features * mask


def channel_amplitude_scaling(features, n_time_steps, data_augmentations):
    """
    Apply random amplitude scaling to each channel in each trial in a batch
    
    Wehn a given channel is scaled, both SPB and TX are scaled by same amount
    Args:
        features: (batch_size, seq_len, num_channels) neural data
        n_time_steps: (batch_size,) non-padded sequence lengths 

        data_augmentations: dict containing: 
            max_channel_amp_scale: float, maximum scaling factor
            min_channel_amp_scale: float, minimum scaling factor
            sbp_only: (bool) whether the features are only sbp, since both sbp and tx should be scaled by same amount for a given channel
    """

    batch_size, seq_len, num_channels = features.shape
    max_channel_amp_scale = data_augmentations['max_channel_amp_scale']
    min_channel_amp_scale = data_augmentations['min_channel_amp_scale']

    # Generate random scale factors for each channel in each trial: (batch_size, 1, num_channels)
    if data_augmentations['sbp_only']:
        scales = torch.rand(batch_size, 1, num_channels, device=features.device) * (max_channel_amp_scale - min_channel_amp_scale) + min_channel_amp_scale
    
    else: 
        scales = torch.rand(batch_size, 1, (num_channels // 2), device=features.device) * (max_channel_amp_scale - min_channel_amp_scale) + min_channel_amp_scale
        scales = scales.repeat(1,1,2)

    # Create mask for non-padded timesteps: (batch_size, seq_len, 1)
    time_indices = torch.arange(seq_len, device=features.device).unsqueeze(0)  # (1, seq_len)
    valid_mask = time_indices < n_time_steps.unsqueeze(1)  # (batch_size, seq_len)
    valid_mask = valid_mask.unsqueeze(2)  # (batch_size, seq_len, 1) for broadcasting
    
    # Apply scaling to all features
    scaled_features = features * scales
    
    # Only keep scaled values for valid timesteps, preserve original for padded regions
    return torch.where(valid_mask, scaled_features, features)    


def trial_amplitude_scaling(features, n_time_steps, data_augmentations):
    """
    Apply random amplitude scaling to each trial in a batch
    
    Args:
        features: (batch_size, seq_len, num_channels) neural data
        n_time_steps: (batch_size,) non-padded sequence lengths 

        data_augmentations: dict containing: 
            max_trial_amp_scale: float, maximum scaling factor
            min_trial_amp_scale: float, minimum scaling factor
    
    Returns:
        Scaled features 
    """

    batch_size, seq_len, _ = features.shape
    max_trial_amp_scale = data_augmentations['max_trial_amp_scale']
    min_trial_amp_scale = data_augmentations['min_trial_amp_scale']

    # Generate random scale factors for each channel in each trial: (batch_size, 1, 1)
    scales = torch.rand(batch_size, 1, 1, device=features.device) * (max_trial_amp_scale - min_trial_amp_scale) + min_trial_amp_scale
    
    # Create mask for non-padded timesteps: (batch_size, seq_len, 1)
    time_indices = torch.arange(seq_len, device=features.device).unsqueeze(0)  # (1, seq_len)
    valid_mask = time_indices < n_time_steps.unsqueeze(1)  # (batch_size, seq_len)
    valid_mask = valid_mask.unsqueeze(2)  # (batch_size, seq_len, 1) for broadcasting
    
    # Apply scaling to all features
    scaled_features = features * scales
    
    # Only keep scaled values for valid timesteps, preserve original for padded regions
    return torch.where(valid_mask, scaled_features, features)    


def array_amplitude_scaling(features, n_time_steps, data_augmentations):
    """
    Apply random amplitude scaling to each array in each trial in a batch
    
    Args:
        features: (batch_size, seq_len, num_channels) neural data
        n_time_steps: (batch_size,) non-padded sequence lengths 

        data_augmentations: dict containing: 
            max_array_amp_scale: float, maximum scaling factor
            min_array_amp_scale: float, minimum scaling factor
            num_arrays : how many arrays in data 
            sbp_only: (bool) whether the features are only sbp, since both sbp and tx should be scaled by same amount for a given array
            num_channels_per_array: how many channels per array

    Returns:
        Scaled features 
    """

    batch_size, seq_len, _ = features.shape
    max_array_amp_scale = data_augmentations['max_array_amp_scale']
    min_array_amp_scale = data_augmentations['min_array_amp_scale']
    num_arrays = data_augmentations['num_arrays']
    sbp_only = data_augmentations['sbp_only']
    num_channels_per_array = data_augmentations['num_channels_per_array']
    
    # Generate a random scale for each array for each trial
    scales = torch.rand((batch_size, 1, num_arrays), device = features.device) * (max_array_amp_scale - min_array_amp_scale) + min_array_amp_scale

    # Repeat each scale for each channel
    scales = torch.repeat_interleave(scales, num_channels_per_array, dim = -1)

    # If using tx and sbp, duplicate scales so each both features for an array are scaled the same
    if not sbp_only:
        scales = scales.repeat(1,1,2)
    
    # Create mask for non-padded timesteps: (batch_size, seq_len, 1)
    time_indices = torch.arange(seq_len, device=features.device).unsqueeze(0)  # (1, seq_len)
    valid_mask = time_indices < n_time_steps.unsqueeze(1)  # (batch_size, seq_len)
    valid_mask = valid_mask.unsqueeze(2)  # (batch_size, seq_len, 1) for broadcasting
    
    # Apply scaling to all features
    scaled_features = features * scales
    
    # Only keep scaled values for valid timesteps, preserve original for padded regions
    return torch.where(valid_mask, scaled_features, features)    



def apply_pre_batch_training_augmentations(features, data_augmentations):
    '''
    Apply training data augmentations to single trials before trials are batched and zero-padded

    Args: 
        features: tensor(seq_len, num_channels)
        n_time_steps: int

        data_augmentations: dict - must contain:
            apply_random_cut: (bool) 
            max_random_cut_start: (int) - max number of timesteps that can be cut from trial start 
            min_random_cut_start: (int) - min number of timesteps that will be cut from trial start
            max_random_cut_end: (int) - max number of timesteps that can be cut from trial end
            max_random_cut_end: (int) - min number of timesteps that will be cut from trial end
    '''
    if data_augmentations['apply_random_cut']:
        features = random_cut(features, data_augmentations)

    return features

def apply_post_batch_training_augmentations(features, n_time_steps, data_augmentations): 
    '''
    Apply training data augmentations to a batch of trials after trials are batched and zero-padded

    Args: 
        features: tensor(batch_size, seq_len, num_channels)
        n_time_steps: tensor (batch_size, )

        data_augmentations: dict - must contain:

    '''

    # Zero out a random percent of channels from each trial in a batch 
    if data_augmentations['apply_channel_zeroing']:
        features = channel_zeroing(features, data_augmentations)
    
    # Apply random amplitude scaling to each channel in each trial in a batch 
    if data_augmentations['apply_channel_amp_scaling']:
        features = channel_amplitude_scaling(features, n_time_steps, data_augmentations)

    # Apply random amplitude scaling to each array in each trial in a batch 
    if data_augmentations['apply_array_amp_scaling']:
        features = array_amplitude_scaling(features, n_time_steps, data_augmentations) 

    # Apply random trial scaling to each trial in a batch 
    if data_augmentations['apply_trial_amp_scaling']:
        features = array_amplitude_scaling(features, n_time_steps, data_augmentations)

    # add static gain noise 
    batch_size, _, channels = features.shape
    if data_augmentations['static_gain_std'] > 0:
        warp_mat = torch.tile(torch.unsqueeze(torch.eye(channels, device=features.device), dim = 0), (batch_size, 1, 1))
        warp_mat += torch.randn_like(warp_mat, device=features.device) * data_augmentations['static_gain_std']

        features = torch.matmul(features, warp_mat)

    # add white noise
    if data_augmentations['white_noise_std'] > 0:
        features += torch.randn(features.shape, device=features.device) * data_augmentations['white_noise_std']

    # add constant offset noise 
    if data_augmentations['constant_offset_std'] > 0:
        features += torch.randn((batch_size, 1, channels), device=features.device) * data_augmentations['constant_offset_std']

    # add random walk noise
    if data_augmentations['random_walk_std'] > 0:
        features += torch.cumsum(torch.randn(features.shape, device=features.device) * data_augmentations['random_walk_std'], dim =data_augmentations['random_walk_axis'])

    return features, n_time_steps

def apply_time_mask(x, n_time_steps, max_mask_pct, min_num_masks, max_num_masks, mask_token):

    """
    Fully vectorized SpecAugment-style time masking (no loops at all).
    
    Args:
        x: (B, P, D) input tensor
        n_time_masks: (B,) valid lengths in timepoints
        max_mask_pct: (float) max percent of data that each mask can cover as a percentage of n_time_steps
        min_num_masks: (int) min number of contiguous masks that can be applied per sample
        max_num_masks: (int) max number of contiguous masks that can be applied per sample

    Returns:
        x_masked: (B, P, D) with masked patches
    """
    B, P, _ = x.shape
    device = x.device
    
    max_mask_lens = (max_mask_pct * n_time_steps).long()  # (B,)

    if min_num_masks != max_num_masks:
        # Randomly select num_masks (same for all trials in this batch)
        num_masks = np.random.randint(min_num_masks, max_num_masks)
    else:
        num_masks = min_num_masks

    # Repeat B num_masks times to simulate multiple masks per sample
    B_rep = B * num_masks

    # Expand inputs for vectorized masking
    # repeat_interleave works like tile, so values corresponding to the same batch are next to each other
    valid_lens_rep = n_time_steps.repeat_interleave(num_masks)            # (B * num_masks,)
    max_mask_lens_rep = max_mask_lens.repeat_interleave(num_masks)      # (B * num_masks,)

    t = (torch.rand(B_rep, device=device) * (max_mask_lens_rep + 1).float()).floor().long()  # (B * num_masks,)
        
    max_start = (valid_lens_rep - t + 1).clamp(min=1)

    t0 = (torch.rand(B_rep, device=device) * max_start.float()).floor().long()               # (B * num_masks,)

    # Build the global mask (B, P)
    arange = torch.arange(P, device=device).unsqueeze(0)       # (1, P)
    t0_exp = t0.unsqueeze(1)                                   # (B_rep, 1)
    t1_exp = (t0 + t).unsqueeze(1)                             # (B_rep, 1)
    mask_chunks = (arange >= t0_exp) & (arange < t1_exp)       # (B_rep, P)
    
    # Get index of sample in batch for each mask chunk
    batch_idx = torch.arange(B, device=device).repeat_interleave(num_masks)  # (B * num_masks,)

    # Now scatter all the masks into the full mask (B, P)
    patch_idx = mask_chunks.nonzero(as_tuple=False)  # (N_masked, 2)
    b_indices = batch_idx[patch_idx[:, 0]]           # (N_masked,)
    p_indices = patch_idx[:, 1]                      # (N_masked,)

    mask = torch.zeros(B, P, dtype=torch.bool, device=device)
    mask[b_indices, p_indices] = True
    
    # Apply the mask
    x_masked = x.clone()

    x_masked[mask] = mask_token

    return x_masked

def apply_channel_mask(
    x: torch.Tensor, 
    mask_batch: torch.Tensor, 
    mask_channel: torch.Tensor,
    mask_token: torch.Tensor) -> torch.Tensor: 
    """
    x : torch tensor of shape (B, T, C)
    mask_bool : (B,) shape boolean. 1 = mask, 0 = no mask 
    mask_channel : (C,) shape boolean. 1 = mask, 0 = no mask 
    mask_token : (C,) token values
    """
    B, T, C = x.shape
    device, dtype = x.device, x.dtype

    # Channel selection 
    mask_channel = torch.tensor(mask_channel, dtype=torch.bool, device=device)
    mask_channel = mask_channel.view(1, 1, C).expand(B, T, C)
    mask_batch   = mask_batch.view(B, 1, 1).expand(B, T, 1)

    # Final mask 
    final_mask = mask_channel & mask_batch

    token = mask_token.view(1, 1, C).expand(B, T, C)
    return torch.where(final_mask, token, x)