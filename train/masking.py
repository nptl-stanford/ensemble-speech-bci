from operator import ge
import torch 

# Creates a non_causal attention mask to prevent attending to padding timesteps 
def create_noncausal_attention_mask(sequence_lengths):
    '''
    sequence_lengths: tensor (batch_size, ) length of non_padded timeseries for each trial
    '''

    max_length = torch.max(sequence_lengths).item()

    batch_size = sequence_lengths.size(0)
    
    # Create a mask for valid key positions (columns)
    # Shape: [batch_size, max_length]
    key_mask = torch.arange(max_length, device=sequence_lengths.device).expand(batch_size, max_length)
    key_mask = key_mask < sequence_lengths.unsqueeze(1)
    
    # Expand key_mask to [batch_size, 1, 1, max_length]
    # This will be broadcast across all query positions
    key_mask = key_mask.unsqueeze(1).unsqueeze(1)
    
    # Create the attention mask of shape [batch_size, 1, max_length, max_length]
    # by broadcasting key_mask across all query positions
    attention_mask = key_mask.expand(batch_size, 1, max_length, max_length)
    
    # Convert boolean mask to float mask:
    # - True (valid key positions) -> 0.0 (no change to attention scores)
    # - False (padding key positions) -> -inf (will become 0 after softmax)
    attention_mask_float = torch.where(attention_mask, 
                                    True,
                                    False)
    
    return attention_mask_float


# Creates a causal attention mask 
def create_causal_attention_mask(sequence_lengths, look_ahead = 0):
    '''
    Creates a causal attention mask to prevent attending to future timesteps.
    
    Args:
        sequence_lengths: tensor (batch_size, ) length of non_padded timeseries for each trial
        look_ahead: number of future timesteps that a timesteps can see. i can see timesteps [0... i + look_ahead] 

    
    Returns:
        torch.Tensor: Causal attention mask of shape [batch_size, 1, max_length, max_length]
                     True = can attend to this position
                     False = cannot attend to this position (future timesteps)
    '''
    
    max_length = torch.max(sequence_lengths).item()
    batch_size = sequence_lengths.size(0)
    
    # Create causal mask (lower triangular matrix)
    # Shape: [max_length, max_length]
    # True = can attend (current and past positions)
    # False = cannot attend (future positions)
    causal_mask = torch.tril(torch.ones(max_length, max_length, dtype=torch.bool, device=sequence_lengths.device), diagonal = look_ahead)
    
    # Expand to [batch_size, 1, max_length, max_length]
    # The second dimension (1) is for the number of heads (dummy dimension)
    attention_mask = causal_mask.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, max_length, max_length)
    
    return attention_mask


def get_timesteps_to_mask(adjusted_lens, num_masks, max_mask_pct):
    
    """
    adjusted_lens: tensor (batch_size, )

    num_masks: number of contiguous masks to create 
    max_mask_pct: max length that any one mask can be (as a % of adjusted_len)
    """

    batch_size = adjusted_lens.shape[0]
    seq_len = torch.max(adjusted_lens).item()
    device = adjusted_lens.device

    max_mask_lens = (max_mask_pct * adjusted_lens).long()  # (B,)

    # Repeat B num_masks times to simulate multiple masks per sample
    B_rep = batch_size * num_masks

    # Expand inputs for vectorized masking
    # repeat_interleave works like tile, so values corresponding to the same batch are next to each other
    valid_lens_rep = adjusted_lens.repeat_interleave(num_masks)            # (B * num_masks,)
    max_mask_lens_rep = max_mask_lens.repeat_interleave(num_masks)      # (B * num_masks,)


    t = (torch.rand(B_rep, device=device) * (max_mask_lens_rep + 1).float()).floor().long()  # (B * num_masks,)
        
    max_start = (valid_lens_rep - t + 1).clamp(min=1)
   
    t0 = (torch.rand(B_rep, device=device) * max_start.float()).floor().long()               # (B * num_masks,)

    # Build the global mask (B, P)
    arange = torch.arange(seq_len, device=device).unsqueeze(0)       # (1, P)
    t0_exp = t0.unsqueeze(1)                                   # (B_rep, 1)
    t1_exp = (t0 + t).unsqueeze(1)                             # (B_rep, 1)
    mask_chunks = (arange >= t0_exp) & (arange < t1_exp)       # (B_rep, P)
    
    # Get index of sample in batch for each mask chunk
    batch_idx = torch.arange(batch_size, device=device).repeat_interleave(num_masks)  # (B * num_masks,)

    # Now scatter all the masks into the full mask (B, P)
    patch_idx = mask_chunks.nonzero(as_tuple=False)  # (N_masked, 2)
    b_indices = batch_idx[patch_idx[:, 0]]           # (N_masked,)
    p_indices = patch_idx[:, 1]                      # (N_masked,)

    mask = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=device)
    mask[b_indices, p_indices] = True
    
    return mask

def create_time_masked_attention_mask(sequence_lengths, num_masks, max_mask_pct, causal = True):
    '''
    Creates causal attention mask

    Also masks out certain timesteps in a timeseries. 

    Requires: 
    - num masks: int - how many contiguous masks to apply to each trial 
    '''

    attention_mask = None

    if causal: 
        attention_mask = create_causal_attention_mask(sequence_lengths)
    else: 
        attention_mask = create_noncausal_attention_mask(sequence_lengths)

    timesteps_to_mask = get_timesteps_to_mask(sequence_lengths, num_masks, max_mask_pct)
    timesteps_to_mask_expanded = timesteps_to_mask.unsqueeze(1).unsqueeze(1)
    time_masked_attention_mask = torch.where(timesteps_to_mask_expanded, 
                                   torch.zeros_like(attention_mask, dtype=torch.bool),
                                   attention_mask)
    
    return time_masked_attention_mask
    


def make_pad_mask(
    lengths: torch.Tensor,
    max_len: int = 0,
    pad_left: bool = False,
) -> torch.Tensor:
    """
    Args:
      lengths:
        A 1-D tensor containing sentence lengths.
      max_len:
        The length of masks.
      pad_left:
        If ``False`` (default), padding is on the right.
        If ``True``, padding is on the left.
    Returns:
      Return a 2-D bool tensor, where masked positions
      are filled with `True` and non-masked positions are
      filled with `False`.

    >>> lengths = torch.tensor([1, 3, 2, 5])
    >>> make_pad_mask(lengths)
    tensor([[False,  True,  True,  True,  True],
            [False, False, False,  True,  True],
            [False, False,  True,  True,  True],
            [False, False, False, False, False]])
    """
    assert lengths.ndim == 1, lengths.ndim
    max_len = max(max_len, lengths.max())
    n = lengths.size(0)
    seq_range = torch.arange(0, max_len, device=lengths.device)
    expanded_lengths = seq_range.unsqueeze(0).expand(n, max_len)

    if pad_left:
        mask = expanded_lengths < (max_len - lengths).unsqueeze(1)
    else:
        mask = expanded_lengths >= lengths.unsqueeze(-1)

    return mask