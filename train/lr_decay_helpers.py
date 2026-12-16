import math

def get_step_decay_ratio(current_step, step_map):
    '''
    Returns a pre-defined ratio based on the current step 
    '''

    # Find the appropriate learning rate for the current step
    current_ratio = step_map[0][0]  # Default to first learning rate
    
    for ratio, milestone_step in step_map:
        if current_step >= milestone_step:
            current_ratio = ratio
        else:
            break

    return current_ratio

def get_cosine_decay_ratio(current_step, min_ratio, decay_steps, warmup_steps):
    '''
    Cosine decay with warmup 

    Returns number to scale original learning rate by 
    '''
    # Warmup phase
    if current_step < warmup_steps:
        return float(current_step) / float(max(1, warmup_steps))
    
    # Cosine decay phase
    if current_step < decay_steps:
        progress = float(current_step - warmup_steps) / float(
            max(1, decay_steps - warmup_steps)
        )
        cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
        # Scale from 1.0 to min_lr_ratio
        return max(min_ratio, min_ratio + (1 - min_ratio) * cosine_decay)
    
    # After cosine decay is complete, maintain min_lr_ratio
    return min_ratio