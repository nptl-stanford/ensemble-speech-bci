import torch 
from torch import nn

class GRUDecoder(nn.Module): 
    '''
    Defines the GRU decoder

    This class combines day-specific input layers, a GRU, and an output classification layer
    '''
    def __init__(self, cfg):
        '''
        neural_dim    (int)    - number of channels in a single timestep (e.g. 512)
        n_units       (int)    - number of hidden units in each recurrent layer - equal to the size of the hidden state
        n_days        (int)    - number of days in the dataset
        n_classes     (int)    - number of classes 
        rnn_dropout   (float)  - percentage of units to droupout during training
        input_dropout (float)  - percentage of input units to dropout during training
        n_layers      (int)    - number of recurrent layers 
        patch_size    (int)    - the number of timesteps to concat on initial input layer - a value of 0 will disable this "input concat" step 
        patch_stride  (int)    - the number of timesteps to stride over when concatenating initial input 
        '''
        super(GRUDecoder, self).__init__()
        
        self.neural_dim    = cfg.dataset.neural_dim 
        self.n_units       = cfg.model.n_units 
        self.n_classes     = cfg.dataset.n_classes
        self.n_layers      = cfg.model.n_layers 
        self.n_days        = len(cfg.dataset.sessions)
        self.bidirectional = cfg.model.get("bidirectional", False)

        self.input_dropout = cfg.model.input_layer_dropout
        self.rnn_dropout   = cfg.model.rnn_dropout
        self.out_dropout   = cfg.model.get("output_layer_dropout", 0.0)
        
        self.patch_size    = cfg.model.patch_size
        self.patch_stride  = cfg.model.patch_stride

        self.modified_rnn  = cfg.model.get("modified_rnn", False)
        self.learnable_hidden_states = cfg.model.get("learnable_hidden_states", True)

        # Parameters for the day-specific input layers
        self.day_layer_activation = nn.Softsign() # basically a shallower tanh 

        # Set weights for day layers to be identity matrices so the model can learn its own day-specific transformations
        self.day_weights = nn.ParameterList(
            [nn.Parameter(torch.eye(self.neural_dim, self.neural_dim)) for _ in range(self.n_days)]
        )
        self.day_biases = nn.ParameterList(
            [nn.Parameter(torch.zeros(1, self.neural_dim)) for _ in range(self.n_days)]
        )

        # In the modified baseline, dropout is applied before day normalization 
        if self.modified_rnn:
            self.coordinated_dropout = nn.Dropout(self.input_dropout)
        else: 
            self.day_layer_dropout = nn.Dropout(self.input_dropout)
        
        self.input_size = self.neural_dim

        # If we are using "strided inputs", then the input size of the first recurrent layer will actually be in_size * patch_size
        if self.patch_size > 0:
            self.input_size *= self.patch_size

        self.gru = nn.GRU(
            input_size = self.input_size,
            hidden_size = self.n_units,
            num_layers = self.n_layers,
            dropout = self.rnn_dropout, 
            batch_first = True, # The first dim of our input is the batch dim
            bidirectional = self.bidirectional,
        )

        self.n_directions = 2 if self.bidirectional else 1
        self.head_size = self.n_units * 2 if self.bidirectional else self.n_units

        # Linderman lab GRU uses an expanded head
        if self.modified_rnn: 
            self.out = nn.Sequential(
                nn.LayerNorm(self.head_size),
                nn.Dropout(p=self.out_dropout),
                nn.Linear(self.head_size, self.head_size), 
                nn.SiLU(),
                nn.LayerNorm(self.head_size),
                nn.Dropout(p=self.out_dropout),
                nn.Linear(self.head_size, self.head_size), 
                nn.SiLU(),
                nn.Dropout(p=self.out_dropout), 
                nn.Linear(self.head_size, self.n_classes)
            )
        else: 
            self.out = nn.Linear(self.head_size, self.n_classes)
            nn.init.xavier_uniform_(self.out.weight)

        # Learnable initial hidden states
        if self.learnable_hidden_states: 
            self.h0 = nn.Parameter(nn.init.xavier_uniform_(torch.zeros(1, 1, self.n_units)))

        # create mask token for input time masking
        if cfg.dataset.data_augmentations.get('create_time_mask_token', False):
            if cfg.dataset.data_augmentations.get('learnable_time_mask_token', True):
                print("Creating learnable mask token for input time masking")
                self.time_mask_token = nn.Parameter(torch.randn(cfg.dataset.neural_dim))
            else: 
                print("Creating nonlearnable (zeros) mask token for input time masking")
                self.time_mask_token = nn.Parameter(torch.zeros(cfg.dataset.neural_dim), requires_grad=False)

        if cfg.dataset.data_augmentations.get('apply_input_channel_masking', False): 
            # initialize shape 
            self.mask_hemisphere_channels = torch.zeros(cfg.dataset.neural_dim, dtype=torch.bool)
            self.channels_to_mask = [i for i in range(cfg.dataset.neural_dim) if i in cfg.dataset.data_augmentations['channels_to_mask']]
            self.mask_hemisphere_channels[self.channels_to_mask] = True
            if cfg.dataset.data_augmentations['learnable_channel_mask_token']: 
                print("Creating learnable mask token for input channel masking")
                self.channel_mask_token = nn.Parameter(torch.randn(cfg.dataset.neural_dim))
            else: 
                self.channel_mask_token = nn.Parameter(torch.zeros(cfg.dataset.neural_dim), requires_grad=False)

    def reset_input_layers(self, cfg): 
        self.day_weights = nn.ParameterList(
            [nn.Parameter(torch.eye(cfg.dataset.neural_dim, cfg.dataset.neural_dim)) for _ in range(len(cfg.dataset.sessions))]
        )
        self.day_biases = nn.ParameterList(
            [nn.Parameter(torch.zeros(1, cfg.dataset.neural_dim)) for _ in range(len(cfg.dataset.sessions))]
        )

    def forward(self, x, day_idx, states=None, return_state=False, return_intermediate=False): 
        '''
        x        (tensor)  - batch of examples (trials) of shape: (batch_size, time_series_length, neural_dim)
        day_idx  (tensor)  - tensor which is a list of day indexs corresponding to the day of each example in the batch x. 
        '''
        # If we are using the modified rnn, we apply dropout to the raw inputs 
        if self.input_dropout > 0 and self.modified_rnn:
            x = self.coordinated_dropout(x)

        # Apply day-specific layer to (hopefully) project neural data from the different days to the same latent space
        day_weights = torch.stack([self.day_weights[i] for i in day_idx], dim=0)
        day_biases = torch.cat([self.day_biases[i] for i in day_idx], dim=0).unsqueeze(1)

        x = torch.einsum("btd,bdk->btk", x, day_weights) + day_biases
        x = self.day_layer_activation(x)

        # Apply dropout to the ouput of the day specific layer
        if self.input_dropout > 0 and not self.modified_rnn:
            x = self.day_layer_dropout(x)

        # (Optionally) Perform input concat operation
        if self.patch_size > 0: 
  
            x = x.unsqueeze(1)                      # [batches, 1, timesteps, feature_dim]
            x = x.permute(0, 3, 1, 2)               # [batches, feature_dim, 1, timesteps]
            
            # Extract patches using unfold (sliding window)
            x_unfold = x.unfold(3, self.patch_size, self.patch_stride)  # [batches, feature_dim, 1, num_patches, patch_size]
            
            # Remove dummy height dimension and rearrange dimensions
            x_unfold = x_unfold.squeeze(2)           # [batches, feature_dum, num_patches, patch_size]
            x_unfold = x_unfold.permute(0, 2, 3, 1)  # [batches, num_patches, patch_size, feature_dim]

            # Flatten last two dimensions (patch_size and features)
            x = x_unfold.reshape(x.size(0), x_unfold.size(1), -1) 
        
        # Determine initial hidden states
        if states is None:
            if self.learnable_hidden_states: 
                states = self.h0.expand(
                    self.n_layers * self.n_directions, 
                    x.shape[0], 
                    self.n_units
                ).contiguous()
            else: 
                states = torch.zeros(
                    self.n_layers * self.n_directions,
                    x.size(0),
                    self.n_units,
                    device=x.device,
                ).requires_grad_()

        # Pass input through RNN 
        if self.learnable_hidden_states: 
            output, hidden_states = self.gru(x, states)
        else: 
            output, _ = self.gru(x, states.detach())

        # Compute logits
        logits = self.out(output)
        
        if return_state:
            return logits, hidden_states
        
        return logits
        