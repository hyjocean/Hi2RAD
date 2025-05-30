import torch 
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence, unpad_sequence
from ray.rllib.models.torch.torch_modelv2 import TorchModelV2
from ray.rllib.policy.rnn_sequencing import add_time_dimension
import numpy as np
import gymnasium as gym
def layer_init(layer: nn.Module, std: float = np.sqrt(2), bias_const: float = 0.0) -> nn.Module:
    """Initialize neural network layer weights and biases.

    Uses orthogonal initialization for weights and constant initialization for biases.
    This initialization method helps train deep neural networks by controlling weight
    variance to prevent gradient vanishing or explosion.

    Args:
        layer (nn.Module): Neural network layer to initialize
        std (float, optional): Standard deviation for weight initialization. Defaults to sqrt(2).
        bias_const (float, optional): Constant value for bias initialization. Defaults to 0.0.

    Returns:
        nn.Module: Initialized neural network layer
    """
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer

def normalized_columns_initializer(std: float = 1.0):
    """Create a function for weight initialization.

    Returns an initializer function that generates weights using a normal distribution
    and performs column normalization to ensure each column has the specified L2 norm
    standard deviation.

    Args:
        std (float, optional): Target standard deviation. Defaults to 1.0.

    Returns:
        Callable: Weight initialization function
    """
    def _initializer(shape, dtype=None, partition_info=None):
        out = np.random.randn(*shape).astype(np.float32)
        out *= std / np.sqrt(np.square(out).sum(axis=0, keepdims=True))
        return torch.tensor(out)
    return _initializer

class ActorNet(TorchModelV2, nn.Module):
    def __init__(
        self,
        obs_space: gym.spaces.Space,
        action_space: gym.spaces.Space,
        num_outputs: int,
        model_config,
        name: str,
    ):
        """Initialize the ActorNet network.

        This is a CNN and LSTM-based Actor network for multi-agent reinforcement learning tasks.
        The network architecture includes: CNN for processing spatial features, LSTM for handling
        temporal information, and multiple output heads for policy, value, blocking prediction,
        and other tasks.

        Args:
            obs_space (gym.spaces.Space): Observation space
            action_space (gym.spaces.Space): Action space
            num_outputs (int): Output dimension (number of actions)
            model_config: Model configuration dictionary
            name (str): Model name
        """
        TorchModelV2.__init__(
            self, obs_space, action_space, num_outputs, model_config, name
        )
        nn.Module.__init__(self)

        self.full_obs_space = getattr(obs_space, "original_space", obs_space)
        self.map_space = self.full_obs_space['maps']
        self.goal_vector_space = self.full_obs_space['goal_vector']

        n_input_channels = self.map_space.shape[0]
        Height_Width = self.map_space.shape[-1]
        self.num_outputs = num_outputs

        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels=n_input_channels, out_channels=512//4, kernel_size=3, stride=1, padding="same"),
            nn.LayerNorm([512//4, Height_Width, Height_Width]),  # 添加层归一化
            nn.LeakyReLU(),
            nn.Conv2d(in_channels=512//4, out_channels=512//4, kernel_size=3, stride=1, padding="same"),
            nn.LayerNorm([512//4, Height_Width, Height_Width]),  # 添加层归一化
            nn.LeakyReLU(),
            nn.Conv2d(in_channels=512//4, out_channels=512//4, kernel_size=3, stride=1, padding="same"),
            nn.LayerNorm([512//4, Height_Width, Height_Width]),  # 添加层归一化
            nn.LeakyReLU(),
            nn.MaxPool2d(kernel_size=2), # (1,128,6,6)
            nn.Conv2d(in_channels=512//4, out_channels=512//2, kernel_size=3, stride=1, padding="same"),
            nn.LayerNorm([512//2, Height_Width//2, Height_Width//2]),  # 添加层归一化
            nn.LeakyReLU(),
            nn.Conv2d(in_channels=512//2, out_channels=512//2, kernel_size=3, stride=1, padding="same"),
            nn.LayerNorm([512//2, Height_Width//2, Height_Width//2]),  # 添加层归一化
            nn.LeakyReLU(),
            nn.Conv2d(in_channels=512//2, out_channels=512//2, kernel_size=3, stride=1, padding="same"),
            nn.LayerNorm([512//2, Height_Width//2, Height_Width//2]),  # 添加层归一化
            nn.LeakyReLU(),
            nn.MaxPool2d(kernel_size=2), # (1,128,4,4)
            nn.Conv2d(in_channels=512//2, out_channels=512-12, kernel_size=2, stride=1, padding="valid"),
            nn.Flatten(),
            nn.LayerNorm([512-12]),  # 添加层归一化
            nn.LeakyReLU(),
        )
        
        Height_Width = (Height_Width//4 - 2 +2*0)//1 + 1 # 4 因为两个maxpool
        out_size = (512-12) * Height_Width * Height_Width
        self.cnn_linear = nn.Linear(out_size, 500)
        self.goal_layer = nn.Linear(self.goal_vector_space.shape[-1], 12)

        self.hnn = nn.Sequential(
            nn.Linear(512, 512),
            nn.Dropout(0.5),
            nn.Linear(512, 512),
            nn.Dropout(0.7),
        )
        self.hrelu = nn.ReLU()

        self.lstm = nn.LSTM(input_size=512, hidden_size=512, batch_first=True, )

        self.policy_layer = nn.Linear(512, self.num_outputs) # 5 action_size
        self.policy_soft = nn.Softmax(dim=-1)
        self.policy_sig = nn.Sigmoid()
        self.value_layer = nn.Linear(512, 1)
        self.blocking_layer = nn.Sequential(nn.Linear(512, 1), nn.Sigmoid())
        self.on_goal = nn.Sequential(nn.Linear(512, 1), nn.Sigmoid())    
        self._init_params()
    def _init_params(self):
        """Initialize network parameters.

        Initialize different parts of the network using different initialization methods:
        - CNN layers use Xavier uniform initialization
        - Policy layer uses orthogonal initialization with gain adjusted by number of actions
        - Value layer, blocking layer, and goal layer use orthogonal initialization
        """
        for ly in self.cnn:
            if hasattr(ly, 'weight') and isinstance(ly, nn.Conv2d):
                nn.init.xavier_uniform_(ly.weight)  
            else:
                continue
        nn.init.xavier_uniform_(self.goal_layer.weight)

        nn.init.orthogonal_(self.policy_layer.weight, gain=1./self.num_outputs)
        nn.init.orthogonal_(self.value_layer.weight)
        nn.init.orthogonal_(self.blocking_layer[0].weight)
        nn.init.orthogonal_(self.on_goal[0].weight)

    def forward(self, input_dict, state, seq_lens):
        """Forward propagation function.

        Process input data and generate action probability distribution and new state.

        Args:
            input_dict (dict): Input dictionary containing:
                - obs: Observation data with map features and goal vector
                - other RLlib related information
            state (List[torch.Tensor]): LSTM hidden states [h, c]
            seq_lens (torch.Tensor): Sequence lengths

        Returns:
            Tuple[torch.Tensor, List[torch.Tensor]]: 
                - Action probability distribution
                - New LSTM states
        """

        maps        = input_dict["obs"]['maps'] # [B, 4,10,10]
        goal_vector = input_dict["obs"]['goal_vector'] # [B, 1, 3]
        

        flat     = self.cnn_linear(self.cnn(maps.reshape(-1, *self.map_space.shape))) # [B, 500]
        goal_out = self.goal_layer(goal_vector.squeeze(-2)) # [B, 1, 12]
        x        = torch.cat([flat, goal_out.reshape(-1, 12)], dim=1)
        hid      = self.hrelu(self.hnn(x)+x) # [B, 512]

        sequences = [hid[start:start+length] for start, length in zip(torch.cumsum(torch.cat((torch.tensor([0]).to(seq_lens.device), seq_lens[:-1])), dim=0), seq_lens)]
        padded_sequences = pad_sequence(sequences, batch_first=True)
        inputs = pack_padded_sequence(padded_sequences, seq_lens, batch_first=True, enforce_sorted=False)

        # self.time_major = self.model_config.get("_time_major", False)
        # inputs          = add_time_dimension(
        #                                     hid,
        #                                     seq_lens   = seq_lens,
        #                                     framework  = "torch",
        #                                     time_major = self.time_major,)

        x, state = self.lstm(inputs, [state[0].permute(1,0,2), state[1].permute(1,0,2)])
        x, sql   = pad_packed_sequence(x, batch_first=True)
        x        = torch.concatenate([x_[:length] for x_, length in zip(x, seq_lens)])
        x        = x.reshape(-1, 512)
        # state = [state_c[:, :1, :].squeeze(0), state_h[:, :1, :].squeeze(0)]

        policy_layer = self.policy_layer(x)
        policy       = self.policy_soft(policy_layer)
        policy_sig   = self.policy_sig(policy_layer)
        self._value  = self.value_layer(x).squeeze(-1)
        blocking     = self.blocking_layer(x)
        on_goal      = self.on_goal(x)
        return policy, [state[0], state[1]]

    def get_initial_state(self):
        """Get initial LSTM states.

        Returns:
            List[torch.Tensor]: Initial LSTM hidden and cell states,
                              each state has shape [1, 512]
        """
        return [ torch.zeros(size=(1,512), dtype=torch.float32),
                 torch.zeros(size=(1,512), dtype=torch.float32), ]
    
    def value_function(self):
        """Get value estimate for current state.

        Returns:
            torch.Tensor: State value estimate
        """
        return self._value