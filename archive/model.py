import logging
from typing import List, Tuple

import torch
import torch.nn as nn
from torch import Tensor

logger = logging.getLogger(__name__)


class DuelingQNetwork(nn.Module):
    """
    Dueling DQN with Dropout layers for estimating epistemic uncertainty.
    """

    def __init__(
        self,
        input_shape: Tuple[int, int, int],
        action_dim: int,
        cnn_maps: List[int],
        cnn_kernels: List[int],
        cnn_strides: List[int],
        dense_val: List[int],
        dense_adv: List[int],
        additional_feats: int,
        dropout_p: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_shape = input_shape
        self.action_dim = action_dim

        channels, history_len, width = input_shape
        conv_layers = []
        in_ch = channels
        for out_ch, kernels, strides in zip(cnn_maps, cnn_kernels, cnn_strides):
            conv_layers.append(nn.Conv2d(in_ch, out_ch, kernel_size=(kernels, width), stride=(strides, 1)))
            conv_layers.append(nn.ReLU(inplace=True))
            conv_layers.append(nn.Dropout(p=dropout_p))
            in_ch = out_ch
        self.feature_extractor = nn.Sequential(*conv_layers)

        with torch.no_grad():
            dummy = torch.zeros(1, *input_shape)
            cnn_out = self.feature_extractor(dummy)
            flat_cnn_size = cnn_out.view(1, -1).size(1)

        mlp_input_size = flat_cnn_size + additional_feats

        # Value stream
        value_layers = []
        prev = mlp_input_size
        for units in dense_val:
            value_layers.extend([nn.Linear(prev, units), nn.ReLU(inplace=True), nn.Dropout(p=dropout_p)])
            prev = units
        value_layers.append(nn.Linear(prev, 1))
        self.value_stream = nn.Sequential(*value_layers)

        # Advantage stream
        adv_layers = []
        prev = mlp_input_size
        for units in dense_adv:
            adv_layers.extend([nn.Linear(prev, units), nn.ReLU(inplace=True), nn.Dropout(p=dropout_p)])
            prev = units
        adv_layers.append(nn.Linear(prev, action_dim))
        self.advantage_stream = nn.Sequential(*adv_layers)

        logger.info(f"Initialized DuelingQNetwork: input={input_shape}, actions={action_dim}")

    def forward(self, state: Tensor) -> Tensor:
        batch = state.size(0)
        history_flat_size = torch.prod(torch.tensor(self.input_shape)).item()
        history_part = state[:, :history_flat_size]
        extra_part = state[:, history_flat_size:]

        history_tensor = history_part.view(batch, *self.input_shape)

        features = self.feature_extractor(history_tensor)
        features_flat = features.view(batch, -1)

        combined = torch.cat([features_flat, extra_part], dim=1)

        value = self.value_stream(combined)
        advantage = self.advantage_stream(combined)
        q_value = value + (advantage - advantage.mean(dim=1, keepdim=True))
        return q_value


from gymnasium import spaces

from stable_baselines3 import PPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class CustomCNN(BaseFeaturesExtractor):
    """
    :param observation_space: (gym.Space)
    :param features_dim: (int) Number of features extracted.
        This corresponds to the number of unit for the last layer.
    """

    def __init__(self, observation_space: spaces.Box, features_dim: int = 256):
        super().__init__(observation_space, features_dim)
        # We assume CxHxW images (channels first)
        # Re-ordering will be done by pre-preprocessing or wrapper
        n_input_channels = observation_space.shape[0]
        self.cnn = nn.Sequential(
            nn.Conv2d(n_input_channels, 32, kernel_size=8, stride=4, padding=0),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=0),
            nn.ReLU(),
            nn.Flatten(),
        )

        # Compute shape by doing one forward pass
        with torch.no_grad():
            n_flatten = self.cnn(
                torch.as_tensor(observation_space.sample()[None]).float()
            ).shape[1]

        self.linear = nn.Sequential(nn.Linear(n_flatten, features_dim), nn.ReLU())

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.linear(self.cnn(observations))


from typing import Tuple, List


class DuelingFeatureExtractor(BaseFeaturesExtractor):
    """
    Feature extractor version of DuelingQNetwork for use in Stable Baselines 3.

    Keeps the same architecture: CNN → flatten → concat(extra_feats) → projection to features_dim.

    Args:
        observation_space: (spaces.Box) flattened observation vector
        input_shape: (Tuple[int, int, int]) (channels, history_len, width)
        cnn_maps, cnn_kernels, cnn_strides: CNN architecture parameters
        additional_feats: (int) number of extra (non-CNN) features concatenated to CNN output
        dense_val: (List[int]) dense layer sizes for value stream (used here as projection)
        dropout_p: (float) dropout probability
    """

    def __init__(
        self,
        observation_space: spaces.Box,
        input_shape: Tuple[int, int, int],
        cnn_maps: List[int],
        cnn_kernels: List[int],
        cnn_strides: List[int],
        dense_val: List[int],
        additional_feats: int,
        dropout_p: float = 0.1,
    ):
        # dummy value for BaseFeaturesExtractor; we'll overwrite self.features_dim later
        features_dim = dense_val[-1] if len(dense_val) > 0 else 128

        super().__init__(observation_space, features_dim=features_dim)

        self.input_shape = input_shape
        self.additional_feats = additional_feats
        channels, history_len, width = input_shape

        # ----- CNN feature extractor -----
        conv_layers = []
        in_ch = channels
        for out_ch, kernel, stride in zip(cnn_maps, cnn_kernels, cnn_strides):
            conv_layers.append(
                nn.Conv2d(in_ch, out_ch, kernel_size=(kernel, width), stride=(stride, 1))
            )
            conv_layers.append(nn.ReLU(inplace=True))
            conv_layers.append(nn.Dropout(p=dropout_p))
            in_ch = out_ch
        self.feature_extractor = nn.Sequential(*conv_layers)

        # compute output size after CNN
        with torch.no_grad():
            dummy = torch.zeros(1, *input_shape)
            cnn_out = self.feature_extractor(dummy)
            flat_cnn_size = cnn_out.view(1, -1).size(1)

        mlp_input_size = flat_cnn_size + additional_feats

        # ----- Dense projection (like value stream) -----
        layers = []
        prev = mlp_input_size
        for units in dense_val:
            layers.extend([
                nn.Linear(prev, units),
                nn.ReLU(inplace=True),
                nn.Dropout(p=dropout_p),
            ])
            prev = units
        self.mlp = nn.Sequential(*layers)
        # self.features_dim = prev  # SB3 will use this automatically

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        obs is a flat tensor: [batch, flattened_history + extra_feats]
        """
        batch = obs.size(0)
        history_flat_size = torch.prod(torch.tensor(self.input_shape)).item()

        history_part = obs[:, :history_flat_size]
        extra_part = obs[:, history_flat_size:]

        history_tensor = history_part.view(batch, *self.input_shape)
        features = self.feature_extractor(history_tensor)
        features_flat = features.view(batch, -1)

        combined = torch.cat([features_flat, extra_part], dim=1)
        out = self.mlp(combined)
        return out
