from __future__ import annotations

import torch
from torch import nn


class RadianceField(nn.Module):
    def __init__(
        self,
        position_dim: int,
        direction_dim: int,
        hidden_dim: int = 192,
        num_layers: int = 8,
        skip_layer: int = 4,
    ) -> None:
        super().__init__()
        self.position_dim = position_dim
        self.direction_dim = direction_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.skip_layer = skip_layer

        layers: list[nn.Module] = []
        for layer_index in range(num_layers):
            if layer_index == 0:
                in_dim = position_dim
            elif layer_index == skip_layer:
                in_dim = hidden_dim + position_dim
            else:
                in_dim = hidden_dim
            layers.append(nn.Linear(in_dim, hidden_dim))
        self.position_layers = nn.ModuleList(layers)

        self.density_layer = nn.Linear(hidden_dim, 1)
        self.feature_layer = nn.Linear(hidden_dim, hidden_dim)
        self.color_layer = nn.Sequential(
            nn.Linear(hidden_dim + direction_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 2, 3),
            nn.Sigmoid(),
        )
        self.softplus = nn.Softplus()

    def forward(self, encoded_positions: torch.Tensor, encoded_directions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = encoded_positions
        for layer_index, layer in enumerate(self.position_layers):
            if layer_index == self.skip_layer:
                hidden = torch.cat([hidden, encoded_positions], dim=-1)
            hidden = torch.relu(layer(hidden))

        sigma = self.softplus(self.density_layer(hidden).squeeze(-1))
        features = self.feature_layer(hidden)
        rgb = self.color_layer(torch.cat([features, encoded_directions], dim=-1))
        return rgb, sigma
