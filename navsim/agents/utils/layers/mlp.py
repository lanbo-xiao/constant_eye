# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

# References:
#   https://github.com/facebookresearch/dino/blob/master/vision_transformer.py
#   https://github.com/rwightman/pytorch-image-models/tree/master/timm/layers/mlp.py


from typing import Callable, Optional

from torch import Tensor, nn


class Mlp(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        act_layer: Callable[..., nn.Module] = nn.GELU,
        drop: float = 0.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias)
        self.drop = nn.Dropout(drop)

    def forward(self, x: Tensor) -> Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


import torch
import torch.nn as nn

class ResidualMLPBlock(nn.Module):
    def __init__(self, hidden_dim, dropout_rate=0.1):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Dropout(dropout_rate)
        )

    def forward(self, x):
        return x + self.block(x)

class DeepDinoProjector(nn.Module):
    def __init__(self, config, num_blocks=6):
        super().__init__()
        
        input_dim = config.dino_embed_dim
        hidden_dim = config.tf_d_model * 2
        output_dim = config.tf_d_model
        
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
        )
        
        self.deep_layers = nn.Sequential(
            *[ResidualMLPBlock(hidden_dim, dropout_rate=0.1) for _ in range(num_blocks)]
        )
        
        self.output_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, output_dim)
        )
        
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.input_proj(x)
        x = self.deep_layers(x)
        x = self.output_proj(x)
        return x


# adapter 4 model
# self._dino_proj = nn.Sequential(
    #     nn.Linear(config.dino_embed_dim, config.tf_d_model * 2),
    #     nn.LayerNorm(config.tf_d_model * 2),
    #     nn.LeakyReLU(),
    #     nn.Dropout(0.1),
    #     nn.Linear(config.tf_d_model * 2, config.tf_d_model * 2),
    #     nn.LayerNorm(config.tf_d_model * 2),
    #     nn.LeakyReLU(),
    #     nn.Dropout(0.1),
    #     nn.Linear(config.tf_d_model * 2, config.tf_d_model * 2),
    #     nn.LayerNorm(config.tf_d_model * 2),
    #     nn.LeakyReLU(),
    #     nn.Linear(config.tf_d_model * 2, config.tf_d_model),
    # )