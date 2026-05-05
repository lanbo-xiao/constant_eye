"""
Implements the TransFuser-DINO vision backbone.
Simple version: uses DINO backbone only, outputs DINO features.
"""

import torch
from torch import nn
from transformers import AutoModel

from navsim.agents.transfuser_dino.transfuser_dino_config import TransfuserDinoConfig


class TransfuserDinoBackbone(nn.Module):
    """Simple backbone: DINO for images only."""

    def __init__(self, config: TransfuserDinoConfig):
        super().__init__()
        self.config = config
        self._load_method = config.dino_load_method
        
        if config.load_dino:
            self._dino_backbone = self._load_dino_backbone()

    def _load_dino_backbone(self):
        """Load DINO backbone from torch hub or transformers."""
        if self._load_method == "torch_hub":
            return self._load_dino_from_torch_hub()
        elif self._load_method == "transformers":
            return self._load_dino_from_transformers()
        else:
            raise ValueError(f"Unsupported dino_load_method: {self._load_method}. Must be 'torch_hub' or 'transformers'")

    def _load_dino_from_torch_hub(self):
        """Load DINO backbone from torch hub."""
        dino_model = torch.hub.load(
            self.config.dino_repo_path,
            self.config.dino_model,
            source='local',
            weights=self.config.dino_weights_path,
        )
        if self.config.freeze_dino:
            dino_model.eval()
            for param in dino_model.parameters():
                param.requires_grad = False
        return dino_model

    def _load_dino_from_transformers(self):
        """Load DINO backbone from transformers AutoModel."""
        dino_model = AutoModel.from_pretrained(self.config.dino_transformers_path)
        if self.config.freeze_dino:
            dino_model.eval()
            for param in dino_model.parameters():
                param.requires_grad = False
        else:
            if hasattr(dino_model, 'embeddings'):
                if hasattr(dino_model.embeddings, 'mask_token'):
                    dino_model.embeddings.mask_token.requires_grad = False
        return dino_model

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Forward pass: extract DINO features from image."""
        if self._load_method == "torch_hub":
            # torch.hub format: returns dict with keys like 'x_norm_clstoken', 'x_storage_tokens', 'x_norm_patchtokens'
            if self.config.return_intermediate_layers:
                intermediate_outputs = self._dino_backbone.get_intermediate_layers(
                    image, 
                    n=[self.config.intermediate_layer_index],
                    return_class_token=True,
                    return_extra_tokens=True
                )
                
                patch_tokens, cls_token, extra_tokens = intermediate_outputs[0]
                
                dino_output = {
                    'x_norm_clstoken': cls_token,  # [B, C]
                    'x_storage_tokens': extra_tokens,  # [B, 4, C]
                    'x_norm_patchtokens': patch_tokens,  # [B, N_patches, C]
                }
            else:
                dino_output = self._dino_backbone.forward_features(image)
        elif self._load_method == "transformers":
            dino_output = self._dino_backbone(image)["last_hidden_state"]
            
            cls_token_norm = dino_output[:, 0, :]
            storage_tokens = dino_output[:, 1:5, :]
            patch_tokens_norm = dino_output[:, 5:, :]
            
            dino_output = {
                'x_norm_clstoken': cls_token_norm,  # [B, C]
                'x_storage_tokens': storage_tokens,  # [B, 4, C]
                'x_norm_patchtokens': patch_tokens_norm,  # [B, N-1, C]
            }
        else:
            raise ValueError(f"Unsupported dino_load_method: {self._load_method}")
        return dino_output
