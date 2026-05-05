from typing import Dict

import torch
import torch.nn.functional as F

from navsim.agents.transfuser_dino.transfuser_dino_config import TransfuserDinoConfig
from navsim.agents.transfuser.transfuser_features import BoundingBox2DIndex
from navsim.agents.transfuser.transfuser_loss import _agent_loss


def transfuser_dino_loss(
    targets: Dict[str, torch.Tensor],
    predictions: Dict[str, torch.Tensor],
    config: TransfuserDinoConfig
):
    """Loss function for TransFuser-DINO (no BEV semantic loss)."""
    
    trajectory_loss = F.l1_loss(predictions["trajectory"], targets["trajectory"])
    bev_semantic_loss = F.cross_entropy(predictions["bev_semantic_map"], targets["bev_semantic_map"].long())
    if config.detect_boxes:
        agent_class_loss, agent_box_loss = _agent_loss(targets, predictions, config)
        loss = (
            config.trajectory_weight * trajectory_loss
            + config.agent_class_weight * agent_class_loss
            + config.agent_box_weight * agent_box_loss
            + config.bev_semantic_weight * bev_semantic_loss
        )
        
        loss_dict = {
            "trajectory_loss": trajectory_loss,
            "agent_class_loss": agent_class_loss,
            "agent_box_loss": agent_box_loss,
            "bev_semantic_loss": bev_semantic_loss
        }
    else:
        loss = (
            config.trajectory_weight * trajectory_loss
            + config.bev_semantic_weight * bev_semantic_loss
        )

        loss_dict = {
            "trajectory_loss": trajectory_loss,
            "bev_semantic_loss": bev_semantic_loss
        }
    return loss, loss_dict
