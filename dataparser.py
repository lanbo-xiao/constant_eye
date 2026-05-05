import torch
import pickle
import cv2
from torchvision import transforms
from PIL import Image
import numpy as np


def parse_raw_data(raw_data,cfg):
    """
    Parse the raw data received from the pipe.
    
    Args:
        raw_data (bytes): The raw data received from the pipe.
        
    Returns:
        tuple: A tuple containing the image tensor and status tensor.
    """
    camera_list = ["CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT"]
    all_image_list = []

    obs, info, cam_param = raw_data
    command_idx, velo , acc = info["command"],info["ego_velo_vector"],info["ego_acc_vector"]
    #for navsim left is [1,0,0,0], forward is [0,1,0,0], right is [0,0,1,0]
    #for uniAD left is 1, forward is 2, right is 0
    command_one_hot_list = [[0,0,1,0], [1,0,0,0], [0,1,0,0]]
    
    command_tensor = torch.tensor(command_one_hot_list[command_idx], dtype=torch.float32)
    velo_tensor, acc_tensor = torch.tensor(velo, dtype=torch.float32), torch.tensor(acc, dtype=torch.float32)
    status_tensor = torch.cat((command_tensor,velo_tensor,acc_tensor), dim=0).reshape(1,1,8)  # shape: [1, 1, 8]
    
    for cam_name in camera_list:
        img: np.array = obs['rgb'][cam_name]   #shape[450,800,3]
        all_image_list.append(img)
    image_stitched = np.concatenate(all_image_list, axis=1) 
    image_resized = cv2.resize(image_stitched,(cfg.agent.config.camera_width , cfg.agent.config.camera_height))
    image_tensor = transforms.ToTensor()(image_resized)  # shape: [3, 512, 2048]

    return image_tensor, status_tensor, info , cam_param