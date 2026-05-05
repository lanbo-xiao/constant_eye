import numpy as np
import cv2
import math
import os
from pathlib import Path
from torchvision.utils import save_image
import pickle
from pyquaternion import Quaternion
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import torch

def fov2focal(fov, pixels):
    return pixels / (2 * math.tan(fov / 2))

def get_cam_intrinsics(cam_param,H=512,W=2048):
    origin_cam_intrinsics = cam_param["CAM_FRONT"]["intrinsic"]
    #divide by 3 to get the front view
    f_x = fov2focal(origin_cam_intrinsics["fovx"], origin_cam_intrinsics["W"])
    f_y = fov2focal(origin_cam_intrinsics["fovy"], origin_cam_intrinsics["H"])

    k_x = W / 3 / origin_cam_intrinsics["W"]  
    K_y = H / origin_cam_intrinsics["H"]

    cam_intrinsics = np.array([
        [f_x * k_x, 0, origin_cam_intrinsics["cx"] * k_x + W / 3],
        [0, f_y * K_y, origin_cam_intrinsics["cy"] * K_y],
        [0, 0, 1]
    ])
    return cam_intrinsics

def project_traj_into_image(traj, image, cam_param):
    """
    Project trajectory points into the image.
    
    Args:
        traj (torch.tensor): List of trajectory points, each point is a tuple (x, y). [40,2]
        image (torch.tensor): The image onto which the trajectory will be projected. [1,3,h,w]
        
    Returns:
        np.array: The image with the projected trajectory.
    """
    with open("cam_to_ego_info.pkl", 'rb') as f:
        cam_to_ego_info = pickle.load(f)
        rotation = cam_to_ego_info["rotation"]
        translation = cam_to_ego_info["translation"]
        T_cam_ego = np.eye(4)
        T_cam_ego[:3, :3] = Quaternion(rotation).rotation_matrix
        T_cam_ego[:3, 3] = translation
        T_global_cam = np.linalg.inv(T_cam_ego)
    if isinstance(traj, torch.Tensor):
        traj = traj.cpu().numpy()
    image_np = image.squeeze().permute(1,2,0).cpu().numpy().copy() * 255
    image_np = image_np.astype(np.uint8)
    image_np = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
    
    # TODO may use cam_to_ego_info
    cam_intrinsics = get_cam_intrinsics(cam_param, image_np.shape[0], image_np.shape[1])
    z_coords = np.zeros((traj.shape[0], 1))
    traj_3d = np.hstack([traj, z_coords])

    points3d_cam = np.array(
            [(T_global_cam @ np.append(p, 1))[:3] for p in traj_3d]
        )
    valid = points3d_cam[:, 2] > 0
    points_valid = points3d_cam[valid]
    for point in points_valid:
        xyz = cam_intrinsics @ point
        u,v = xyz[0] / xyz[2], xyz[1] / xyz[2]
        cv2.circle(image_np, (int(u), int(v)), 3, (0, 0, 255))
    return image_np

def vis(traj):
    repo_root = Path(os.environ.get("NAVSIM_DEVKIT_ROOT", Path(__file__).resolve().parent))
    gtrs_vocab_path = os.environ.get("GTRS_VOCAB_PATH", str(repo_root / "traj_final" / "8192.npy"))
    wote_vocab_path = os.environ.get("WOTE_VOCAB_PATH")

    gtrs_vocab = np.load(gtrs_vocab_path)
    if wote_vocab_path:
        np.load(wote_vocab_path)

    angles = np.arctan2(gtrs_vocab[:,39,0], gtrs_vocab[:,39,1])
    sorted_indices = np.argsort(angles)
    sorted_trajectories = gtrs_vocab[sorted_indices]
    print("Sorted Trajectories Shape:", sorted_trajectories.shape)  
    
    fig, ax = plt.subplots(figsize=(10, 8))
    cmap = cm.get_cmap('tab20b', 256)

    for i in range(1000):
        x = traj[i, :, 0]
        y = traj[i, :, 1]
        ax.plot(x, y, color=cmap(i), label=f'Trajectory {i}')

    ax.set_title('Visualization of 256 gtrs Trajectories')
    ax.set_xlabel('X Coordinate')
    ax.set_ylabel('Y Coordinate')

    plt.tight_layout()
    plt.savefig("test.png", bbox_inches='tight', dpi=300)
