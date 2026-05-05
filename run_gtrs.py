import hydra
from omegaconf import DictConfig
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from navsim.agents.gtrs_dense.gtrs_agent import GTRSAgent
import torch
from torch import nn
import os
from pathlib import Path
from torch.utils.data import DataLoader
from navsim.common.dataloader import MetricCacheLoader, SceneFilter, SceneLoader
from navsim.planning.training.dataset import Dataset
import numpy as np
import copy
import pickle
from dataparser import parse_raw_data
from torchvision.utils import save_image
import torch.multiprocessing as mp
import time
from gtrs_utils import project_traj_into_image
import cv2

CONFIG_PATH = "gtrs_config"
CONFIG_NAME = "gtrs_config"

# def driving_command_test(agent,features):
#     features["status_feature"][0,0,:4] = torch.tensor([1, 0, 0, 0], dtype=torch.float32).to(features["status_feature"].device)
#     traj = agent(features)["trajectory"]
#     print(features["status_feature"][0,0,:4])
#     print("Prediction1:",traj)

#     features["status_feature"][0,0,:4] = torch.tensor([0, 1, 0, 0], dtype=torch.float32).to(features["status_feature"].device)
#     traj = agent(features)["trajectory"]
#     print(features["status_feature"][0,0,:4])
#     print("Prediction2:",traj)

#     features["status_feature"][0,0,:4] = torch.tensor([0, 0, 1, 0], dtype=torch.float32).to(features["status_feature"].device)
#     traj = agent(features)["trajectory"]
#     print(features["status_feature"][0,0,:4])
#     print("Prediction3:",traj)


@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME, version_base=None)
def main(cfg: DictConfig) -> None:
    # try:
    print(OmegaConf.to_yaml(cfg))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent:GTRSAgent = instantiate(cfg.agent)
    agent.initialize()  
    agent.eval()
    agent2 = copy.deepcopy(agent)
    agent.to(device)

    if cfg.is_train:
        obs_pipe = os.path.join(cfg.output, f'obs_pipe{int(cfg.cuda_id)}')
        plan_pipe = os.path.join(cfg.output, f'plan_pipe{int(cfg.cuda_id)}')
    else:
        obs_pipe = os.path.join(cfg.output, 'obs_pipe')
        plan_pipe = os.path.join(cfg.output, 'plan_pipe')
    if not os.path.exists(obs_pipe):
        os.mkfifo(obs_pipe)
    if not os.path.exists(plan_pipe):
        os.mkfifo(plan_pipe)
        
    rl_vis_plan_pipe = os.path.join(cfg.output, 'rl_vis_plan_pipe')
    if not os.path.exists(rl_vis_plan_pipe):
        os.mkfifo(rl_vis_plan_pipe)
    print('Ready for recieving')

    output_folder = os.path.join(cfg.output, 'gtrs')
    os.makedirs(output_folder, exist_ok=True)
    # TODO  
    # vis_process_pool = []

    cnt = 0
    while True:
        with open(obs_pipe, "rb") as pipe:
            raw_data = pickle.loads(pipe.read())
            print('received')
            image_tensor, status_tensor, info, cam_param = parse_raw_data(raw_data,cfg)
            import torchvision
            image_save_path = os.path.join(output_folder, f'{cnt:04d}_cam.png')
            torchvision.utils.save_image(image_tensor, image_save_path)

        if info["timestamp"] == 0:
            agent = copy.deepcopy(agent2)
            agent.to(device)
            
        # process = mp.Process(target=save_image,
        #                                     args=(image_tensor, image_save_path))
        # vis_process_pool.append(process)
        # process.start()

        features = {}
        features["camera_feature"] = image_tensor.unsqueeze(0).to(device)  # batch size 1
        features["status_feature"] = status_tensor.to(device)
        print("status_tensor", status_tensor)
        
        prediction = agent(features)
        #TODO whether use heading of origin of like in nueroncap!!!!!
        traj = prediction["trajectory"].squeeze() # delete batch dimension
        traj = traj[:,:2]

        with open(plan_pipe, "wb") as pipe:
            traj = traj.detach().cpu().numpy()
            dist_status = prediction["dist_status"].squeeze().detach().cpu().numpy()
            selected_indices = prediction["selected_indices"].squeeze().detach().cpu().numpy()
            pipe.write(pickle.dumps((traj, dist_status, selected_indices)))
            print('traj', traj)
        cnt+=1 

        if not cfg.is_train:
            if cfg.is_rl:
                with open(rl_vis_plan_pipe, "rb") as pipe:
                    rl_traj = pickle.loads(pipe.read())
                image_vis = project_traj_into_image(rl_traj[:,:2], image_tensor,cam_param)
                image_save_path = os.path.join(output_folder, f'{cnt:04d}_cam.png')
                cv2.imwrite(image_save_path, image_vis)
            else:
                image_vis = project_traj_into_image(traj[:,:2], image_tensor,cam_param)
                image_save_path = os.path.join(output_folder, f'{cnt:04d}_cam.png')
                cv2.imwrite(image_save_path, image_vis)

    # except Exception as e:
    #     print(f"Error occurred: {e}")
    #     with open(plan_pipe, "wb") as pipe:
    #         pipe.write(pickle.dumps("error"))
    #     exit(0)
    # except KeyboardInterrupt:
    #     with open(plan_pipe, "wb") as pipe:
    #         pipe.write(pickle.dumps("KeyboardInterrupt"))
    #     exit(0)

    # agent.model.eval() 

    # image = torch.randn(1, 3, 512, 2048)
    # result = agent.model._backbone(image)
    # result shape = [1, 1024, 16, 64]

    # test = {}
    # test["camera_feature"] = torch.randn(1, 3, 512, 2048)
    # test["status_feature"] = torch.randn(1, 1, 8)
    
    # result = agent.model(test)
    # print(result["trajectory"])  
    # print(result["trajectory"].shape)



if __name__ == "__main__":
    main()
                

                
