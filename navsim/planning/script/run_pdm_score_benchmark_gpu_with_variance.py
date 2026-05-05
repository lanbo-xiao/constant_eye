import logging
import os
import pickle
import traceback
import uuid
from dataclasses import fields
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Union
import copy
import hydra
import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch.distributed as dist
from hydra.utils import instantiate
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.common.geometry.convert import relative_to_absolute_poses
from nuplan.planning.script.builders.logging_builder import build_logger
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from nuplan.planning.utils.multithreading.worker_utils import worker_map
from omegaconf import DictConfig
from torch.utils.data import DataLoader

import torch
from PIL import Image
from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import AgentInput, PDMResults, Scene, SensorConfig
from navsim.common.dataloader import MetricCacheLoader, SceneFilter, SceneLoader
from navsim.common.enums import SceneFrameType
from navsim.evaluate.pdm_score import pdm_score
from navsim.planning.script.builders.worker_pool_builder import build_worker
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import WeightedMetricIndex
from navsim.planning.training.agent_lightning_module import AgentLightningModule
from navsim.planning.training.dataset import BenchmarkDataset
from navsim.traffic_agents_policies.abstract_traffic_agents_policy import AbstractTrafficAgentsPolicy


logger = logging.getLogger(__name__)

CONFIG_PATH = "config/pdm_scoring"
CONFIG_NAME = "default_run_pdm_score_gpu"

APPEARANCE_NAMES = [
    "original",
    "carla_toy_like",
    "dappled_light",
    "dawn_sunrise",
    "digital_noise",
    "dusk_sunset",
    "heavy_rain",
    "heavy_snow",
    # "high_contrast",
    # "lens_flare",
    "light_dust",
    # "light_fog",
    # "light_rain",
    "motion_blur",
    "vintage_photo",
]


def run_pdm_score(args: List[Dict[str, Union[List[str], DictConfig]]]) -> List[pd.DataFrame]:
    """
    Helper function to run PDMS evaluation in.
    :param args: input arguments
    """
    node_id = int(os.environ.get("NODE_RANK", 0))
    thread_id = str(uuid.uuid4())
    logger.info(f"Starting worker in thread_id={thread_id}, node_id={node_id}")

    log_names = [a["log_file"] for a in args]
    tokens = [t for a in args for t in a["tokens"]]
    cfg: DictConfig = args[0]["cfg"]
    model_trajectory = args[0]['model_trajectory']

    simulator: PDMSimulator = instantiate(cfg.simulator)
    scorer: PDMScorer = instantiate(cfg.scorer)
    assert (
        simulator.proposal_sampling == scorer.proposal_sampling
    ), "Simulator and scorer proposal sampling has to be identical"

    if cfg.traffic_agents == "non_reactive":
        traffic_agents_policy: AbstractTrafficAgentsPolicy = instantiate(
            cfg.traffic_agents_policy.non_reactive, simulator.proposal_sampling
        )
    elif cfg.traffic_agents == "reactive":
        traffic_agents_policy: AbstractTrafficAgentsPolicy = instantiate(
            cfg.traffic_agents_policy.reactive, simulator.proposal_sampling
        )

    metric_cache_loader = MetricCacheLoader(Path(cfg.metric_cache_path))
    scene_filter: SceneFilter = instantiate(cfg.train_test_split.scene_filter)
    scene_filter.log_names = log_names
    scene_filter.tokens = tokens
    scene_loader = SceneLoader(
        original_sensor_path=Path(cfg.original_sensor_path),
        data_path=Path(cfg.navsim_log_path),
        scene_filter=scene_filter,
        sensor_config=SensorConfig.build_no_sensors(),
    )

    tokens_to_evaluate = sorted(list(set(scene_loader.tokens) & set(metric_cache_loader.tokens)))
    token_appearance_pairs = [
        (token, appearance, f"{token}_{appearance}")
        for token in tokens_to_evaluate
        for appearance in APPEARANCE_NAMES
    ]
    
    pdm_results: List[pd.DataFrame] = []
    
    for idx, (token, appearance, trajectory_key) in enumerate(token_appearance_pairs):
            
        logger.info(
            f"Processing scenario {idx + 1} / {len(token_appearance_pairs)} (token={token}, appearance={appearance}) in thread_id={thread_id}, node_id={node_id}"
        )
        try:
            metric_cache = metric_cache_loader.get_from_token(token)
            trajectory = model_trajectory[trajectory_key]['trajectory']
            
            GT_trajectory = metric_cache.human_trajectory
            if trajectory.poses.shape[0] == GT_trajectory.poses.shape[0]:
                traj_poses = torch.from_numpy(trajectory.poses.astype(np.float32))
                gt_traj_poses = torch.from_numpy(GT_trajectory.poses.astype(np.float32))
                traj_loss = torch.nn.functional.l1_loss(traj_poses, gt_traj_poses).item()
            else:
                traj_loss = 0
            
            score_row, ego_simulated_states = pdm_score(
                metric_cache=metric_cache,
                model_trajectory=trajectory,
                future_sampling=simulator.proposal_sampling,
                simulator=simulator,
                scorer=scorer,
                traffic_agents_policy=traffic_agents_policy,
            )
            score_row["valid"] = True
            score_row["log_name"] = metric_cache.log_name
            score_row["frame_type"] = metric_cache.scene_type
            score_row["start_time"] = metric_cache.timepoint.time_s
            end_pose = StateSE2(
                x=trajectory.poses[-1, 0],
                y=trajectory.poses[-1, 1],
                heading=trajectory.poses[-1, 2],
            )
            absolute_endpoint = relative_to_absolute_poses(metric_cache.ego_state.rear_axle, [end_pose])[0]
            score_row["endpoint_x"] = absolute_endpoint.x
            score_row["endpoint_y"] = absolute_endpoint.y
            score_row["start_point_x"] = metric_cache.ego_state.rear_axle.x
            score_row["start_point_y"] = metric_cache.ego_state.rear_axle.y
            score_row["ego_simulated_states"] = [ego_simulated_states]
            score_row["traj_loss"] = traj_loss

        except Exception:
            logger.warning(f"----------- Agent failed for token {token}, appearance {appearance}:")
            traceback.print_exc()
            score_row = pd.DataFrame([PDMResults.get_empty_results()])
            score_row["valid"] = False
            score_row["traj_loss"] = np.nan
        score_row["token"] = token
        score_row["appearance"] = appearance

        pdm_results.append(score_row)
    return pdm_results


def infer_start_adjacent_mapping(score_df: pd.DataFrame, time_gap_threshold: float = 0.55) -> Dict[str, str]:
    """
    Infers an adjacent mapping from the score_df DataFrame by start time.
    Each current-token is mapped to its previous-token if they are adjacent.
    Used to create the two-frame extended comfort score (reversed direction).

    :param score_df: DataFrame containing at least 'token', 'log_name', 'start_time'.
    :param time_gap_threshold: Maximum allowed gap (in seconds) between two frames to
                               consider them "adjacent".
    :return: Dictionary mapping each current-token to one previous-token.
    """
    adjacent_mapping: Dict[str, str] = {}
    
    # In benchmark mode, we need to deduplicate by token since each token has multiple appearances
    # We only need one row per token to infer the adjacent mapping
    has_appearance = "appearance" in score_df.columns
    if has_appearance:
        # For benchmark mode, take only one row per token (e.g., first appearance)
        # The mapping should be the same regardless of appearance
        score_df_for_mapping = score_df[score_df["frame_type"] == SceneFrameType.ORIGINAL].drop_duplicates(subset=["token"], keep="first")
    else:
        score_df_for_mapping = score_df[score_df["frame_type"] == SceneFrameType.ORIGINAL]

    for log_name, group_df in score_df_for_mapping.groupby("log_name"):
        group_df = group_df.sort_values(by="start_time").reset_index(drop=True)

        for i in range(1, len(group_df)):
            prev_row = group_df.iloc[i - 1]
            current_row = group_df.iloc[i]

            prev_token = prev_row["token"]
            current_token = current_row["token"]
            time_diff = current_row["start_time"] - prev_row["start_time"]

            if abs(time_diff) <= time_gap_threshold:
                adjacent_mapping[current_token] = prev_token

    return adjacent_mapping


def compute_final_scores(pdm_score_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute final scores for each row in pdm_score_df after updating
    the weighted metrics with two-frame extended comfort.

    If 'two_frame_extended_comfort' is NaN for a row, the corresponding
    metric and its weight are set to zero, effectively ignoring it
    during normalization.

    :param pdm_score_df: DataFrame containing PDM scores and metrics.
    :return: A new DataFrame with the computed final scores.
    """
    df = pdm_score_df.copy()

    two_frame_scores = df["two_frame_extended_comfort"].to_numpy()
    weighted_metrics = np.stack(df["weighted_metrics"].to_numpy())
    weighted_metrics_array = np.stack(df["weighted_metrics_array"].to_numpy())

    mask = np.isnan(two_frame_scores)
    two_frame_idx = WeightedMetricIndex.TWO_FRAME_EXTENDED_COMFORT

    weighted_metrics[mask, two_frame_idx] = 0.0
    weighted_metrics_array[mask, two_frame_idx] = 0.0

    non_mask = ~mask
    weighted_metrics[non_mask, two_frame_idx] = two_frame_scores[non_mask]

    weighted_sum = (weighted_metrics * weighted_metrics_array).sum(axis=1)
    total_weight = weighted_metrics_array.sum(axis=1)
    total_weight[total_weight == 0.0] = np.nan
    weighted_metric_scores = weighted_sum / total_weight

    df["score"] = df["multiplicative_metrics_prod"].to_numpy() * weighted_metric_scores
    df.drop(
        columns=["weighted_metrics", "weighted_metrics_array", "multiplicative_metrics_prod"],
        inplace=True,
    )

    return df


def compute_trajectory_variance(
    merged_predictions: Dict[str, Dict],
    pdm_score_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute trajectory variance across different appearances for each token.
    
    For each token, this function:
    1. Collects all trajectories from different appearances (e.g., 11 appearances)
    2. For each timestep (e.g., the 1st point, 2nd point, ..., 8th point):
       - Computes the variance of x,y coordinates across all appearances at that timestep
       - Example: variance of [app1_x1, app2_x1, ..., app11_x1] and [app1_y1, app2_y1, ..., app11_y1]
    3. Averages the variance across all timesteps to get overall variance
    
    This computes variance BETWEEN trajectories (across appearances), NOT variance WITHIN a trajectory.
    
    :param merged_predictions: Dictionary with keys like "{token}_{appearance}" containing trajectory data
    :param pdm_score_df: DataFrame containing token and appearance columns
    :return: DataFrame with added variance columns
    """
    df = pdm_score_df.copy()
    
    # Group by token to compute variance for each token across appearances
    if "appearance" not in df.columns:
        logger.warning("No 'appearance' column found. Cannot compute trajectory variance.")
        return df
    
    # Get all unique tokens
    tokens = df["token"].unique()
    
    for token in tokens:
        # Get all appearances for this token
        token_rows = df[df["token"] == token]
        
        # Only consider valid trajectories if 'valid' column exists
        if "valid" in token_rows.columns:
            token_rows = token_rows[token_rows["valid"] == True]
        
        appearances = token_rows["appearance"].unique()
        
        # Collect trajectories for all appearances of this token
        trajectories = []
        valid_appearances = []
        
        for appearance in appearances:
            trajectory_key = f"{token}_{appearance}"
            if trajectory_key in merged_predictions:
                try:
                    trajectory = merged_predictions[trajectory_key]['trajectory']
                    if hasattr(trajectory, 'poses') and trajectory.poses is not None:
                        poses = trajectory.poses.astype(np.float32)
                        # Check if trajectory has valid shape
                        if poses.shape[0] > 0 and poses.shape[1] >= 3:
                            trajectories.append(poses)
                            valid_appearances.append(appearance)
                except Exception as e:
                    logger.debug(f"Failed to get trajectory for {trajectory_key}: {e}")
                    continue
        
        if len(trajectories) < 2:
            # Need at least 2 trajectories to compute variance
            logger.debug(f"Token {token} has less than 2 valid trajectories ({len(trajectories)}), skipping variance computation")
            continue
        
        logger.debug(f"Computing variance for token {token} with {len(trajectories)} appearances: {valid_appearances}")
        
        # Check if all trajectories have the same length
        traj_lengths = [traj.shape[0] for traj in trajectories]
        if len(set(traj_lengths)) > 1:
            # If trajectories have different lengths, use the minimum length
            min_length = min(traj_lengths)
            trajectories = [traj[:min_length] for traj in trajectories]
            logger.debug(f"Token {token} trajectories have different lengths, using minimum length {min_length}")
        
        # Stack trajectories: shape (num_appearances, num_timesteps, 3)
        # Example: if 11 appearances and 8 timesteps, shape is (11, 8, 3)
        trajectories_array = np.stack(trajectories, axis=0)
        
        # Only compute variance for x, y (not heading)
        # Extract x, y coordinates: shape (num_appearances, num_timesteps, 2)
        # Example: (11, 8, 2) - 11 appearances, 8 timesteps, 2 coordinates (x, y)
        xy_trajectories = trajectories_array[:, :, :2]
        
        # Compute variance ACROSS APPEARANCES for each timestep
        # This calculates: for timestep i, what's the variance of x,y coordinates across all appearances
        # axis=0 means we compute variance along the appearance dimension
        # Result shape: (num_timesteps, 2)
        # Example: (8, 2) - variance of x,y at each of the 8 timesteps across 11 appearances
        variance_per_timestep = np.var(xy_trajectories, axis=0, ddof=1)
        
        # Compute overall variance metrics
        # Average the variance across all timesteps to get a single variance value per coordinate
        # This gives us: average variance of trajectories across appearances (not variance within a trajectory)
        mean_variance = np.mean(variance_per_timestep, axis=0)  # (2,) - mean variance for x, y
        
        # Option 2: Total variance (sum of variances)
        total_variance = np.sum(variance_per_timestep, axis=0)  # (2,) - total variance for x, y
        
        # Option 3: Max variance across timesteps
        max_variance = np.max(variance_per_timestep, axis=0)  # (2,) - max variance for x, y
        
        # Store variance metrics
        # We'll store multiple metrics: mean, total, max, and per-dimension variances
        variance_dict = {
            'traj_variance_mean_x': mean_variance[0],
            'traj_variance_mean_y': mean_variance[1],
            'traj_variance_total_x': total_variance[0],
            'traj_variance_total_y': total_variance[1],
            'traj_variance_max_x': max_variance[0],
            'traj_variance_max_y': max_variance[1],
            # Overall variance metric: mean of x, y variances
            'traj_variance_mean_xy': np.mean(mean_variance),
        }
        
        # Add variance metrics to all rows for this token
        for key, value in variance_dict.items():
            if key not in df.columns:
                df[key] = np.nan
            df.loc[df["token"] == token, key] = value
    
    return df


def create_scene_aggregators(
    all_mappings: Dict[str, str],
    full_score_df: pd.DataFrame,
    proposal_sampling: TrajectorySampling,
) -> pd.DataFrame:
    """
    Create scene aggregators and set two_frame_extended_comfort.
    For benchmark mode, compute two_frame_extended_comfort separately for each appearance.
    For each appearance, compute extend comfort between adjacent frames of the same appearance.
    Reference: run_pdm_score_one_stage_gpu.py
    """
    from navsim.planning.simulation.planner.pdm_planner.scoring.scene_aggregator import SceneAggregator
    
    full_score_df["two_frame_extended_comfort"] = np.nan
    
    # Check if we have appearance column (benchmark mode)
    has_appearance = "appearance" in full_score_df.columns
    
    if has_appearance:
        # In benchmark mode, compute extend comfort separately for each appearance
        # For each appearance, we need to compute extend comfort between adjacent frames
        # of the same appearance
        
        all_updates = []
        
        # Group by appearance and process each appearance separately
        logger.info(f"Computing extend comfort for {len(full_score_df['appearance'].unique())} appearances")
        logger.info(f"Total adjacent mappings: {len(all_mappings)}")
        
        for appearance in full_score_df["appearance"].unique():
            # Filter rows for this appearance
            appearance_df = full_score_df[full_score_df["appearance"] == appearance].copy()
            
            # Set token as index for this appearance's data
            appearance_df = appearance_df.set_index("token")
            
            # Count how many mappings can be computed for this appearance
            computable_mappings = 0
            
            # For each adjacent frame pair in all_mappings, compute extend comfort
            # Only if both tokens exist in this appearance's data
            for now_frame, previous_frame in all_mappings.items():
                if now_frame in appearance_df.index and previous_frame in appearance_df.index:
                    # Check if both tokens have valid ego_simulated_states
                    try:
                        now_states = appearance_df.loc[now_frame, "ego_simulated_states"]
                        prev_states = appearance_df.loc[previous_frame, "ego_simulated_states"]
                        
                        # ego_simulated_states is stored as a list containing one numpy array
                        if now_states is None or prev_states is None or len(now_states) == 0 or len(prev_states) == 0:
                            logger.debug(
                                f"Skipping appearance={appearance}, now_frame={now_frame}, previous_frame={previous_frame}: "
                                f"missing ego_simulated_states"
                            )
                            continue
                            
                        aggregator = SceneAggregator(
                            now_frame=now_frame,
                            previous_frame=previous_frame,
                            score_df=appearance_df,
                            proposal_sampling=proposal_sampling,
                        )
                        updated_rows = aggregator.aggregate_scores(one_stage_only=True)
                        
                        # Add appearance column to updated_rows for proper merging
                        updated_rows["appearance"] = appearance
                        all_updates.append(updated_rows)
                        computable_mappings += 1
                    except Exception as e:
                        logger.warning(
                            f"Failed to compute extend comfort for appearance={appearance}, "
                            f"now_frame={now_frame}, previous_frame={previous_frame}: {e}"
                        )
                        import traceback
                        logger.debug(traceback.format_exc())
                        continue
            
            logger.info(f"Appearance {appearance}: computed extend comfort for {computable_mappings} mappings")
        
        # Merge all updates back to full_score_df
        if all_updates:
            all_updates_df = pd.concat(all_updates, ignore_index=True)
            logger.info(f"Computed extend comfort for {len(all_updates_df)} token-appearance pairs")
            
            # Set multi-index (token, appearance) for proper merging
            all_updates_df = all_updates_df.set_index(["token", "appearance"])
            
            # Set multi-index on full_score_df as well
            full_score_df_indexed = full_score_df.set_index(["token", "appearance"])
            
            # Update two_frame_extended_comfort values
            # Only update rows that exist in both DataFrames
            common_index = full_score_df_indexed.index.intersection(all_updates_df.index)
            if len(common_index) > 0:
                full_score_df_indexed.loc[common_index, "two_frame_extended_comfort"] = all_updates_df.loc[common_index, "two_frame_extended_comfort"]
                logger.info(f"Updated extend comfort for {len(common_index)} rows")
            else:
                logger.warning(f"No common index found between updates and full_score_df. Updates index: {len(all_updates_df.index)}, Full score index: {len(full_score_df_indexed.index)}")
            
            full_score_df = full_score_df_indexed.reset_index()
        else:
            logger.warning("No extend comfort values were computed. All values remain NaN.")
    else:
        # Normal mode: use token as index (same as run_pdm_score_one_stage_gpu.py)
        full_score_df = full_score_df.set_index("token")
        
        all_updates = []
        
        for now_frame, previous_frame in all_mappings.items():
            try:
                aggregator = SceneAggregator(
                    now_frame=now_frame,
                    previous_frame=previous_frame,
                    score_df=full_score_df,
                    proposal_sampling=proposal_sampling,
                )
                updated_rows = aggregator.aggregate_scores(one_stage_only=True)
                all_updates.append(updated_rows)
            except Exception as e:
                logger.warning(
                    f"Failed to compute extend comfort for now_frame={now_frame}, "
                    f"previous_frame={previous_frame}: {e}"
                )
                continue
        
        if all_updates:
            all_updates_df = pd.concat(all_updates, ignore_index=True).set_index("token")
            full_score_df.update(all_updates_df)
        
        full_score_df.reset_index(inplace=True)
    
    # Drop ego_simulated_states column (same as run_pdm_score_one_stage_gpu.py)
    full_score_df = full_score_df.drop(columns=["ego_simulated_states"])

    return full_score_df


@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME, version_base=None)
def main(cfg: DictConfig) -> None:
    """
    Main entrypoint for running PDMS evaluation.
    :param cfg: omegaconf dictionary
    """
    build_logger(cfg)

    agent: AbstractAgent = instantiate(cfg.agent)
    agent.initialize()

    scene_filter = instantiate(cfg.train_test_split.scene_filter)

    scene_loader_inference = SceneLoader(
        original_sensor_path=Path(cfg.original_sensor_path),
        data_path=Path(cfg.navsim_log_path),
        scene_filter=scene_filter,
        sensor_config=agent.get_sensor_config(),
    )

    # This script is specifically for benchmark mode
    # Assert that benchmark_appearance_path is provided
    benchmark_appearance_path = cfg.train_test_split.benchmark_appearance_path
    assert benchmark_appearance_path is not None, "benchmark_appearance_path must be provided for benchmark evaluation"
    benchmark_appearance_path = Path(benchmark_appearance_path)
    assert benchmark_appearance_path.exists(), f"benchmark_appearance_path does not exist: {benchmark_appearance_path}"
    
    logger.info(f"Running benchmark evaluation with appearance path: {benchmark_appearance_path}")
    logger.info(f"Processing {len(APPEARANCE_NAMES)} appearances: {APPEARANCE_NAMES}")
    
    # Use BenchmarkDataset for benchmark mode
    dataset = BenchmarkDataset(
        scene_loader=scene_loader_inference,
        feature_builders=agent.get_feature_builders(),
        benchmark_appearance_path=benchmark_appearance_path,
        appearance_names=APPEARANCE_NAMES,
    )
    
    dataloader = DataLoader(dataset, **cfg.dataloader.params, shuffle=False)
    
    scene_loader = SceneLoader(
        original_sensor_path=None,
        data_path=Path(cfg.navsim_log_path),
        scene_filter=scene_filter,
        sensor_config=SensorConfig.build_no_sensors(),
    )

    metric_cache_loader = MetricCacheLoader(Path(cfg.metric_cache_path))

    tokens_to_evaluate = list(set(scene_loader.tokens) & set(metric_cache_loader.tokens))
    num_missing_metric_cache_tokens = len(set(scene_loader.tokens) - set(metric_cache_loader.tokens))
    num_unused_metric_cache_tokens = len(set(metric_cache_loader.tokens) - set(scene_loader.tokens))
    if num_missing_metric_cache_tokens > 0:
        logger.warning(f"Missing metric cache for {num_missing_metric_cache_tokens} tokens. Skipping these tokens.")
    if num_unused_metric_cache_tokens > 0:
        logger.warning(f"Unused metric cache for {num_unused_metric_cache_tokens} tokens. Skipping these tokens.")
    logger.info(f"Starting pdm scoring of {len(tokens_to_evaluate)} scenarios...")

    trainer = pl.Trainer(**cfg.trainer.params, callbacks=agent.get_training_callbacks())
    predictions = trainer.predict(
        AgentLightningModule(
            agent=agent
        ),
        dataloader,
        return_predictions=True
    )
    

    if dist.is_initialized():
        dist.barrier()   # wait for all processes to reach this point
        all_predictions = [None for _ in range(dist.get_world_size())]
        dist.all_gather_object(all_predictions, predictions)
        if dist.get_rank() != 0:
            return None
    else:
        all_predictions = [predictions]

    merged_predictions = {}
    for proc_prediction in all_predictions:
        if proc_prediction is not None:
            for d in proc_prediction:
                merged_predictions.update(d)
    logger.info(f"Total merged prediction keys: {len(merged_predictions)}")
    

    if merged_predictions:
        sample_keys = list(merged_predictions.keys())[:5]
        logger.info(f"Sample merged predictions keys: {sample_keys}")
    
    # merged_predictions keys are already in "token_appearance" format from BenchmarkDataset
    # No need to parse and reorder here - sorting will be done at the end when writing CSV
    
    worker = build_worker(cfg)
    # Build data_points: each data_point should only contain trajectories for tokens in that log_file
    data_points = []
    for log_file, tokens_list in scene_loader.get_tokens_list_per_log().items():    
        data_points.append({
            "cfg": cfg,
            "log_file": log_file,
            "tokens": tokens_list,
            "model_trajectory": merged_predictions
        })
    
    new_data_points = []
    for data in data_points:
        for token in data['tokens']:
            new_data_points.append({
                "cfg": cfg,
                "log_file": data['log_file'],
                "tokens": [token],
                "model_trajectory": data["model_trajectory"]
            })
    
    score_rows: List[pd.DataFrame] = worker_map(worker, run_pdm_score, new_data_points)
    # score_rows: List[pd.DataFrame] = worker_map(worker, run_pdm_score, data_points)

    pdm_score_df = pd.concat(score_rows)
    
    # Sort by token first, then by appearance to ensure consistent ordering in CSV
    # This ensures that all appearances for the same token are grouped together
    if "appearance" in pdm_score_df.columns:
        # Create a sort key: (token, appearance_index_in_APPEARANCE_NAMES)
        appearance_order = {app: idx for idx, app in enumerate(APPEARANCE_NAMES)}
        pdm_score_df["_appearance_order"] = pdm_score_df["appearance"].map(
            lambda x: appearance_order.get(x, len(APPEARANCE_NAMES))
        )
        pdm_score_df = pdm_score_df.sort_values(["token", "_appearance_order"])
        pdm_score_df = pdm_score_df.drop(columns=["_appearance_order"])
    else:
        # If no appearance column, just sort by token
        pdm_score_df = pdm_score_df.sort_values("token")

    # Compute trajectory variance across appearances for each token
    logger.info("Computing trajectory variance across appearances...")
    pdm_score_df = compute_trajectory_variance(merged_predictions, pdm_score_df)
    
    # Log variance statistics
    if "traj_variance_mean_xy" in pdm_score_df.columns:
        # Get unique variance values (since each token has same variance for all appearances)
        # Group by token and take first value to avoid counting same token multiple times
        unique_variance = pdm_score_df.groupby("token")["traj_variance_mean_xy"].first().dropna()
        if len(unique_variance) > 0:
            logger.info(
                f"Trajectory variance statistics (across appearances, x-y only):\n"
                f"  Mean variance (xy): {unique_variance.mean():.6f}\n"
                f"  Std variance (xy): {unique_variance.std():.6f}\n"
                f"  Min variance (xy): {unique_variance.min():.6f}\n"
                f"  Max variance (xy): {unique_variance.max():.6f}\n"
                f"  Tokens with variance computed: {len(unique_variance)}"
            )
    
    start_adjacent_mapping = infer_start_adjacent_mapping(pdm_score_df)
    pdm_score_df = create_scene_aggregators(
        start_adjacent_mapping, pdm_score_df, instantiate(cfg.simulator.proposal_sampling)
    )
    pdm_score_df = compute_final_scores(pdm_score_df)

    num_sucessful_scenarios = pdm_score_df["valid"].sum()
    num_failed_scenarios = len(pdm_score_df) - num_sucessful_scenarios
    if num_failed_scenarios > 0:
        failed_tokens = pdm_score_df[~pdm_score_df["valid"]]["token"].to_list()
    else:
        failed_tokens = []

    score_cols = [
        c
        for c in pdm_score_df.columns
        if (
            (any(score.name in c for score in fields(PDMResults)) or 
             c == "two_frame_extended_comfort" or 
             c == "score" or 
             c == "traj_loss" or
             c.startswith("traj_variance"))
            and c != "pdm_score"
        )
    ]

    # Add appearance column if it exists
    if "appearance" in pdm_score_df.columns:
        output_cols = ["token", "appearance", "valid"] + score_cols
    else:
        output_cols = ["token", "valid"] + score_cols

    # Compute average row
    # For variance columns, compute mean per token first (since each token has same variance for all appearances)
    # For other columns, compute mean directly
    variance_cols = [c for c in score_cols if c.startswith("traj_variance")]
    other_cols = [c for c in score_cols if not c.startswith("traj_variance")]
    
    average_row = pdm_score_df[other_cols].mean(skipna=True)
    
    # For variance columns, compute mean per token to avoid double counting
    if variance_cols and "token" in pdm_score_df.columns:
        # Group by token and take first value (since variance is same for all appearances of same token)
        token_variance = pdm_score_df.groupby("token")[variance_cols].first()
        average_row_variance = token_variance.mean(skipna=True)
        average_row = pd.concat([average_row, average_row_variance])
    
    average_row["token"] = "average_all_frames"
    if "appearance" in pdm_score_df.columns:
        average_row["appearance"] = "all"
    average_row["valid"] = pdm_score_df["valid"].all()

    pdm_score_df = pdm_score_df[output_cols]
    pdm_score_df.loc[len(pdm_score_df)] = average_row

    save_path = Path(cfg.output_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y.%m.%d.%H.%M.%S")
    pdm_score_df.to_csv(save_path / f"{timestamp}.csv")

    log_message = f"""
        Finished running evaluation.
            Number of successful scenarios: {num_sucessful_scenarios}.
            Number of failed scenarios: {num_failed_scenarios}.
            Final average score of valid results: {pdm_score_df['score'].mean()}.
            Results are stored in: {save_path / f"{timestamp}.csv"}.
        """
    
    # Add final average variance if available
    if "traj_variance_mean_xy" in pdm_score_df.columns:
        # Get the average row (last row) which contains the final average variance
        final_avg_variance = pdm_score_df.iloc[-1]["traj_variance_mean_xy"]
        if not pd.isna(final_avg_variance):
            log_message += f"\n            Final average trajectory variance (xy): {final_avg_variance:.6f}."
    
    logger.info(log_message)

    if cfg.verbose:
        logger.info(
            f"""
            Detailed results:
            {pdm_score_df.iloc[-1:].T}
            """
        )
    if num_failed_scenarios > 0:
        logger.info(
            f"""
            List of failed tokens:
            {failed_tokens}
            """
        )


if __name__ == "__main__":
    main()

