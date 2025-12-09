"""Module for training a reward model from the generated feedback."""

import math
import os
import shutil
import socket
from typing import Union, List, Type

import torch
import wandb
from pytorch_lightning import Callback, LightningModule, Trainer
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.callbacks.early_stopping import EarlyStopping
from pytorch_lightning.loggers import WandbLogger
from torch.utils.data import DataLoader, random_split, Subset
import numpy as np

from multi_type_feedback.datatypes import FeedbackType
from multi_type_feedback.feedback_dataset import FeedbackDataset, LoadFeedbackDataset
from multi_type_feedback.networks import (
    LightningCnnNetwork,
    LightningNetwork,
    LightningNetworkWithL2LastLayer,
    calculate_pairwise_loss,
    calculate_single_reward_loss,
)
from multi_type_feedback.utils import (
    TrainingUtils,
    PredictedMarginLogger,
    compute_ranking_retention,
    compute_and_log_ranking_retention,
    compute_mislabeled_ratio_by_bin,
    compute_avg_abs_gap_diff_by_bin,
    compute_predicted_margins,
    compute_ensemble_std_margins,
    compute_info_gain_margins,
    prune_dataset,
)

# for convenice sake, todo: make dynamic in the future
discount_factors = {
    "HalfCheetah-v5": 0.98,
    "Hopper-v5": 0.99,
    "Swimmer-v5": 0.9999,
    "Ant-v5": 0.99,
    "Walker2d-v5": 0.99,
    "ALE/BeamRider-v5": 0.99,
    "ALE/MsPacman-v5": 0.99,
    "ALE/Enduro-v5": 0.99,
    "ALE/Pong-v5": 0.99,
    "Humanoid-v5": 0.99,
    "highway-fast-v0": 0.8,
    "merge-v0": 0.8,
    "roundabout-v0": 0.8,
    "metaworld-sweep-into-v2": 0.99,
    "metaworld-button-press-v2": 0.99,
    "metaworld-pick-place-v2": 0.99,
}

# Utilize Tensor Cores of NVIDIA GPUs
torch.set_float32_matmul_precision("high")


# Utility functions moved to utils.py


def train_reward_model(
    reward_model: LightningModule,
    reward_model_id: str,
    feedback_type: FeedbackType,
    dataset: FeedbackDataset,
    maximum_epochs: int = 100,
    cpu_count: int = 4,
    algorithm: str = "sac",
    environment: str = "HalfCheetah-v3",
    gradient_clip_value: Union[float, None] = None,
    split_ratio: float = 0.8,
    enable_progress_bar=True,
    callback: Union[Callback, None] = None,
    num_ensemble_models: int = 4,
    noise_level: float = 0.0,
    n_feedback: int = -1,
    seed: int = 0,
    wandb_project_name: str = "multi-type-rlhf",
    save_path: str = "reward_models",
    metric: str = 'gt_return',
    prune_percent: float = None,
    prune_from_highest: bool = True,
    initial_epochs: int = None,
    device: str = "cuda",
    n_samples_to_track: int = 100,
    l2_weight: float = None,
    use_same_seed_for_second_stage: bool = True,
    model_class: Type[LightningModule] = None,
    model_kwargs: dict = None,
):
    """Train a reward model given trajectories data."""
    # Save original dataset reference before any pruning
    original_dataset = dataset
    # Initialize first_stage_margins_full for sec_pred_margin and sec_abs_pred_margin metrics
    first_stage_margins_full = None
    # Initialize first_stage_wandb_logger for sec_pred_margin and sec_abs_pred_margin metrics
    first_stage_wandb_logger = None
    
    if prune_percent is not None and prune_percent > 0:
        reward_model_id = reward_model_id + "_{}_{}perc_".format(metric, int(prune_percent * 100))
        reward_model_id = reward_model_id + "pruned_from_highest" if prune_from_highest else reward_model_id + "pruned_from_lowest"
    if initial_epochs is not None and initial_epochs > 0 and metric == 'predicted_margin':
        reward_model_id = reward_model_id + f"_initial{initial_epochs}"
    if metric == 'sec_pred_margin':
        seed_suffix = "same_seed" if use_same_seed_for_second_stage else "diff_seed"
        reward_model_id = reward_model_id + f"_sec_{seed_suffix}"
    if metric == 'sec_abs_pred_margin':
        seed_suffix = "same_seed" if use_same_seed_for_second_stage else "diff_seed"
        reward_model_id = reward_model_id + f"_sec_abs_{seed_suffix}"
    if metric == 'sec_ens_std':
        seed_suffix = "same_seed" if use_same_seed_for_second_stage else "diff_seed"
        reward_model_id = reward_model_id + f"_sec_ens_std_{seed_suffix}"
    if metric == 'sec_info_gain':
        seed_suffix = "same_seed" if use_same_seed_for_second_stage else "diff_seed"
        reward_model_id = reward_model_id + f"_sec_info_gain_{seed_suffix}"
    # print(reward_model_id) #ppo_HalfCheetah-v5_1111_comparative_1111
    if l2_weight is not None:
        # Remove decimal point from l2_weight (e.g., 0.01 -> 001, 0.001 -> 0001)
        l2_str = str(l2_weight).replace('.', '')
        reward_model_id = reward_model_id + f"_l2{l2_str}"
    
    # Check if checkpoint already exists (only check save_path, not intermediate)
    checkpoint_path = os.path.join(save_path, f"{reward_model_id}.ckpt")
    if os.path.exists(checkpoint_path):
        print(f"Checkpoint already exists at {checkpoint_path}. Skipping training.")
        return reward_model
    
    # Create intermediate checkpoint directory for saving during training
    # Use save_path subdirectory for intermediate checkpoints
    intermediate_ckpt_dir = os.path.join(save_path, "intermediate_ckpts")
    os.makedirs(intermediate_ckpt_dir, exist_ok=True)
    
    # Checkpoint callback for intermediate saves during training
    intermediate_checkpoint_callback = ModelCheckpoint(
        dirpath=intermediate_ckpt_dir,
        filename=f"{reward_model_id}_intermediate",
        monitor="val_loss",
        save_top_k=1,  # Only keep the best model
    )
    
    # Step 1: If initial_epochs is set and metric is predicted_margin, do initial training
    if initial_epochs is not None and initial_epochs > 0 and metric == 'predicted_margin':
        print(f"\n=== Stage 1: Training for {initial_epochs} epochs ===")
        # Initial pruning if needed (use gt_return for initial pruning)
        if prune_percent is not None:
            dataset = prune_dataset(dataset, 'gt_return', prune_percent, prune_from_highest)
        
        # Initial training
        training_set_size = math.floor(split_ratio * len(dataset))
        train_set, val_set = random_split(
            dataset, lengths=[training_set_size, len(dataset) - training_set_size]
        )
        
        initial_train_loader = DataLoader(
            train_set,
            batch_size=num_ensemble_models,
            shuffle=True,
            pin_memory=True,
            num_workers=0,
            drop_last=True,
        )
        
        initial_val_loader = DataLoader(
            val_set,
            batch_size=num_ensemble_models,
            pin_memory=True,
            num_workers=1,
            drop_last=True,
        )
        
        # Train initial model
        trainer = Trainer(
            max_epochs=initial_epochs,
            accelerator="auto",
            devices="auto",
            log_every_n_steps=5,
            gradient_clip_val=gradient_clip_value,
            enable_progress_bar=enable_progress_bar,
            accumulate_grad_batches=32,
        )
        trainer.fit(reward_model, initial_train_loader, initial_val_loader)
        
        # Compute predicted margins on the pruned dataset used for training
        print("\n=== Computing predicted margins ===")
        predicted_margins = compute_predicted_margins(reward_model, dataset, device)
        
        # Add margins to original dataset (need to map indices)
        if isinstance(dataset, Subset):
            # Map back to original dataset
            original_indices = dataset.indices
            full_margins = [None] * len(original_dataset)
            for idx, margin in zip(original_indices, predicted_margins):
                full_margins[idx] = margin
            original_dataset.add_predicted_margins(full_margins)
        else:
            dataset.add_predicted_margins(predicted_margins)
        
        print(f"Computed {len(predicted_margins)} predicted margins")
        
        # Re-prune based on predicted_margin using original dataset
        print(f"\n=== Stage 2: Re-pruning based on predicted_margin ===")
        dataset = prune_dataset(original_dataset, 'predicted_margin', prune_percent, prune_from_highest)
    
    # Step 2: If metric is sec_pred_margin, sec_abs_pred_margin, sec_ens_std, or sec_info_gain, do two-stage training with re-initialization
    elif metric == 'sec_pred_margin' or metric == 'sec_abs_pred_margin' or metric == 'sec_ens_std' or metric == 'sec_info_gain':
        # Create wandb logger early for first stage logging
        if "WANDB_DIR" not in os.environ:
            os.environ["WANDB_DIR"] = "/uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/"
        
        first_stage_wandb_logger = WandbLogger(
            project=wandb_project_name,
            name=reward_model_id,
            save_dir=os.environ.get("WANDB_DIR", "/uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/"),
            notes=socket.gethostname(),
            config={
                "feedback_type": feedback_type,
                "noise_level": noise_level,
                "seed": seed,
                "environment": environment,
                "n_feedback": n_feedback,
                "algorithm": algorithm,
                "metric": metric,
                "prune_percent": prune_percent,
                "prune_from_highest": prune_from_highest,
                "initial_epochs": initial_epochs,
                "maximum_epochs": maximum_epochs,
                "num_ensemble_models": num_ensemble_models,
                "split_ratio": split_ratio,
                "same_seed_for_second_stage": use_same_seed_for_second_stage,
                "save_path": save_path,
            },
        )
        
        print(f"\n=== Stage 1: Training for {maximum_epochs} epochs ===")
        
        # First stage: Train on full dataset for max_epochs
        training_set_size = math.floor(split_ratio * len(dataset))
        train_set, val_set = random_split(
            dataset, lengths=[training_set_size, len(dataset) - training_set_size]
        )
        
        first_stage_train_loader = DataLoader(
            train_set,
            batch_size=num_ensemble_models,
            shuffle=True,
            pin_memory=True,
            num_workers=0,
            drop_last=True,
        )
        
        first_stage_val_loader = DataLoader(
            val_set,
            batch_size=num_ensemble_models,
            pin_memory=True,
            num_workers=1,
            drop_last=True,
        )
        
        # Train first stage model
        first_stage_trainer = Trainer(
            max_epochs=maximum_epochs,
            accelerator="auto",
            devices="auto",
            log_every_n_steps=5,
            gradient_clip_val=gradient_clip_value,
            enable_progress_bar=enable_progress_bar,
            logger=first_stage_wandb_logger,
            accumulate_grad_batches=32,
        )
        first_stage_trainer.fit(reward_model, first_stage_train_loader, first_stage_val_loader)
        
        # Compute metrics from first stage for pruning
        if metric == 'sec_ens_std':
            # For sec_ens_std, compute ensemble std margins
            print("\n=== Computing ensemble std margins from first stage ===")
            ens_std_values = compute_ensemble_std_margins(reward_model, dataset, device)
            dataset.add_ens_std(ens_std_values)
            print(f"Computed {len(ens_std_values)} ensemble std margins")
        elif metric == 'sec_info_gain':
            # For sec_info_gain, compute information gain
            print("\n=== Computing information gain from first stage ===")
            info_gain_values = compute_info_gain_margins(reward_model, dataset, device)
            dataset.add_info_gain(info_gain_values)
            print(f"Computed {len(info_gain_values)} information gain values")
            first_stage_margins = info_gain_values
        else:
            # For sec_pred_margin and sec_abs_pred_margin, compute predicted margins
            print("\n=== Computing predicted margins from first stage ===")
            # For both sec_pred_margin and sec_abs_pred_margin, compute signed margin
            # The difference is only in how we use the values for pruning (absolute vs signed)
            first_stage_margins = compute_predicted_margins(reward_model, dataset, device, metric=metric)
            dataset.add_predicted_margins(first_stage_margins)
            print(f"Computed {len(first_stage_margins)} predicted margins")
            
            # Save first stage margins for later comparison (before pruning)
            first_stage_margins_full = first_stage_margins.copy()
            
            # Log predicted margin distribution as bar plot
            print("\n=== Logging first stage predicted margin distribution to wandb ===")
        # Convert to numpy array for easier processing
        margins_array = np.array(first_stage_margins)
        total_samples = len(first_stage_margins)
        
        # Create 10 bins from -1 to 1
        bins = np.linspace(-1, 1, 11)  # 11 edges create 10 bins
        bin_counts, bin_edges = np.histogram(margins_array, bins=bins)
        
        # Convert counts to percentages
        bin_percentages = (bin_counts / total_samples) * 100
        
        # Create bin labels and midpoints
        bin_midpoints = [(bin_edges[i] + bin_edges[i+1]) / 2 for i in range(len(bin_edges) - 1)]
        bin_labels = [f"[{bin_edges[i]:.2f}, {bin_edges[i+1]:.2f})" for i in range(len(bin_edges) - 1)]
        
        # Sort by bin midpoints to ensure correct order (from smallest to largest)
        sorted_indices = np.argsort(bin_midpoints)
        bin_labels = [bin_labels[i] for i in sorted_indices]
        bin_midpoints = [bin_midpoints[i] for i in sorted_indices]
        bin_percentages = bin_percentages[sorted_indices]
        
        # Log as bar plot and line plot using wandb
        if hasattr(first_stage_wandb_logger, 'experiment') and first_stage_wandb_logger.experiment is not None:
            # Create a custom bar chart with percentages
            data = [[label, percentage] for label, percentage in zip(bin_labels, bin_percentages)]
            table = wandb.Table(data=data, columns=["bin_range", "percentage"])
            
            # Log bar plot
            first_stage_wandb_logger.experiment.log({
                "first_stage_predicted_margin_distribution": wandb.plot.bar(
                    table, "bin_range", "percentage",
                    title="First Stage Predicted Margin Distribution"
                )
            })
            
            # Log line plot data points (using bin_midpoints as x-axis)
            # Define metric with bin_midpoint as x-axis
            if hasattr(first_stage_wandb_logger, 'experiment') and first_stage_wandb_logger.experiment is not None:
                first_stage_wandb_logger.experiment.define_metric("first_stage_predicted_margin_percentage", step_metric="bin_midpoint")
            else:
                wandb.define_metric("first_stage_predicted_margin_percentage", step_metric="bin_midpoint")
            
            # Log all data points with bin_midpoint as x-axis
            for label, midpoint, percentage in zip(bin_labels, bin_midpoints, bin_percentages):
                first_stage_wandb_logger.experiment.log({
                    "first_stage_predicted_margin_percentage": float(percentage),
                    "bin_midpoint": float(midpoint),
                    "bin_label": label
                })
            
            # Also log as a simple dictionary for easier viewing
            # distribution_dict = {label: float(percentage) for label, percentage in zip(bin_labels, bin_percentages)}
            # first_stage_wandb_logger.experiment.log({
            #     "first_stage_predicted_margin_distribution_percentages": distribution_dict
            # })
            
            # print(f"Logged predicted margin distribution (percentages): {distribution_dict}")
            
            # Compute and log mislabeled ratio for all bins
            print("\n=== Computing mislabeled ratio for all bins ===")
            mislabeled_ratios = compute_mislabeled_ratio_by_bin(
                first_stage_margins, dataset, bin_edges, negative_bins_only=False
            )
            
            if mislabeled_ratios:
                # Log mislabeled ratios to wandb
                # first_stage_wandb_logger.experiment.log({
                #     "first_stage_mislabeled_ratios": mislabeled_ratios
                # })
                
                # Also log as line plot for all bins
                all_mislabeled_values = [mislabeled_ratios.get(label, 0.0) for label in bin_labels]
                
                if len(bin_labels) > 0:
                    if hasattr(first_stage_wandb_logger, 'experiment') and first_stage_wandb_logger.experiment is not None:
                        first_stage_wandb_logger.experiment.define_metric("first_stage_mislabeled_ratio", step_metric="bin_midpoint")
                    else:
                        wandb.define_metric("first_stage_mislabeled_ratio", step_metric="bin_midpoint")
                    for label, midpoint, ratio in zip(bin_labels, bin_midpoints, all_mislabeled_values):
                        first_stage_wandb_logger.experiment.log({
                            "first_stage_mislabeled_ratio": float(ratio),
                            "bin_midpoint": float(midpoint),
                            "bin_label": label
                        })
            
            # Compute and log average abs(gap_diff) for all bins
            print("\n=== Computing average abs(gap_diff) for all bins ===")
            avg_abs_gap_diffs = compute_avg_abs_gap_diff_by_bin(
                first_stage_margins, dataset, bin_edges
            )
            
            if avg_abs_gap_diffs:
                # Log as line plot for all bins
                all_avg_abs_gap_diff_values = [avg_abs_gap_diffs.get(label, 0.0) for label in bin_labels]
                
                if len(bin_labels) > 0:
                    if hasattr(first_stage_wandb_logger, 'experiment') and first_stage_wandb_logger.experiment is not None:
                        first_stage_wandb_logger.experiment.define_metric("first_stage_avg_abs_gap_diff", step_metric="bin_midpoint")
                    else:
                        wandb.define_metric("first_stage_avg_abs_gap_diff", step_metric="bin_midpoint")
                    for label, midpoint, avg_abs_gap_diff in zip(bin_labels, bin_midpoints, all_avg_abs_gap_diff_values):
                        first_stage_wandb_logger.experiment.log({
                            "first_stage_avg_abs_gap_diff": float(avg_abs_gap_diff),
                            "bin_midpoint": float(midpoint),
                            "bin_label": label
                        })
        
        # Prune based on metric
        if metric == 'sec_abs_pred_margin':
            print(f"\n=== Stage 2: Pruning {prune_percent*100:.1f}% based on absolute predicted_margin ===")
            dataset = prune_dataset(dataset, 'sec_abs_pred_margin', prune_percent, prune_from_highest)
        elif metric == 'sec_ens_std':
            print(f"\n=== Stage 2: Pruning {prune_percent*100:.1f}% based on ensemble std margins ===")
            dataset = prune_dataset(dataset, 'sec_ens_std', prune_percent, prune_from_highest)
        elif metric == 'sec_info_gain':
            print(f"\n=== Stage 2: Pruning {prune_percent*100:.1f}% based on information gain ===")
            dataset = prune_dataset(dataset, 'sec_info_gain', prune_percent, prune_from_highest)
        else:
            print(f"\n=== Stage 2: Pruning {prune_percent*100:.1f}% based on predicted_margin ===")
            dataset = prune_dataset(dataset, 'sec_pred_margin', prune_percent, prune_from_highest)
        
        # Re-initialize model for second stage
        print(f"\n=== Stage 3: Re-initializing model and training for {maximum_epochs} epochs ===")
        if use_same_seed_for_second_stage:
            TrainingUtils.set_seeds(seed)
        else:
            # Use a different seed (e.g., seed + 1)
            TrainingUtils.set_seeds(seed + 1)
        
        # Re-create model with same architecture
        # model_class and model_kwargs should always be available now (set in main function)
        if model_class is not None and model_kwargs is not None:
            reward_model = model_class(**model_kwargs)
        else:
            raise ValueError("model_class and model_kwargs must be provided for sec_pred_margin, sec_abs_pred_margin, sec_ens_std, or sec_info_gain metric")
    
    # Prune dataset if not using two-stage approach
    elif prune_percent is not None:
        dataset = prune_dataset(dataset, metric, prune_percent, prune_from_highest)
    training_set_size = math.floor(split_ratio * len(dataset))
    train_set, val_set = random_split(
        dataset, lengths=[training_set_size, len(dataset) - training_set_size]
    )

    train_loader = DataLoader(
        train_set,
        batch_size=num_ensemble_models,
        shuffle=True,
        pin_memory=True,
        # num_workers=cpu_count,
        num_workers=0,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_set,
        batch_size=num_ensemble_models,
        pin_memory=True,
        num_workers=1,
        drop_last=True,
    )

    # initialise the wandb logger and name your wandb project
    # Ensure WANDB_DIR is set before creating the logger
    # For sec_pred_margin, sec_abs_pred_margin, sec_ens_std, and sec_info_gain, use the logger created in first stage
    if metric == 'sec_pred_margin' or metric == 'sec_abs_pred_margin' or metric == 'sec_ens_std' or metric == 'sec_info_gain':
        wandb_logger = first_stage_wandb_logger
    else:
        if "WANDB_DIR" not in os.environ:
            os.environ["WANDB_DIR"] = "/uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/"
        
        wandb_logger = WandbLogger(
            project=wandb_project_name,
            name=reward_model_id,
            save_dir=os.environ.get("WANDB_DIR", "/uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/"),
            notes=socket.gethostname(),
            config={
                "feedback_type": feedback_type,
                "noise_level": noise_level,
                "seed": seed,
                "environment": environment,
                "n_feedback": n_feedback,
                "algorithm": algorithm,
                "metric": metric,
                "prune_percent": prune_percent,
                "prune_from_highest": prune_from_highest,
                "initial_epochs": initial_epochs,
                "maximum_epochs": maximum_epochs,
                "num_ensemble_models": num_ensemble_models,
                "split_ratio": split_ratio,
                "same_seed_for_second_stage": use_same_seed_for_second_stage,
                "save_path": save_path,
            },
        )

    # Log gap_diffs statistics to wandb
    if hasattr(original_dataset, 'gap_diffs') and original_dataset.gap_diffs:
        gap_diffs_array = np.array([g for g in original_dataset.gap_diffs if g is not None])
        if len(gap_diffs_array) > 0:
            gap_mean = float(np.mean(gap_diffs_array))
            gap_median = float(np.median(gap_diffs_array))
            gap_q1 = float(np.quantile(gap_diffs_array, 0.25))
            gap_q3 = float(np.quantile(gap_diffs_array, 0.75))
            
            print(f"Gap_diffs statistics: mean={np.round(gap_mean)}, "
                  f"median={np.round(gap_median)}, "
                  f"Q1={np.round(gap_q1)}, "
                  f"Q3={np.round(gap_q3)}")
            
            # Log to wandb
            if hasattr(wandb_logger, 'experiment') and wandb_logger.experiment is not None:
                wandb_logger.experiment.log({
                    "dataset_gap_diffs/mean": gap_mean,
                    "dataset_gap_diffs/median": gap_median,
                    "dataset_gap_diffs/Q1": gap_q1,
                    "dataset_gap_diffs/Q3": gap_q3,
                })
            else:
                wandb.log({
                    "dataset_gap_diffs/mean": gap_mean,
                    "dataset_gap_diffs/median": gap_median,
                    "dataset_gap_diffs/Q1": gap_q1,
                    "dataset_gap_diffs/Q3": gap_q3,
                })

    # Calculate remaining epochs if in two-stage training
    remaining_epochs = maximum_epochs
    is_two_stage = initial_epochs is not None and initial_epochs > 0 and metric == 'predicted_margin'
    is_sec_pred_margin = metric == 'sec_pred_margin' or metric == 'sec_abs_pred_margin' or metric == 'sec_ens_std' or metric == 'sec_info_gain'
    
    if is_two_stage:
        remaining_epochs = maximum_epochs - initial_epochs
        print(f"\n=== Stage 3: Continuing training for {remaining_epochs} epochs (total: {maximum_epochs}) ===")
    elif is_sec_pred_margin:
        # For sec_pred_margin, sec_abs_pred_margin, sec_ens_std, and sec_info_gain, second stage also uses maximum_epochs
        remaining_epochs = maximum_epochs
        print(f"\n=== Stage 3: Training re-initialized model for {remaining_epochs} epochs ===")
    
    # Randomly select 100 data points to track predicted margins
    # For two-stage training, only track in the second stage (after re-pruning)
    # For single-stage training, track from the beginning
    tracked_sample_indices = None
    margin_logger_callback = None
    
    # Only create the callback if we're in the final training stage
    # (For two-stage: second stage; For single-stage: the only stage)
    dataset_size = len(dataset)
    n_samples_to_track = min(n_samples_to_track, dataset_size)
    
    if n_samples_to_track > 0:
        # Randomly select indices from the final training dataset
        np.random.seed(seed)  # Use the same seed for reproducibility
        tracked_sample_indices = np.random.choice(
            dataset_size, 
            size=n_samples_to_track, 
            replace=False
        ).tolist()
        
        print(f"\n=== Selected {n_samples_to_track} data points to track predicted margins ===")
        # Note: Based on generate_feedback.py logic, traj2 (comp[1]) is always the better trajectory
        
        # Create the callback
        # For two-stage training, set epoch_offset to initial_epochs
        # epoch_offset = initial_epochs if is_two_stage else 0
        # margin_logger_callback = PredictedMarginLogger(
        #     dataset=dataset,
        #     sample_indices=tracked_sample_indices,
        #     device=device,
        #     log_interval=10,
        #     epoch_offset=epoch_offset,
        # )
    
    # Prepare callbacks list
    callbacks_list = [
        EarlyStopping(monitor="val_loss", mode="min", patience=5),
        intermediate_checkpoint_callback,
    ]
    
    # Add margin logger callback if created
    if margin_logger_callback is not None:
        callbacks_list.append(margin_logger_callback)
    
    # Add user-provided callback if any
    if callback is not None:
        callbacks_list.append(callback)
    
    trainer = Trainer(
        max_epochs=remaining_epochs,
        accelerator="auto",
        devices="auto",
        log_every_n_steps=5,
        gradient_clip_val=gradient_clip_value,
        enable_progress_bar=enable_progress_bar,
        logger=wandb_logger,
        accumulate_grad_batches=32,
        callbacks=callbacks_list,
    )

    trainer.fit(reward_model, train_loader, val_loader)

    # For sec_pred_margin and sec_abs_pred_margin, log second stage predicted margin distribution on pruned dataset
    if metric == 'sec_pred_margin' or metric == 'sec_abs_pred_margin':
        print("\n=== Logging second stage predicted margin distribution to wandb (on pruned dataset) ===")
        # Compute predicted margins from second stage model on pruned dataset
        # For both sec_pred_margin and sec_abs_pred_margin, compute signed margin
        second_stage_margins_pruned = compute_predicted_margins(reward_model, dataset, device, metric=metric)
        
        # Convert to numpy array for easier processing
        margins_array = np.array(second_stage_margins_pruned)
        total_samples = len(second_stage_margins_pruned)
        
        # Create 10 bins from -1 to 1
        bins = np.linspace(-1, 1, 11)  # 11 edges create 10 bins
        bin_counts, bin_edges = np.histogram(margins_array, bins=bins)
        
        # Convert counts to percentages
        bin_percentages = (bin_counts / total_samples) * 100
        
        # Create bin labels and midpoints
        bin_midpoints = [(bin_edges[i] + bin_edges[i+1]) / 2 for i in range(len(bin_edges) - 1)]
        bin_labels = [f"[{bin_edges[i]:.2f}, {bin_edges[i+1]:.2f})" for i in range(len(bin_edges) - 1)]
        
        # Sort by bin midpoints to ensure correct order (from smallest to largest)
        sorted_indices = np.argsort(bin_midpoints)
        bin_labels = [bin_labels[i] for i in sorted_indices]
        bin_midpoints = [bin_midpoints[i] for i in sorted_indices]
        bin_percentages = bin_percentages[sorted_indices]
        
        # Log as bar plot and line plot using wandb
        try:
            # Create a custom bar chart with percentages
            data = [[label, percentage] for label, percentage in zip(bin_labels, bin_percentages)]
            table = wandb.Table(data=data, columns=["bin_range", "percentage"])
            
            # Try using wandb_logger.experiment.log() first
            if hasattr(wandb_logger, 'experiment') and wandb_logger.experiment is not None:
                # Log the bar plot
                wandb_logger.experiment.log({
                    "second_stage_predicted_margin_distribution": wandb.plot.bar(
                        table, "bin_range", "percentage",
                        title="Second Stage Predicted Margin Distribution (Pruned Dataset)"
                    )
                })
                
                # Log line plot data points (using bin_midpoints as x-axis)
                # Define metric with bin_midpoint as x-axis
                wandb.define_metric("second_stage_predicted_margin_percentage", step_metric="bin_midpoint")
                
                # Log all data points with bin_midpoint as x-axis
                for label, midpoint, percentage in zip(bin_labels, bin_midpoints, bin_percentages):
                    wandb_logger.experiment.log({
                        "second_stage_predicted_margin_percentage": float(percentage),
                        "bin_midpoint": float(midpoint),
                        "bin_label": label
                    })

            else:
                # Fallback to direct wandb.log() if experiment is not available
                wandb.log({
                    "second_stage_predicted_margin_distribution": wandb.plot.bar(
                        table, "bin_range", "percentage",
                        title="Second Stage Predicted Margin Distribution (Pruned Dataset)"
                    )
                })
                
                # Log line plot data points (using bin_midpoints as x-axis)
                # Define metric with bin_midpoint as x-axis
                wandb.define_metric("second_stage_predicted_margin_percentage", step_metric="bin_midpoint")
                
                # Log all data points with bin_midpoint as x-axis
                for label, midpoint, percentage in zip(bin_labels, bin_midpoints, bin_percentages):
                    wandb.log({
                        "second_stage_predicted_margin_percentage": float(percentage),
                        "bin_midpoint": float(midpoint),
                        "bin_label": label
                    })
            
            # # Create distribution dict for printing
            # distribution_dict = {label: float(percentage) for label, percentage in zip(bin_labels, bin_percentages)}
            # print(f"Logged predicted margin distribution (pruned dataset, percentages): {distribution_dict}")
            print(f"Total samples in pruned dataset: {total_samples}")
            
            # Compute and log mislabeled ratio for all bins
            print("\n=== Computing mislabeled ratio for all bins (pruned dataset) ===")
            mislabeled_ratios = compute_mislabeled_ratio_by_bin(
                second_stage_margins_pruned, dataset, bin_edges, negative_bins_only=False
            )
            
            if mislabeled_ratios:
                # Also log as line plot for all bins
                all_mislabeled_values = [mislabeled_ratios.get(label, 0.0) for label in bin_labels]
                
                if len(bin_labels) > 0:
                    wandb.define_metric("second_stage_mislabeled_ratio", step_metric="bin_midpoint")
                    for label, midpoint, ratio in zip(bin_labels, bin_midpoints, all_mislabeled_values):
                        if hasattr(wandb_logger, 'experiment') and wandb_logger.experiment is not None:
                            wandb_logger.experiment.log({
                                "second_stage_mislabeled_ratio": float(ratio),
                                "bin_midpoint": float(midpoint),
                                "bin_label": label
                            })
                        else:
                            wandb.log({
                                "second_stage_mislabeled_ratio": float(ratio),
                                "bin_midpoint": float(midpoint),
                                "bin_label": label
                            })
            
            # Compute and log average abs(gap_diff) for all bins
            print("\n=== Computing average abs(gap_diff) for all bins (pruned dataset) ===")
            avg_abs_gap_diffs = compute_avg_abs_gap_diff_by_bin(
                second_stage_margins_pruned, dataset, bin_edges
            )
            
            if avg_abs_gap_diffs:
                # Log as line plot for all bins
                all_avg_abs_gap_diff_values = [avg_abs_gap_diffs.get(label, 0.0) for label in bin_labels]
                
                if len(bin_labels) > 0:
                    wandb.define_metric("second_stage_avg_abs_gap_diff", step_metric="bin_midpoint")
                    for label, midpoint, avg_abs_gap_diff in zip(bin_labels, bin_midpoints, all_avg_abs_gap_diff_values):
                        if hasattr(wandb_logger, 'experiment') and wandb_logger.experiment is not None:
                            wandb_logger.experiment.log({
                                "second_stage_avg_abs_gap_diff": float(avg_abs_gap_diff),
                                "bin_midpoint": float(midpoint),
                                "bin_label": label
                            })
                        else:
                            wandb.log({
                                "second_stage_avg_abs_gap_diff": float(avg_abs_gap_diff),
                                "bin_midpoint": float(midpoint),
                                "bin_label": label
                            })
        except Exception as e:
            print(f"Error logging second stage distribution to wandb: {e}")
            import traceback
            traceback.print_exc()

    # For sec_pred_margin and sec_abs_pred_margin, compute ranking retention after second stage training
    # if (metric == 'sec_pred_margin' or metric == 'sec_abs_pred_margin') and first_stage_margins_full is not None:
    #     compute_and_log_ranking_retention(
    #         reward_model, original_dataset, first_stage_margins_full, device
    #     )

    # After training, save the final checkpoint to save_path
    # Copy the best model from intermediate checkpoint to save_path
    best_model_path = intermediate_checkpoint_callback.best_model_path
    final_checkpoint_path = os.path.join(save_path, f"{reward_model_id}.ckpt")
    os.makedirs(save_path, exist_ok=True)
    
    if best_model_path and os.path.exists(best_model_path):
        print(f"\n=== Copying best model from intermediate checkpoint to final location ===")
        print(f"Source: {best_model_path}")
        print(f"Destination: {final_checkpoint_path}")
        # Copy the checkpoint file
        shutil.copy2(best_model_path, final_checkpoint_path)
        print(f"=== Saved final checkpoint to: {final_checkpoint_path} ===")
        # Load the best model to return
        # Try loading from checkpoint with model_class and model_kwargs if available
        # This ensures proper loading even if checkpoint doesn't have all hyperparameters saved
        try:
            if model_class is not None and model_kwargs is not None:
                # Try loading with model_class - Lightning should auto-load hyperparameters from checkpoint
                # But if they're missing, pass model_kwargs as fallback
                reward_model = model_class.load_from_checkpoint(best_model_path, **model_kwargs)
            else:
                # Fallback: try loading without explicit kwargs (may fail if hyperparameters not saved)
                reward_model = type(reward_model).load_from_checkpoint(best_model_path)
        except (TypeError, AttributeError, RuntimeError) as e:
            # If loading fails due to missing parameters, return the trained model directly
            print(f"Warning: Could not load checkpoint ({e}), returning trained model from memory")
            # reward_model is already the trained model, so we can just use it
    else:
        # If no intermediate checkpoint exists, save current model
        print(f"\n=== No intermediate checkpoint found, saving current model ===")
        trainer.save_checkpoint(final_checkpoint_path)
        print(f"=== Saved final checkpoint to: {final_checkpoint_path} ===")

    wandb.finish()

    return reward_model


def main():
    parser = TrainingUtils.setup_base_parser()
    parser.add_argument(
        "--feedback-type", type=str, default="evaluative", help="Type of feedback"
    )
    parser.add_argument(
        "--n-ensemble", type=int, default=4, help="Number of ensemble models"
    )
    parser.add_argument(
        "--no-loading-bar", action="store_true", help="Disable loading bar"
    )
    parser.add_argument(
        "--feedback-folder",
        type=str,
        default="feedback",
        help="Folder to load feedback from",
    )
    parser.add_argument(
        "--save-folder",
        type=str,
        default="reward_models",
        help="Save folder for trained reward models",
    )
    parser.add_argument(
        "--metric", type=str, default='info_gain', 
        help="Metric name to monitor: gt_return, s_dist, info_gain, sec_ens_std, sec_info_gain, random"
    )
    parser.add_argument(
        "--prune-percent", type=float, default=None,
        help="Prune percent of the dataset"
    )
    parser.add_argument(
        "--prune-from-highest", action="store_true", default=False,
        help="Prune from the highest metric value"
    )
    parser.add_argument(
        "--initial-epochs", type=int, default=None,
        help="Number of initial epochs for two-stage training (for predicted_margin metric)"
    )
    parser.add_argument(
        "--use-same-seed-for-second-stage", action="store_true", default=False,
        help="Use same random seed for second stage re-initialization (for sec_pred_margin or sec_abs_pred_margin metric)"
    )
    parser.add_argument(
        "--comparison-density", type=str, default='dense',
    )
    parser.add_argument(
        "--n-samples-to-track", type=int, default=100,
        help="Number of samples to track predicted margins"
    )
    parser.add_argument(
        "--max-epochs", type=int, default=100,
        help="Maximum number of epochs for the reward model"
    )
    parser.add_argument(
        "--l2-weight", type=float, default=None,
        help="L2 regularization weight for the last layer"
    )
    parser.add_argument(
        "--cuda_num", type=str,
    )
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_num
    os.environ["WANDB_DIR"] = "/uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/"

    if args.feedback_folder == "/uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/20k_feedback":
        # args.feedback_folder = os.path.join(args.feedback_folder, args.comparison_density)
        args.max_epochs = 200
    # print(args.feedback_folder)
    
    if args.metric == 'predicted_margin':
        assert args.initial_epochs is not None, "Initial epochs are required for two-stage training"

    TrainingUtils.set_seeds(args.seed)
    environment = TrainingUtils.setup_environment(
        args.environment, save_reset_wrapper=False
    )

    feedback_id, model_id = TrainingUtils.get_model_ids(args)
    
    if args.l2_weight is not None:
        reward_model = LightningNetworkWithL2LastLayer(
            input_spaces=(environment.observation_space, environment.action_space),
            hidden_dim=256,
            action_hidden_dim=(
                16 if "procgen" in args.environment or "ALE" in args.environment else 32
            ),
            layer_num=(
                3 if "procgen" in args.environment or "ALE" in args.environment else 6
            ),
            cnn_channels=(
                (16, 32, 32)
                if "procgen" in args.environment or "ALE" in args.environment
                else None
            ),
            output_dim=1,
            loss_function=(
                calculate_single_reward_loss
                if args.feedback_type in ["evaluative", "descriptive"]
                else calculate_pairwise_loss
            ),
            learning_rate=1e-5,
            ensemble_count=args.n_ensemble,
            l2_reg_weight=args.l2_weight,
        )
    else:
        # Setup reward model
        reward_model = (
            LightningCnnNetwork
            if "procgen" in args.environment or "ALE" in args.environment
            else LightningNetwork
        )(
            input_spaces=(environment.observation_space, environment.action_space),
            hidden_dim=256,
            action_hidden_dim=(
                16 if "procgen" in args.environment or "ALE" in args.environment else 32
            ),
            layer_num=(
                3 if "procgen" in args.environment or "ALE" in args.environment else 6
            ),
            cnn_channels=(
                (16, 32, 32)
                if "procgen" in args.environment or "ALE" in args.environment
                else None
            ),
            output_dim=1,
            loss_function=(
                calculate_single_reward_loss
                if args.feedback_type in ["evaluative", "descriptive"]
                else calculate_pairwise_loss
            ),
            learning_rate=1e-5,
            ensemble_count=args.n_ensemble,
        )

    dataset = LoadFeedbackDataset(
        os.path.join(args.feedback_folder, f"{feedback_id}.pkl"),
        args.feedback_type,
        args.n_feedback,
        noise_level=args.noise_level,
        env=environment if args.feedback_type == "demonstrative" else None,
        env_name=args.environment,
        seed=args.seed,
        discount_factor=discount_factors.get(
            args.environment, 0.99
        ),  # adapt for custom envs
    )
    # print(len(dataset.targets), len(dataset.targets[0]), len(dataset.targets[0][0]), len(dataset.targets[0][1]), dataset.targets[0][0][0].shape, dataset.targets[0][0][1].shape) # n_feedback 2 2 2 （seg_len, o_dim) （seg_len, a_dim)
    # Print gap_diffs statistics if available
    if hasattr(dataset, 'gap_diffs') and dataset.gap_diffs:
        gap_diffs_array = np.array([g for g in dataset.gap_diffs if g is not None])
        print(f"Gap_diffs statistics: mean={np.round(np.mean(gap_diffs_array))}, "
              f"median={np.round(np.median(gap_diffs_array))}, "
              f"Q1={np.round(np.quantile(gap_diffs_array, 0.25))}, "
              f"Q3={np.round(np.quantile(gap_diffs_array, 0.75))}")

    # Prepare model_class and model_kwargs for checkpoint loading and re-initialization
    # Always prepare these for proper checkpoint loading, not just for sec_pred_margin/sec_abs_pred_margin
    if args.l2_weight is not None:
        model_class = LightningNetworkWithL2LastLayer
        model_kwargs = {
            "input_spaces": (environment.observation_space, environment.action_space),
            "hidden_dim": 256,
            "action_hidden_dim": 16 if "procgen" in args.environment or "ALE" in args.environment else 32,
            "layer_num": 3 if "procgen" in args.environment or "ALE" in args.environment else 6,
            "cnn_channels": (16, 32, 32) if "procgen" in args.environment or "ALE" in args.environment else None,
            "output_dim": 1,
            "loss_function": calculate_single_reward_loss if args.feedback_type in ["evaluative", "descriptive"] else calculate_pairwise_loss,
            "learning_rate": 1e-5,
            "ensemble_count": args.n_ensemble,
            "l2_reg_weight": args.l2_weight,
        }
    else:
        model_class = LightningCnnNetwork if "procgen" in args.environment or "ALE" in args.environment else LightningNetwork
        model_kwargs = {
            "input_spaces": (environment.observation_space, environment.action_space),
            "hidden_dim": 256,
            "action_hidden_dim": 16 if "procgen" in args.environment or "ALE" in args.environment else 32,
            "layer_num": 3 if "procgen" in args.environment or "ALE" in args.environment else 6,
            "cnn_channels": (16, 32, 32) if "procgen" in args.environment or "ALE" in args.environment else None,
            "output_dim": 1,
            "loss_function": calculate_single_reward_loss if args.feedback_type in ["evaluative", "descriptive"] else calculate_pairwise_loss,
            "learning_rate": 1e-5,
            "ensemble_count": args.n_ensemble,
        }
    
    train_reward_model(
        reward_model,
        model_id,
        args.feedback_type,
        dataset,
        algorithm=args.algorithm,
        maximum_epochs=args.max_epochs,
        split_ratio=0.85,
        environment=args.environment,
        cpu_count=os.cpu_count() or 8,
        num_ensemble_models=args.n_ensemble,
        enable_progress_bar=not args.no_loading_bar,
        noise_level=args.noise_level,
        n_feedback=args.n_feedback,
        seed=args.seed,
        wandb_project_name=args.wandb_project_name,
        save_path=args.save_folder,
        metric=args.metric,
        prune_percent=args.prune_percent,
        prune_from_highest=args.prune_from_highest,
        initial_epochs=args.initial_epochs,
        device=TrainingUtils.get_device(),
        n_samples_to_track=args.n_samples_to_track,
        l2_weight=args.l2_weight,
        use_same_seed_for_second_stage=args.use_same_seed_for_second_stage,
        model_class=model_class,
        model_kwargs=model_kwargs,
    )


if __name__ == "__main__":
    main()
