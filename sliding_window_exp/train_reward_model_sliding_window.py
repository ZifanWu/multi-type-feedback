"""Module for training reward models with sliding window pruning."""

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
    calculate_pairwise_loss,
    calculate_single_reward_loss,
)
from multi_type_feedback.utils import (
    TrainingUtils,
    compute_predicted_margins,
)

# for convenience sake, todo: make dynamic in the future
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


def create_sliding_window_subsets(
    dataset: FeedbackDataset,
    metric: str,
    prune_percent: float,
) -> List[Subset]:
    """
    Create sliding window subsets from the dataset.
    
    Args:
        dataset: The dataset to create subsets from
        metric: Metric to use for sorting ('s_dist', 'predicted_margin', 'gt_return', 'random')
        prune_percent: Fraction of samples to remove (0.0 to 1.0), same as in prune_dataset
                      Window size will be (1 - prune_percent) of the dataset
    
    Returns:
        List of Subset objects, each representing a sliding window
    """
    # Get metric values for sorting
    if metric == 's_dist':
        values_list = getattr(dataset, 's_dists', None)
    elif metric == 'predicted_margin' or metric == 'sec_pred_margin':
        values_list = getattr(dataset, 'predicted_margins', None)
    elif metric == 'gt_return':
        values_list = getattr(dataset, 'gap_diffs', None)
    elif metric == 'random':
        values_list = None
    else:
        raise ValueError(f"Unknown metric: {metric}")
    
    dataset_size = len(dataset)
    
    if values_list:
        # Filter out None values
        valid_indices = [i for i, v in enumerate(values_list) if v is not None]
        
        if not valid_indices:
            print(f"No valid values found for metric {metric}, using all indices")
            valid_indices = list(range(dataset_size))
        
        # Gather metric values for valid indices
        valid_values = np.array([values_list[i] for i in valid_indices])
        
        # Sort indices by metric value (ascending: low to high)
        sorted_indices = np.argsort(valid_values)
        sorted_valid_indices = [valid_indices[i] for i in sorted_indices]
        
        # For indices not in valid_indices, append them at the end
        invalid_indices = [i for i in range(dataset_size) if i not in valid_indices]
        all_sorted_indices = sorted_valid_indices + invalid_indices
    else:
        # For random metric or no metric values, use all indices in order
        all_sorted_indices = list(range(dataset_size))
    
    # Calculate window size and step size
    # prune_percent is the fraction to remove, so window size is (1 - prune_percent)
    keep_percent = 1 - prune_percent
    window_size = int(dataset_size * keep_percent)
    step_size = int(dataset_size * 0.1)  # 10% step size
    
    # Create sliding windows
    subsets = []
    start_idx = 0
    
    while start_idx + window_size <= dataset_size:
        end_idx = start_idx + window_size
        window_indices = all_sorted_indices[start_idx:end_idx]
        subset = Subset(dataset, window_indices)
        subsets.append(subset)
        
        # Print window info
        start_pct = (start_idx / dataset_size) * 100
        end_pct = (end_idx / dataset_size) * 100
        print(f"  Window {len(subsets)}: [{start_pct:.1f}%, {end_pct:.1f}%] ({len(subset)} samples)")
        
        # Move to next window
        start_idx += step_size
    
    # Also add the last window if it doesn't overlap completely with previous
    # Last window: [dataset_size - window_size, dataset_size]
    last_start = dataset_size - window_size
    if last_start >= 0:
        # Check if the last window was already added in the loop
        # The last window would have start_idx = last_start
        # If start_idx > last_start after the loop, we need to add it
        if start_idx > last_start or (start_idx == 0 and last_start == 0):
            # Last window not yet added
            window_indices = all_sorted_indices[last_start:dataset_size]
            subset = Subset(dataset, window_indices)
            subsets.append(subset)
            start_pct = (last_start / dataset_size) * 100
            end_pct = 100.0
            print(f"  Window {len(subsets)}: [{start_pct:.1f}%, {end_pct:.1f}%] ({len(subset)} samples)")
    
    print(f"\nCreated {len(subsets)} sliding window subsets with window size {window_size} ({keep_percent*100:.1f}% of dataset, removing {prune_percent*100:.1f}%)")
    
    return subsets


def train_reward_model_on_subset(
    reward_model: LightningModule,
    reward_model_id: str,
    feedback_type: FeedbackType,
    dataset: Subset,
    window_idx: int,
    total_windows: int,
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
    device: str = "cuda",
    n_samples_to_track: int = 100,
    model_class: Type[LightningModule] = None,
    model_kwargs: dict = None,
) -> LightningModule:
    """Train a reward model on a specific subset (sliding window)."""
    
    # Create window-specific model ID
    window_model_id = f"{reward_model_id}_sw{window_idx+1}of{total_windows}"
    
    # Check if checkpoint already exists
    checkpoint_path = os.path.join(save_path, f"{window_model_id}.ckpt")
    if os.path.exists(checkpoint_path):
        print(f"Checkpoint already exists at {checkpoint_path}. Skipping training.")
        if model_class is not None and model_kwargs is not None:
            try:
                reward_model = model_class.load_from_checkpoint(checkpoint_path, **model_kwargs)
            except:
                reward_model = type(reward_model).load_from_checkpoint(checkpoint_path)
        else:
            reward_model = type(reward_model).load_from_checkpoint(checkpoint_path)
        return reward_model
    
    # Create intermediate checkpoint directory
    intermediate_ckpt_dir = os.path.join(save_path, "intermediate_ckpts")
    os.makedirs(intermediate_ckpt_dir, exist_ok=True)
    
    # Checkpoint callback for intermediate saves
    intermediate_checkpoint_callback = ModelCheckpoint(
        dirpath=intermediate_ckpt_dir,
        filename=f"{window_model_id}_intermediate",
        monitor="val_loss",
        save_top_k=1,
    )
    
    # Split dataset into train and validation
    training_set_size = math.floor(split_ratio * len(dataset))
    train_set, val_set = random_split(
        dataset, lengths=[training_set_size, len(dataset) - training_set_size]
    )
    
    train_loader = DataLoader(
        train_set,
        batch_size=num_ensemble_models,
        shuffle=True,
        pin_memory=True,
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
    
    # Initialize wandb logger
    if "WANDB_DIR" not in os.environ:
        os.environ["WANDB_DIR"] = "/uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/"
    
    wandb_logger = WandbLogger(
        project=wandb_project_name,
        name=window_model_id,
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
            "maximum_epochs": maximum_epochs,
            "num_ensemble_models": num_ensemble_models,
            "split_ratio": split_ratio,
            "save_path": save_path,
            "window_idx": window_idx,
            "total_windows": total_windows,
            "sliding_window": True,
        },
    )
    
    # Prepare callbacks list
    callbacks_list = [
        EarlyStopping(monitor="val_loss", mode="min", patience=5),
        intermediate_checkpoint_callback,
    ]
    
    if callback is not None:
        callbacks_list.append(callback)
    
    trainer = Trainer(
        max_epochs=maximum_epochs,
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
    
    # Save final checkpoint
    best_model_path = intermediate_checkpoint_callback.best_model_path
    final_checkpoint_path = os.path.join(save_path, f"{window_model_id}.ckpt")
    os.makedirs(save_path, exist_ok=True)
    
    if best_model_path and os.path.exists(best_model_path):
        print(f"\n=== Copying best model from intermediate checkpoint to final location ===")
        print(f"Source: {best_model_path}")
        print(f"Destination: {final_checkpoint_path}")
        shutil.copy2(best_model_path, final_checkpoint_path)
        print(f"=== Saved final checkpoint to: {final_checkpoint_path} ===")
        
        # Load the best model to return
        try:
            if model_class is not None and model_kwargs is not None:
                reward_model = model_class.load_from_checkpoint(best_model_path, **model_kwargs)
            else:
                reward_model = type(reward_model).load_from_checkpoint(best_model_path)
        except (TypeError, AttributeError) as e:
            print(f"Warning: Could not load checkpoint ({e}), returning trained model from memory")
    else:
        print(f"\n=== No intermediate checkpoint found, saving current model ===")
        trainer.save_checkpoint(final_checkpoint_path)
        print(f"=== Saved final checkpoint to: {final_checkpoint_path} ===")
    
    wandb.finish()
    
    return reward_model


def train_reward_models_sliding_window(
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
    device: str = "cuda",
    n_samples_to_track: int = 100,
    model_class: Type[LightningModule] = None,
    model_kwargs: dict = None,
) -> List[LightningModule]:
    """
    Train reward models on sliding window subsets.

    Returns:
        List of trained reward models, one for each window
    """
    if prune_percent is None or prune_percent <= 0:
        raise ValueError("prune_percent must be provided and > 0 for sliding window training")
    
    # Update model ID to reflect sliding window
    reward_model_id = reward_model_id + f"_{metric}_{int(prune_percent * 100)}perc_sliding"
    
    # Create sliding window subsets
    print(f"\n=== Creating sliding window subsets ===")
    subsets = create_sliding_window_subsets(dataset, metric, prune_percent)
    
    if not subsets:
        raise ValueError("No subsets created from sliding window")
    
    # Train a model on each subset
    trained_models = []
    for window_idx, subset in enumerate(subsets):
        print(f"\n{'='*60}")
        print(f"Training model {window_idx + 1}/{len(subsets)} on sliding window {window_idx + 1}")
        print(f"{'='*60}")
        
        # Re-initialize model for each window
        if model_class is not None and model_kwargs is not None:
            window_model = model_class(**model_kwargs)
        else:
            # Create a new instance with same parameters
            if isinstance(reward_model, LightningCnnNetwork):
                window_model = LightningCnnNetwork(
                    input_spaces=reward_model.input_spaces,
                    hidden_dim=reward_model.hidden_dim,
                    action_hidden_dim=reward_model.action_hidden_dim,
                    layer_num=reward_model.layer_num,
                    cnn_channels=reward_model.cnn_channels,
                    output_dim=reward_model.output_dim,
                    loss_function=reward_model.loss_function,
                    learning_rate=reward_model.learning_rate,
                    ensemble_count=reward_model.ensemble_count,
                )
            else:
                window_model = LightningNetwork(
                    input_spaces=reward_model.input_spaces,
                    hidden_dim=reward_model.hidden_dim,
                    action_hidden_dim=reward_model.action_hidden_dim,
                    layer_num=reward_model.layer_num,
                    cnn_channels=reward_model.cnn_channels,
                    output_dim=reward_model.output_dim,
                    loss_function=reward_model.loss_function,
                    learning_rate=reward_model.learning_rate,
                    ensemble_count=reward_model.ensemble_count,
                )
        
        # Train model on this subset
        trained_model = train_reward_model_on_subset(
            window_model,
            reward_model_id,
            feedback_type,
            subset,
            window_idx,
            len(subsets),
            maximum_epochs=maximum_epochs,
            cpu_count=cpu_count,
            algorithm=algorithm,
            environment=environment,
            gradient_clip_value=gradient_clip_value,
            split_ratio=split_ratio,
            enable_progress_bar=enable_progress_bar,
            callback=callback,
            num_ensemble_models=num_ensemble_models,
            noise_level=noise_level,
            n_feedback=n_feedback,
            seed=seed,
            wandb_project_name=wandb_project_name,
            save_path=save_path,
            metric=metric,
            prune_percent=prune_percent,
            device=device,
            n_samples_to_track=n_samples_to_track,
            model_class=model_class,
            model_kwargs=model_kwargs,
        )
        
        trained_models.append(trained_model)
    
    return trained_models


def main():
    parser = TrainingUtils.setup_base_parser()
    parser.add_argument(
        "--feedback-type", type=str, default="evaluative", help="Type of feedback"
    )
    parser.add_argument(
        "--n-ensemble", type=int, default=1, help="Number of ensemble models"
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
        "--metric", type=str, default='gt_return', 
        help="Metric name to monitor: gt_return, opt_adv, s_dist, predicted_margin, sec_pred_margin, random"
    )
    parser.add_argument(
        "--prune-percent", type=float, default=None,
        help="Window size as fraction for sliding window (e.g., 0.5 for 50% window)"
    )
    parser.add_argument(
        "--max-epochs", type=int, default=100,
        help="Maximum number of epochs for the reward model"
    )
    parser.add_argument(
        "--cuda_num", type=str,
    )
    parser.add_argument(
        "--n-samples-to-track", type=int, default=100,
        help="Number of samples to track predicted margins"
    )
    args = parser.parse_args()
    
    if args.prune_percent is None:
        raise ValueError("--prune-percent is required for sliding window training")
    
    os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_num
    os.environ["WANDB_DIR"] = "/uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/"

    if args.feedback_folder == "/uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/20k_feedback":
        args.max_epochs = 200
    
    TrainingUtils.set_seeds(args.seed)
    environment = TrainingUtils.setup_environment(
        args.environment, save_reset_wrapper=False
    )

    feedback_id, model_id = TrainingUtils.get_model_ids(args)
    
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
        ),
    )
    
    # Print gap_diffs statistics if available
    if hasattr(dataset, 'gap_diffs') and dataset.gap_diffs:
        gap_diffs_array = np.array([g for g in dataset.gap_diffs if g is not None])
        print(f"Gap_diffs statistics: mean={np.round(np.mean(gap_diffs_array))}, "
              f"median={np.round(np.median(gap_diffs_array))}, "
              f"Q1={np.round(np.quantile(gap_diffs_array, 0.25))}, "
              f"Q3={np.round(np.quantile(gap_diffs_array, 0.75))}")

    # Prepare model_class and model_kwargs for re-initialization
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
    
    train_reward_models_sliding_window(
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
        device=TrainingUtils.get_device(),
        n_samples_to_track=args.n_samples_to_track,
        model_class=model_class,
        model_kwargs=model_kwargs,
    )


if __name__ == "__main__":
    main()

