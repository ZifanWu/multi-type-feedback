"""Training script with dataset debugging functionality."""

import os
import socket
import shutil
from typing import Union

import torch
import wandb
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import WandbLogger
from torch.utils.data import DataLoader, random_split, Subset
import math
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
from multi_type_feedback.utils import TrainingUtils
from dataset_debug.debug_dataset import DebugFeedbackDataset, corrupt_dataset
from dataset_debug.analysis import (
    compute_all_predicted_margins,
    analyze_corrupted_samples,
    log_analysis_to_wandb,
)

# Discount factors for different environments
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


def train_reward_model_with_debug(
    reward_model,
    reward_model_builder,
    reward_model_id: str,
    feedback_type: FeedbackType,
    dataset: FeedbackDataset,
    corrupt_percent: float,
    maximum_epochs: int = 100,
    cpu_count: int = 4,
    algorithm: str = "sac",
    environment: str = "HalfCheetah-v3",
    gradient_clip_value: Union[float, None] = None,
    split_ratio: float = 0.8,
    enable_progress_bar=True,
    num_ensemble_models: int = 4,
    noise_level: float = 0.0,
    n_feedback: int = -1,
    seed: int = 0,
    wandb_project_name: str = "preference-dataset-debugging",
    save_path: str = "reward_models",
    device: str = "cuda",
    l2_weight: float = None,
    train_on_pruned_dataset: bool = False,
    prune_percent: float = None,
):
    """
    Train a reward model with dataset debugging.
    
    This function:
    1. Corrupts p% of the dataset (flips traj1 and traj2)
    2. Trains the reward model on the corrupted dataset
    3. Computes predicted margins for all samples
    4. Analyzes and logs results to wandb
    """
    # Step 1: Corrupt the dataset
    print(f"\n=== Corrupting {corrupt_percent*100:.1f}% of the dataset ===")
    debug_dataset = corrupt_dataset(dataset, corrupt_percent, seed)
    
    # Step 2: Split into train/val
    training_set_size = math.floor(split_ratio * len(debug_dataset))
    train_set, val_set = random_split(
        debug_dataset, lengths=[training_set_size, len(debug_dataset) - training_set_size]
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
    
    # Step 3: Setup wandb logger
    if "WANDB_DIR" not in os.environ:
        os.environ["WANDB_DIR"] = "/uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/"
    
    # Update model ID to include corruption info
    reward_model_id = f"{reward_model_id}_corrupt{int(corrupt_percent*100)}perc"
    checkpoint_path = os.path.join(save_path, f"{reward_model_id}.ckpt")
    if os.path.exists(checkpoint_path):
        print(f"Checkpoint already exists at {checkpoint_path}. Skipping training.")
        return reward_model
        
    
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
            "maximum_epochs": maximum_epochs,
            "num_ensemble_models": num_ensemble_models,
            "split_ratio": split_ratio,
            "corrupt_percent": corrupt_percent,
            "l2_weight": l2_weight,
        },
    )
    
    # Step 4: Setup checkpoints
    intermediate_ckpt_dir = os.path.join(save_path, "intermediate_ckpts")
    os.makedirs(intermediate_ckpt_dir, exist_ok=True)
    
    intermediate_checkpoint_callback = ModelCheckpoint(
        dirpath=intermediate_ckpt_dir,
        filename=f"{reward_model_id}_intermediate",
        monitor="val_loss",
        save_top_k=1,
    )
    
    # Step 5: Train the model
    callbacks_list = [
        EarlyStopping(monitor="val_loss", mode="min", patience=5),
        intermediate_checkpoint_callback,
    ]
    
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
    
    # Step 6: Load best model (if checkpoint exists, otherwise use current model)
    best_model_path = intermediate_checkpoint_callback.best_model_path
    final_checkpoint_path = os.path.join(save_path, f"{reward_model_id}.ckpt")
    os.makedirs(save_path, exist_ok=True)
    
    if best_model_path and os.path.exists(best_model_path):
        try:
            # Try to load from checkpoint with map_location
            reward_model = type(reward_model).load_from_checkpoint(
                best_model_path, 
                map_location=device
            )
            print(f"Loaded best model from checkpoint: {best_model_path}")
            
            # Copy best checkpoint to save directory for long-term storage
            shutil.copy2(best_model_path, final_checkpoint_path)
            print(f"Copied best model to: {final_checkpoint_path}")
        except Exception as e:
            # If loading fails, use the current model (which has been trained)
            print(f"Warning: Could not load checkpoint ({e}), using current model")
            reward_model = reward_model.to(device)
            
            # Save current model when checkpoint reload fails
            trainer.save_checkpoint(final_checkpoint_path)
            print(f"Saved current model to: {final_checkpoint_path}")
    else:
        # No checkpoint, use current model
        reward_model = reward_model.to(device)
        trainer.save_checkpoint(final_checkpoint_path)
        print(f"No checkpoint available; saved current model to: {final_checkpoint_path}")
    
    # Step 7: Compute predicted margins for all samples
    print("\n=== Computing predicted margins for all samples ===")
    predicted_margins = compute_all_predicted_margins(reward_model, debug_dataset, device)
    
    # Step 8: Analyze and log to wandb
    print("\n=== Analyzing corrupted samples ===")
    # Get corruption status - handle both DebugFeedbackDataset and Subset cases
    is_corrupted_list = debug_dataset.is_corrupted if hasattr(debug_dataset, 'is_corrupted') else [False] * len(debug_dataset)
    
    statistics_data, corruption_ratio_data = analyze_corrupted_samples(
        debug_dataset, predicted_margins, corrupt_percent
    )
    
    log_analysis_to_wandb(statistics_data, corruption_ratio_data, corrupt_percent)
    
    # Print summary
    print(f"\n=== Analysis Summary ===")
    n_corrupted = sum(is_corrupted_list) if isinstance(is_corrupted_list, list) else 0
    print(f"Corrupted samples: {n_corrupted}/{len(debug_dataset)}")
    if len(statistics_data['all_margins']) > 0:
        all_margins = np.array(statistics_data['all_margins'])
        print(f"Predicted margin statistics (entire dataset):")
        print(f"  Mean: {np.mean(all_margins):.4f}")
        print(f"  Median: {np.median(all_margins):.4f}")
        print(f"  Min: {np.min(all_margins):.4f}")
        print(f"  Max: {np.max(all_margins):.4f}")
        print(f"  Q1 (lower quartile): {np.percentile(all_margins, 25):.4f}")
        print(f"  Q3 (upper quartile): {np.percentile(all_margins, 75):.4f}")
    print("\nCorruption ratio by percentile (lowest margins first):")
    for percentile_key, ratio in corruption_ratio_data.items():
        print(f"  {percentile_key}: {ratio:.4f}")
    
    wandb.finish()

    # Optional second-stage training on pruned dataset
    if (
        train_on_pruned_dataset
        and prune_percent is not None
        and prune_percent > 0
        and prune_percent < 1
    ):
        if reward_model_builder is None:
            raise ValueError(
                "reward_model_builder is required when training on pruned dataset."
            )
        dataset_size = len(debug_dataset)
        n_prune = int(dataset_size * prune_percent)
        if n_prune <= 0:
            print("Prune percent too small; skipping pruned training.")
        elif n_prune >= dataset_size:
            print("Prune percent too large; skipping pruned training.")
        else:
            print(
                f"\n=== Training on pruned dataset (removing lowest {prune_percent*100:.1f}% margins) ==="
            )
            sorted_indices = np.argsort(predicted_margins)
            keep_indices = sorted_indices[n_prune:]
            pruned_dataset = Subset(debug_dataset, keep_indices)
            print(
                f"Pruned dataset size: {len(pruned_dataset)} (removed {n_prune} samples)"
            )

            pruned_reward_model_id = (
                reward_model_id + f"_prune{int(prune_percent * 100)}perc"
            )
            pruned_checkpoint_path = os.path.join(
                save_path, f"{pruned_reward_model_id}.ckpt"
            )
            if os.path.exists(pruned_checkpoint_path):
                print(
                    f"Checkpoint already exists at {pruned_checkpoint_path}. Skipping pruned training."
                )
            else:
                pruned_reward_model = reward_model_builder()

                pruned_training_set_size = math.floor(
                    split_ratio * len(pruned_dataset)
                )
                pruned_train_set, pruned_val_set = random_split(
                    pruned_dataset,
                    lengths=[
                        pruned_training_set_size,
                        len(pruned_dataset) - pruned_training_set_size,
                    ],
                )

                pruned_train_loader = DataLoader(
                    pruned_train_set,
                    batch_size=num_ensemble_models,
                    shuffle=True,
                    pin_memory=True,
                    num_workers=0,
                    drop_last=True,
                )

                pruned_val_loader = DataLoader(
                    pruned_val_set,
                    batch_size=num_ensemble_models,
                    pin_memory=True,
                    num_workers=1,
                    drop_last=True,
                )

                pruned_wandb_logger = WandbLogger(
                    project=wandb_project_name,
                    name=pruned_reward_model_id,
                    save_dir=os.environ.get(
                        "WANDB_DIR", "/uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/"
                    ),
                    notes=socket.gethostname(),
                    config={
                        "feedback_type": feedback_type,
                        "noise_level": noise_level,
                        "seed": seed,
                        "environment": environment,
                        "n_feedback": n_feedback,
                        "algorithm": algorithm,
                        "maximum_epochs": maximum_epochs,
                        "num_ensemble_models": num_ensemble_models,
                        "split_ratio": split_ratio,
                        "corrupt_percent": corrupt_percent,
                        "prune_percent": prune_percent,
                        "l2_weight": l2_weight,
                        "train_on_pruned_dataset": True,
                    },
                )

                pruned_intermediate_ckpt_dir = os.path.join(
                    save_path, "intermediate_ckpts"
                )
                os.makedirs(pruned_intermediate_ckpt_dir, exist_ok=True)
                pruned_checkpoint_callback = ModelCheckpoint(
                    dirpath=pruned_intermediate_ckpt_dir,
                    filename=f"{pruned_reward_model_id}_intermediate",
                    monitor="val_loss",
                    save_top_k=1,
                )

                pruned_trainer = Trainer(
                    max_epochs=maximum_epochs,
                    accelerator="auto",
                    devices="auto",
                    log_every_n_steps=5,
                    gradient_clip_val=gradient_clip_value,
                    enable_progress_bar=enable_progress_bar,
                    logger=pruned_wandb_logger,
                    accumulate_grad_batches=32,
                    callbacks=[
                        EarlyStopping(monitor="val_loss", mode="min", patience=5),
                        pruned_checkpoint_callback,
                    ],
                )

                pruned_trainer.fit(pruned_reward_model, pruned_train_loader, pruned_val_loader)

                pruned_best_model_path = pruned_checkpoint_callback.best_model_path
                if pruned_best_model_path and os.path.exists(pruned_best_model_path):
                    try:
                        pruned_reward_model = type(pruned_reward_model).load_from_checkpoint(
                            pruned_best_model_path,
                            map_location=device,
                        )
                        shutil.copy2(pruned_best_model_path, pruned_checkpoint_path)
                        print(
                            f"Copied pruned best model to: {pruned_checkpoint_path}"
                        )
                    except Exception as e:
                        print(
                            f"Warning: Could not load pruned checkpoint ({e}), saving current model."
                        )
                        pruned_reward_model = pruned_reward_model.to(device)
                        pruned_trainer.save_checkpoint(pruned_checkpoint_path)
                else:
                    pruned_reward_model = pruned_reward_model.to(device)
                    pruned_trainer.save_checkpoint(pruned_checkpoint_path)
                    print(
                        f"No pruned checkpoint available; saved current model to: {pruned_checkpoint_path}"
                    )

                wandb.finish()
    
    return reward_model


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
        "--flip-percent",
        type=float,
        required=True,
        help="Percentage of data points to flip (corrupt) - required for debugging",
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
    parser.add_argument(
        "--train-on-pruned-dataset",
        default=False,
        action="store_true",
        help="After training on corrupted dataset, prune lowest predicted margins and train another RM",
    )
    parser.add_argument(
        "--prune-percent",
        type=float,
        default=None,
        help="Percentage of lowest predicted margins to prune before second training",
    )
    
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_num
    os.environ["WANDB_DIR"] = "/uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/"
    
    if args.feedback_folder == "/uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/20k_feedback":
        args.max_epochs = 200
    
    if args.flip_percent is None:
        raise ValueError("--flip-percent is required for dataset debugging")

    if args.train_on_pruned_dataset:
        if args.prune_percent is None:
            raise ValueError("--prune-percent is required when training on pruned dataset")
        if not (0 <= args.prune_percent < 1):
            raise ValueError("--prune-percent must be between 0 and 1")
    
    TrainingUtils.set_seeds(args.seed)
    environment = TrainingUtils.setup_environment(
        args.environment, save_reset_wrapper=False
    )
    
    feedback_id, model_id = TrainingUtils.get_model_ids(args)
    
    # Setup reward model builder
    def reward_model_builder():
        if args.l2_weight is not None:
            return LightningNetworkWithL2LastLayer(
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
        return (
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

    reward_model = reward_model_builder()
    
    # Load dataset
    dataset = LoadFeedbackDataset(
        os.path.join(args.feedback_folder, f"{feedback_id}.pkl"),
        args.feedback_type,
        args.n_feedback,
        noise_level=0,
        env=environment if args.feedback_type == "demonstrative" else None,
        env_name=args.environment,
        seed=args.seed,
        discount_factor=discount_factors.get(
            args.environment, 0.99
        ),
    )
    
    # Train with debugging
    train_reward_model_with_debug(
        reward_model,
        reward_model_builder,
        model_id,
        args.feedback_type,
        dataset,
        corrupt_percent=args.flip_percent,
        maximum_epochs=args.max_epochs,
        split_ratio=0.85,
        algorithm=args.algorithm,
        environment=args.environment,
        cpu_count=os.cpu_count() or 8,
        num_ensemble_models=args.n_ensemble,
        enable_progress_bar=not args.no_loading_bar,
        noise_level=0,
        n_feedback=args.n_feedback,
        seed=args.seed,
        save_path=args.save_folder,
        device=TrainingUtils.get_device(),
        l2_weight=args.l2_weight,
        train_on_pruned_dataset=args.train_on_pruned_dataset,
        prune_percent=args.prune_percent,
    )


if __name__ == "__main__":
    main()

# python -m dataset_debug.train_with_debug --environment HalfCheetah-v5 --feedback-folder /uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/nopick_feedback/dense --save-folder /uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/debug_rms --algorithm sac --feedback-type comparative --n-feedback 10000 --flip-percent 0.4 --max-epochs 100 --seed 12 --cuda_num 0 --l2-weight 0.01