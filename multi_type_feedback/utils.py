import argparse
import os
import random
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union, List

import gymnasium as gym
import numpy as np
import pandas as pd
import torch
import wandb
import socket
from gymnasium.wrappers import FrameStackObservation, TransformObservation
from minigrid.wrappers import FlatObsWrapper
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.atari_wrappers import AtariWrapper
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    VecEnv,
    VecEnvWrapper,
    VecNormalize,
)
from pytorch_lightning import Callback, LightningModule
from torch.utils.data import Subset

from multi_type_feedback.save_reset_wrapper import SaveResetEnvWrapper
from train_baselines.utils import ppo_make_metaworld_env
from train_baselines.wrappers import Gym3ToGymnasium

try:
    import minigrid
except ImportError:
    print("Cannot import minigrid")

try:
    import highway_env
except ImportError:
    print("Cannot import highway env")

try:
    from procgen import ProcgenGym3Env
except ImportError:
    print("Cannot import procgen")


class TrainingUtils:
    @staticmethod
    def setup_environment(
        env_name: str, seed: Optional[int] = None, save_reset_wrapper: bool = True
    ) -> gym.Env:
        """Create and configure the environment based on the environment name."""
        if "procgen" in env_name:
            _, short_name, _ = env_name.split("-")
            environment = Gym3ToGymnasium(ProcgenGym3Env(num=1, env_name=short_name))
            environment = TransformObservation(
                environment, lambda obs: obs["rgb"], environment.observation_space
            )
        elif "ALE/" in env_name:
            environment = FrameStackObservation(AtariWrapper(gym.make(env_name)), 4)
            environment = TransformObservation(
                environment, lambda obs: obs.squeeze(-1), environment.observation_space
            )
        elif "MiniGrid" in env_name:
            environment = FlatObsWrapper(gym.make(env_name))
        elif "metaworld" in env_name:
            environment_name = env_name.replace("metaworld-", "")
            # Always pass a seed to avoid TypeError when seed is None/0
            seed_val = 0 if seed is None else seed
            environment = ppo_make_metaworld_env(environment_name, seed_val)
        else:
            environment = gym.make(env_name)

        if save_reset_wrapper:
            environment = SaveResetEnvWrapper(environment)

        return environment

    @staticmethod
    def setup_base_parser() -> argparse.ArgumentParser:
        """Create a base argument parser with common arguments."""
        parser = argparse.ArgumentParser()
        parser.add_argument(
            "--environment", type=str, default="HalfCheetah-v5", help="Environment name"
        )
        parser.add_argument("--algorithm", type=str, default="ppo", help="RL algorithm")
        parser.add_argument("--seed", type=int, default=12, help="Random seed")
        parser.add_argument(
            "--n-feedback", type=int, default=-1, help="Number of feedback instances"
        )
        parser.add_argument(
            "--noise-level",
            type=float,
            default=0.0,
            help="Noise level to add to feedback/demonstrations",
        )
        parser.add_argument(
            "--wandb-project-name", default="dynamic_rlhf", help="W&B project name"
        )
        return parser

    @staticmethod
    def set_seeds(seed: int) -> None:
        """Set random seeds for reproducibility."""
        np.random.seed(seed)
        random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)

    @staticmethod
    def get_device() -> str:
        """Get the appropriate device (CPU/CUDA)."""
        return "cuda" if torch.cuda.is_available() else "cpu"

    @staticmethod
    def get_model_ids(args: argparse.Namespace) -> Tuple[str, str]:
        """Generate feedback and model IDs based on arguments."""
        env_name = (
            args.environment
            if "ALE" not in args.environment
            else args.environment.replace("/", "-")
        )
        feedback_id = f"{args.algorithm}_{env_name}_{args.seed}"
        model_id = (
            f"{feedback_id}_{getattr(args, 'feedback_type', 'default')}_{args.seed}"
        )

        if args.noise_level > 0.0:
            model_id = f"{model_id}_noise_{str(args.noise_level)}"
        # if args.n_feedback != -1:
        #     model_id = f"{model_id}_nfeedback_{str(args.n_feedback)}"

        return feedback_id, model_id

    @staticmethod
    def load_expert_models(
        env_name: str,
        algorithm: str,
        checkpoints_path: str,
        environment: gym.Env,
        top_n_models: Optional[int] = None,
    ) -> list:
        """Load expert models for the given environment."""
        expert_model_paths = [
            os.path.join(checkpoints_path, algorithm, model)
            for model in os.listdir(os.path.join(checkpoints_path, algorithm))
            if env_name in model
        ]

        if top_n_models:
            try:
                run_eval_scores = pd.read_csv(
                    os.path.join(checkpoints_path, "collected_results.csv")
                )
                run_eval_scores = (
                    run_eval_scores.loc[run_eval_scores["env"] == env_name]
                    .sort_values(by=["eval_score"], ascending=False)
                    .head(top_n_models)["run"]
                    .to_list()
                )
                expert_model_paths = [
                    path
                    for path in expert_model_paths
                    if path.split(os.path.sep)[-1] in run_eval_scores
                ]
            except:
                print("[WARN] No eval benchmark results available.")

        expert_models = []
        model_class = PPO if algorithm == "ppo" else SAC

        for expert_model_path in expert_model_paths:
            if os.path.isfile(
                os.path.join(expert_model_path, env_name, "vecnormalize.pkl")
            ):
                norm_env = VecNormalize.load(
                    os.path.join(expert_model_path, env_name, "vecnormalize.pkl"),
                    DummyVecEnv([lambda: environment]),
                )
            else:
                norm_env = None

            model_path = os.path.join(
                expert_model_path,
                f"{env_name}.zip" if "ALE" not in env_name else "best_model.zip",
            )
            expert_models.append((model_class.load(model_path), norm_env))

        return expert_models

    @staticmethod
    def setup_wandb_logging(
        model_id: str,
        args: argparse.Namespace,
        additional_config: Optional[Dict[str, Any]] = None,
        wandb_project_name: str = "multi-type-feedback",
    ) -> Any:
        """Initialize W&B logging with given configuration."""
        config = {
            **vars(args),
            "seed": args.seed,
            "environment": args.environment,
            "n_feedback": args.n_feedback,
        }

        if additional_config:
            config.update(additional_config)

        return wandb.init(
            name=model_id,
            project=wandb_project_name,
            config=config,
            notes=socket.gethostname(),
            sync_tensorboard=True,
            monitor_gym=False,
            save_code=False,
        )


def get_project_root() -> Path:
    """Get the project root directory."""
    current_file = Path(__file__).resolve()
    if current_file.parent.name == "multi_type_feedback":
        return current_file.parent.parent
    return current_file.parent


class RewardVecEnvWrapper(VecEnvWrapper):
    """
    A vectorized environment wrapper that modifies the reward
    using a user-defined reward function `reward_fn`.

    :param venv: The vectorized environment to wrap.
    :param reward_fn: A callable that takes in (observations, actions)
                      and returns a modified reward vector.
    """

    def __init__(self, venv: VecEnv, reward_fn):
        super().__init__(venv)
        self.reward_fn = reward_fn
        self.last_actions = None

    def step_async(self, actions: np.ndarray) -> None:
        """
        Forward the actions to the underlying environment asynchronously
        but store them so that we can modify the rewards in step_wait.
        """
        self.last_actions = actions
        self.venv.step_async(actions)

    def step_wait(self):
        """
        Wait for the environment to complete the step, then fetch the data:
        observations, rewards, dones, infos.
        We then apply the custom reward function to generate new rewards
        based on the last actions and the resulting observations.
        """
        obs, rewards, dones, infos = self.venv.step_wait()

        new_rewards = self.reward_fn(obs, self.last_actions)

        return obs, new_rewards, dones, infos

    def reset(self):
        """
        Reset the environment and return initial observations.
        """
        return self.venv.reset()


# ============================================================================
# Reward Model Training Utilities
# ============================================================================

class PredictedMarginLogger(Callback):
    """
    Callback to log predicted margins for a fixed set of data points every N epochs.
    """
    
    def __init__(
        self,
        dataset: Union[Any, Subset],  # FeedbackDataset or Subset
        sample_indices: List[int],
        device: str = "cuda",
        log_interval: int = 10,
        epoch_offset: int = 0,
    ):
        """
        Args:
            dataset: The dataset to sample from
            sample_indices: List of indices to track (should be indices in the final training dataset)
            device: Device to run inference on
            log_interval: Log every N epochs
            epoch_offset: Offset to add to current epoch for logging (for two-stage training)
        """
        super().__init__()
        self.dataset = dataset
        self.sample_indices = sample_indices
        self.device = device
        self.log_interval = log_interval
        self.epoch_offset = epoch_offset
        self.metrics_defined = False
    
    def on_train_start(self, trainer, pl_module):
        """Define metrics with epoch as x-axis."""
        if hasattr(trainer.logger, 'experiment') and trainer.logger.experiment is not None:
            # Define metrics for each tracked sample with epoch as x-axis
            for sample_idx in range(len(self.sample_indices)):
                trainer.logger.experiment.define_metric(
                    f"tracked_predicted_margin/sample_{sample_idx}",
                    step_metric="epoch"
                )
            self.metrics_defined = True
    
    def on_train_epoch_end(self, trainer, pl_module):
        """Log predicted margins every log_interval epochs."""
        current_epoch = trainer.current_epoch
        global_epoch = current_epoch + self.epoch_offset
        
        # Log every log_interval epochs (including epoch 0)
        if current_epoch % self.log_interval == 0:
            # Ensure metrics are defined (in case on_train_start wasn't called or logger wasn't ready)
            if hasattr(trainer.logger, 'experiment') and trainer.logger.experiment is not None:
                if not self.metrics_defined:
                    # Define metrics for each tracked sample with epoch as x-axis
                    for sample_idx in range(len(self.sample_indices)):
                        trainer.logger.experiment.define_metric(
                            f"tracked_predicted_margin/sample_{sample_idx}",
                            step_metric="epoch"
                        )
                    self.metrics_defined = True
            
            margins = []
            pl_module.eval()
            pl_module = pl_module.to(self.device)
            
            with torch.no_grad():
                for sample_idx, idx in enumerate(self.sample_indices):
                    # Handle Subset case - need to map to original dataset indices
                    if isinstance(self.dataset, Subset):
                        original_idx = self.dataset.indices[idx]
                        actual_dataset = self.dataset.dataset
                    else:
                        original_idx = idx
                        actual_dataset = self.dataset
                    
                    # Get data point
                    targets, pred = actual_dataset[original_idx]
                    
                    # Extract observation-action pairs
                    ((obs1, actions1), (obs2, actions2)) = targets
                    
                    # Get ground truth preference
                    # pred == 0 means traj1 is better, pred == 1 means traj2 is better
                    gt_preference = pred
                    
                    # Add batch dimension
                    obs1_batch = obs1.unsqueeze(0).to(self.device)
                    actions1_batch = actions1.unsqueeze(0).to(self.device)
                    obs2_batch = obs2.unsqueeze(0).to(self.device)
                    actions2_batch = actions2.unsqueeze(0).to(self.device)
                    
                    # Get model predictions
                    rewards1 = pl_module(obs1_batch, actions1_batch).sum(dim=1)
                    rewards2 = pl_module(obs2_batch, actions2_batch).sum(dim=1)
                    
                    # Convert to probabilities
                    total1 = rewards1.item()
                    total2 = rewards2.item()
                    
                    # Calculate probabilities
                    prob_traj1_better = torch.sigmoid(torch.tensor(total1 - total2)).item()
                    prob_traj2_better = torch.sigmoid(torch.tensor(total2 - total1)).item()
                    
                    # Compute margin: p(正确预测) - p(错误预测)
                    if gt_preference == 1:  # traj2 is better
                        p_correct = prob_traj2_better
                        p_wrong = prob_traj1_better
                    else:  # traj1 is better (gt_preference == 0)
                        p_correct = prob_traj1_better
                        p_wrong = prob_traj2_better
                    
                    margin = p_correct - p_wrong
                    margins.append(margin)
                    
                    # Log individual margin for each sample point with epoch as x-axis
                    # Since we defined step_metric="epoch" in on_train_start, we need to log epoch as well
                    if hasattr(trainer.logger, 'experiment') and trainer.logger.experiment is not None:
                        trainer.logger.experiment.log({
                            f"tracked_predicted_margin/sample_{sample_idx}": margin,
                            "epoch": global_epoch,
                        })
            
            # Print summary for debugging
            if len(margins) > 0:
                print(f"Epoch {global_epoch}: Logged predicted margins for {len(margins)} tracked samples")
            
            pl_module.train()


def compute_ranking_retention(
    first_stage_margins: List[float],
    second_stage_margins: List[float],
    percentiles: List[float] = [0.1, 0.2, 0.3, 0.4, 0.5],
) -> dict:
    """
    Compute the retention rate of top-ranked samples from first stage in second stage.
    
    Args:
        first_stage_margins: Predicted margins from first stage training
        second_stage_margins: Predicted margins from second stage training
        percentiles: List of percentiles to check (e.g., [0.1, 0.2, 0.3, 0.4, 0.5] for top 10%, 20%, etc.)
    
    Returns:
        Dictionary with retention rates for each percentile
    """
    first_stage_margins = np.array(first_stage_margins)
    second_stage_margins = np.array(second_stage_margins)
    
    # Get indices sorted by first stage margins (descending - highest first)
    first_stage_sorted_indices = np.argsort(first_stage_margins)[::-1]
    
    # Get indices sorted by second stage margins (descending - highest first)
    second_stage_sorted_indices = np.argsort(second_stage_margins)[::-1]
    
    retention_rates = {}

    for p in percentiles:
        # Get top p% samples from first stage
        n_top = int(len(first_stage_margins) * p)
        top_first_stage_indices = set(first_stage_sorted_indices[:n_top])
        
        # Get top p% samples from second stage
        top_second_stage_indices = set(second_stage_sorted_indices[:n_top])
        
        # Calculate how many of first stage top p% are still in second stage top p%
        retained = len(top_first_stage_indices & top_second_stage_indices)
        retention_rate = retained / n_top if n_top > 0 else 0.0
        
        retention_rates[f"top_{int(p*100)}pct"] = retention_rate

    return retention_rates


def compute_and_log_ranking_retention(
    reward_model: LightningModule,
    original_dataset: Any,  # FeedbackDataset
    first_stage_margins_full: List[float],
    device: str = "cuda",
) -> None:
    """
    Compute and log ranking retention metrics comparing first and second stage models.
    
    Args:
        reward_model: Trained second stage reward model
        original_dataset: Original full dataset (before pruning)
        first_stage_margins_full: Predicted margins from first stage on full dataset
        device: Device to run inference on
    """
    from multi_type_feedback.feedback_dataset import FeedbackDataset
    
    print("\n=== Computing ranking retention metrics ===")
    # Compute predicted margins from second stage model on FULL dataset (including pruned samples)
    # Even though training used pruned dataset, we compute margins on all samples for comparison
    print("Computing second stage predicted margins on full dataset...")
    second_stage_margins_full = compute_predicted_margins(reward_model, original_dataset, device, metric='sec_pred_margin')
    
    # Ensure both margin lists have the same length
    first_margins = first_stage_margins_full
    second_margins = second_stage_margins_full
    if len(first_margins) != len(second_margins):
        print(f"Warning: Margin list lengths don't match: "
              f"first_stage={len(first_margins)}, "
              f"second_stage={len(second_margins)}")
        min_len = min(len(first_margins), len(second_margins))
        first_margins = first_margins[:min_len]
        second_margins = second_margins[:min_len]

    # Filter out None values (samples without valid margins)
    valid_indices = [i for i, (m1, m2) in enumerate(zip(first_margins, second_margins)) 
                    if m1 is not None and m2 is not None]
    
    if len(valid_indices) > 0:
        valid_first_margins = [first_margins[i] for i in valid_indices]
        valid_second_margins = [second_margins[i] for i in valid_indices]
        
        # Compute ranking retention on full dataset
        retention_rates = compute_ranking_retention(
            valid_first_margins, 
            valid_second_margins,
            percentiles=[0.1, 0.2, 0.3, 0.4, 0.5]
        )
        
        # Log to wandb
        print(f"Ranking retention rates (on full dataset):")
        # Extract percentile values for x-axis (10, 20, 30, 40, 50)
        percentiles = [10, 20, 30, 40, 50]
        retention_values = [retention_rates[f"top_{p}pct"] for p in percentiles]
        
        # Define metric with percentile as x-axis
        wandb.define_metric("ranking_retention", step_metric="percentile")
        
        # Log all data points with percentile as x-axis
        for p, v in zip(percentiles, retention_values):
            print(f"  top_{p}%: {v:.4f}")
            wandb.log({"ranking_retention": v, "percentile": p})
        
        print(f"Logged ranking retention metrics to wandb")
    else:
        print("Warning: No valid margins found for ranking retention comparison")


def compute_mislabeled_ratio_by_bin(
    margins: List[float],
    dataset: Union[Any, Subset],  # FeedbackDataset or Subset
    bin_edges: np.ndarray,
    negative_bins_only: bool = True,
) -> dict:
    """
    Compute mislabeled ratio for each bin of predicted margins.
    
    A sample is mislabeled if the preference label doesn't match the true gap_diff:
    - gap_diff > 0 means traj2 has higher true return (should be pred == 1)
    - gap_diff < 0 means traj1 has higher true return (should be pred == 0)
    - If gap_diff > 0 but pred == 0, it's mislabeled
    - If gap_diff < 0 but pred == 1, it's mislabeled
    
    Args:
        margins: List of predicted margins (used only for binning)
        dataset: Dataset containing gap_diffs and preds (can be Subset)
        bin_edges: Bin edges from histogram
        negative_bins_only: If True, only compute for bins with negative margins (first 5 bins)
    
    Returns:
        Dictionary mapping bin labels to mislabeled ratios
    """
    margins_array = np.array(margins)
    
    # Get gap_diffs, preds, original_preferences, and original_opt_gaps from dataset (handle Subset case)
    if isinstance(dataset, Subset):
        original_dataset = dataset.dataset
        subset_indices = dataset.indices
        gap_diffs = getattr(original_dataset, 'gap_diffs', None)
        preds = getattr(original_dataset, 'preds', None)
        original_preferences = getattr(original_dataset, 'original_preferences', None)
        original_opt_gaps = getattr(original_dataset, 'original_opt_gaps', None)
        if gap_diffs is not None:
            # Map gap_diffs to subset indices
            gap_diffs = [gap_diffs[i] if i < len(gap_diffs) else None for i in subset_indices]
        if preds is not None:
            # Map preds to subset indices
            preds = [preds[i] if i < len(preds) else None for i in subset_indices]
        if original_preferences is not None:
            # Map original_preferences to subset indices
            original_preferences = [original_preferences[i] if i < len(original_preferences) else None for i in subset_indices]
    else:
        gap_diffs = getattr(dataset, 'gap_diffs', None)
        preds = getattr(dataset, 'preds', None)
        original_preferences = getattr(dataset, 'original_preferences', None)
        original_opt_gaps = getattr(dataset, 'original_opt_gaps', None)
    
    # Recompute signed gap_diffs from original_preferences and original_opt_gaps if available
    if original_preferences is not None and original_opt_gaps is not None:
        signed_gap_diffs = []
        for comp in original_preferences:
            if comp is None or len(comp) < 2:
                signed_gap_diffs.append(None)
            else:
                seg_a_idx, seg_b_idx = comp[0], comp[1]
                if seg_a_idx < len(original_opt_gaps) and seg_b_idx < len(original_opt_gaps):
                    # Compute signed gap_diff: opt_gaps[a] - opt_gaps[b]
                    # gap_diff > 0 means seg_a has larger gap (smaller return), so seg_b is better
                    # gap_diff < 0 means seg_a has smaller gap (larger return), so seg_a is better
                    signed_gap_diff = original_opt_gaps[seg_a_idx] - original_opt_gaps[seg_b_idx]
                    signed_gap_diffs.append(signed_gap_diff)
                else:
                    signed_gap_diffs.append(None)
        gap_diffs = signed_gap_diffs
        print(f"Recomputed {len([g for g in gap_diffs if g is not None])} signed gap_diffs from original_preferences")
    
    if gap_diffs is None or preds is None or len(gap_diffs) != len(margins) or len(preds) != len(margins):
        print("Warning: gap_diffs or preds not available or length mismatch, skipping mislabeled ratio computation")
        return {}
    
    # Filter out None values
    valid_indices = [i for i, (m, g, p) in enumerate(zip(margins, gap_diffs, preds)) 
                    if m is not None and g is not None and p is not None]
    
    if len(valid_indices) == 0:
        print("Warning: No valid margin-gap_diff-pred pairs found")
        return {}
    
    valid_margins = np.array([margins[i] for i in valid_indices])
    valid_gap_diffs = np.array([gap_diffs[i] for i in valid_indices])
    valid_preds = np.array([preds[i] for i in valid_indices])
    
    # Assign each margin to a bin
    # np.digitize returns the index of the bin that the value belongs to
    # For value in [bin_edges[i], bin_edges[i+1]), it returns i+1
    # So we subtract 1 to get the bin index (0-based)
    bin_indices = np.digitize(valid_margins, bin_edges) - 1
    # Handle edge case: values exactly at the rightmost edge go to the last bin
    bin_indices = np.clip(bin_indices, 0, len(bin_edges) - 2)
    
    # Create bin labels
    bin_labels = [f"[{bin_edges[i]:.2f}, {bin_edges[i+1]:.2f})" for i in range(len(bin_edges) - 1)]
    
    mislabeled_ratios = {}
    
    # Process each bin
    for bin_idx in range(len(bin_edges) - 1):
        bin_label = bin_labels[bin_idx]
        bin_mask = bin_indices == bin_idx
        
        # Skip if negative_bins_only and this is not a negative bin (bins 0-4 are negative)
        if negative_bins_only and bin_idx >= 5:
            continue
        
        samples_in_bin = np.sum(bin_mask)
        if samples_in_bin == 0:
            mislabeled_ratios[bin_label] = 0.0
            continue
        
        # Get gap_diffs and preds for this bin
        bin_gap_diffs = valid_gap_diffs[bin_mask]
        bin_preds = valid_preds[bin_mask]
        
        # A sample is mislabeled if:
        # - gap_diff > 0 (traj2 has higher true return, should be pred == 1) but pred == 0
        # - gap_diff < 0 (traj1 has higher true return, should be pred == 0) but pred == 1
        mislabeled_mask = ((bin_gap_diffs > 0) & (bin_preds == 0)) | ((bin_gap_diffs < 0) & (bin_preds == 1))
        n_mislabeled = np.sum(mislabeled_mask)
        
        mislabeled_ratio = (n_mislabeled / samples_in_bin) * 100
        mislabeled_ratios[bin_label] = mislabeled_ratio
        
        print(f"  {bin_label}: {n_mislabeled}/{samples_in_bin} mislabeled ({mislabeled_ratio:.2f}%)")
    
    return mislabeled_ratios


def compute_avg_abs_gap_diff_by_bin(
    margins: List[float],
    dataset: Union[Any, Subset],  # FeedbackDataset or Subset
    bin_edges: np.ndarray,
) -> dict:
    """
    Compute average absolute gap_diff for each bin of predicted margins.
    
    Args:
        margins: List of predicted margins (used only for binning)
        dataset: Dataset containing gap_diffs (can be Subset)
        bin_edges: Bin edges from histogram
    
    Returns:
        Dictionary mapping bin labels to average absolute gap_diff
    """
    margins_array = np.array(margins)
    
    # Get gap_diffs, original_preferences, and original_opt_gaps from dataset (handle Subset case)
    if isinstance(dataset, Subset):
        original_dataset = dataset.dataset
        subset_indices = dataset.indices
        gap_diffs = getattr(original_dataset, 'gap_diffs', None)
        original_preferences = getattr(original_dataset, 'original_preferences', None)
        original_opt_gaps = getattr(original_dataset, 'original_opt_gaps', None)
        if gap_diffs is not None:
            # Map gap_diffs to subset indices
            gap_diffs = [gap_diffs[i] if i < len(gap_diffs) else None for i in subset_indices]
        if original_preferences is not None:
            # Map original_preferences to subset indices
            original_preferences = [original_preferences[i] if i < len(original_preferences) else None for i in subset_indices]
    else:
        gap_diffs = getattr(dataset, 'gap_diffs', None)
        original_preferences = getattr(dataset, 'original_preferences', None)
        original_opt_gaps = getattr(dataset, 'original_opt_gaps', None)
    
    # Recompute signed gap_diffs from original_preferences and original_opt_gaps if available
    if original_preferences is not None and original_opt_gaps is not None:
        signed_gap_diffs = []
        for comp in original_preferences:
            if comp is None or len(comp) < 2:
                signed_gap_diffs.append(None)
            else:
                seg_a_idx, seg_b_idx = comp[0], comp[1]
                if seg_a_idx < len(original_opt_gaps) and seg_b_idx < len(original_opt_gaps):
                    # Compute signed gap_diff: opt_gaps[a] - opt_gaps[b]
                    signed_gap_diff = original_opt_gaps[seg_a_idx] - original_opt_gaps[seg_b_idx]
                    signed_gap_diffs.append(signed_gap_diff)
                else:
                    signed_gap_diffs.append(None)
        gap_diffs = signed_gap_diffs
    
    # If we still don't have gap_diffs, try to use stored gap_diffs (which are abs(gap_diff))
    if gap_diffs is None or len(gap_diffs) != len(margins):
        print("Warning: gap_diffs not available or length mismatch, skipping avg abs gap_diff computation")
        return {}
    
    # Filter out None values
    valid_indices = [i for i, (m, g) in enumerate(zip(margins, gap_diffs)) 
                    if m is not None and g is not None]
    
    if len(valid_indices) == 0:
        print("Warning: No valid margin-gap_diff pairs found")
        return {}
    
    valid_margins = np.array([margins[i] for i in valid_indices])
    valid_gap_diffs = np.array([gap_diffs[i] for i in valid_indices])
    
    # Compute absolute values
    valid_abs_gap_diffs = np.abs(valid_gap_diffs)
    
    # Assign each margin to a bin
    bin_indices = np.digitize(valid_margins, bin_edges) - 1
    bin_indices = np.clip(bin_indices, 0, len(bin_edges) - 2)
    
    # Create bin labels
    bin_labels = [f"[{bin_edges[i]:.2f}, {bin_edges[i+1]:.2f})" for i in range(len(bin_edges) - 1)]
    
    avg_abs_gap_diffs = {}
    
    # Process each bin
    for bin_idx in range(len(bin_edges) - 1):
        bin_label = bin_labels[bin_idx]
        bin_mask = bin_indices == bin_idx
        
        samples_in_bin = np.sum(bin_mask)
        if samples_in_bin == 0:
            avg_abs_gap_diffs[bin_label] = 0.0
            continue
        
        # Get abs_gap_diffs for this bin
        bin_abs_gap_diffs = valid_abs_gap_diffs[bin_mask]
        
        # Compute average
        avg_abs_gap_diff = np.mean(bin_abs_gap_diffs)
        avg_abs_gap_diffs[bin_label] = avg_abs_gap_diff
        
        print(f"  {bin_label}: avg abs(gap_diff) = {avg_abs_gap_diff:.4f} ({samples_in_bin} samples)")
    
    return avg_abs_gap_diffs


def compute_predicted_margins(model: LightningModule, dataset: Any, device: str = "cuda", metric: str = 'predicted_margin') -> List[float]:
    """
    Compute predicted margins for each comparison in the dataset.
    
    For ensemble models (ensemble_count > 1), predictions are averaged across ensemble members.
    
    Args:
        model: Trained reward model (can be ensemble model with ensemble_count > 1)
        dataset: Dataset containing comparison pairs
        device: Device to run inference on
        metric: Metric type ('predicted_margin', 'sec_pred_margin', or 'sec_abs_pred_margin')
    
    Returns:
        List of predicted margins for each comparison
    """
    margins = []
    model.eval()
    model = model.to(device)  # Move model to device
    
    # Check if model is an ensemble model
    is_ensemble = hasattr(model, 'ensemble_count') and model.ensemble_count > 1
    
    with torch.no_grad():
        for i in range(len(dataset)):
            targets, _ = dataset[i]
            
            # Extract observation-action pairs
            ((obs1, actions1), (obs2, actions2)) = targets
            
            # Add batch dimension
            obs1_batch = obs1.unsqueeze(0).to(device)
            actions1_batch = actions1.unsqueeze(0).to(device)
            obs2_batch = obs2.unsqueeze(0).to(device)
            actions2_batch = actions2.unsqueeze(0).to(device)
            
            # Get model predictions
            if is_ensemble:
                # For ensemble models, expand inputs along ensemble dimension and average predictions
                ensemble_count = model.ensemble_count
                
                # Expand inputs: (1, segment_len, ...) -> (ensemble_count, segment_len, ...)
                obs1_expanded = obs1_batch.repeat(ensemble_count, 1, 1)
                actions1_expanded = actions1_batch.repeat(ensemble_count, 1, 1)
                obs2_expanded = obs2_batch.repeat(ensemble_count, 1, 1)
                actions2_expanded = actions2_batch.repeat(ensemble_count, 1, 1)
                
                # Get predictions from all ensemble members
                # Shape: (ensemble_count, segment_len, output_dim)
                pred1_all = model(obs1_expanded, actions1_expanded)
                pred2_all = model(obs2_expanded, actions2_expanded)
                
                # Sum over segment length: (ensemble_count, segment_len, output_dim) -> (ensemble_count, output_dim)
                rewards1_all = pred1_all.sum(dim=1)  # Shape: (ensemble_count, output_dim)
                rewards2_all = pred2_all.sum(dim=1)  # Shape: (ensemble_count, output_dim)
                
                # Average over ensemble members
                rewards1 = rewards1_all.mean(dim=0)  # Shape: (output_dim,)
                rewards2 = rewards2_all.mean(dim=0)  # Shape: (output_dim,)
                
                # Sum over output_dim if needed (usually output_dim=1, so this is just squeezing)
                if rewards1.dim() > 0:
                    total1 = rewards1.sum().item()
                else:
                    total1 = rewards1.item()
                    
                if rewards2.dim() > 0:
                    total2 = rewards2.sum().item()
                else:
                    total2 = rewards2.item()
            else:
                # For non-ensemble models, use original logic
                rewards1 = model(obs1_batch, actions1_batch).sum(dim=1)
                rewards2 = model(obs2_batch, actions2_batch).sum(dim=1)
                
                # Convert to probabilities
                total1 = rewards1.item()
                total2 = rewards2.item()
            
            # Calculate probabilities
            prob_traj1_better = torch.sigmoid(torch.tensor(total1 - total2)).item()
            prob_traj2_better = torch.sigmoid(torch.tensor(total2 - total1)).item()
            
            # Compute margin
            if metric == 'predicted_margin' or metric == 'sec_abs_pred_margin':
                margin = abs(prob_traj1_better - prob_traj2_better)
            else:  # for sec_pred_margin and sec_abs_pred_margin, use signed margin
                # The difference between sec_pred_margin and sec_abs_pred_margin is only in pruning:
                # sec_abs_pred_margin uses absolute value during pruning (handled in prune_dataset)
                # Both compute the same signed margin here
                margin = prob_traj2_better - prob_traj1_better
            margins.append(margin)
    
    return margins


def compute_ensemble_std_margins(model: LightningModule, dataset: Any, device: str = "cuda") -> List[float]:
    """
    Compute ensemble standard deviation of predicted margins for each comparison in the dataset.
    
    For each sample, computes the predicted margin (without absolute value) for each ensemble member,
    then returns the standard deviation across ensemble members.
    
    Args:
        model: Trained reward model (must be ensemble model with ensemble_count > 1)
        dataset: Dataset containing comparison pairs
        device: Device to run inference on
    
    Returns:
        List of ensemble standard deviations of predicted margins for each comparison
    """
    std_margins = []
    model.eval()
    model = model.to(device)  # Move model to device
    
    # Check if model is an ensemble model
    if not (hasattr(model, 'ensemble_count') and model.ensemble_count > 1):
        raise ValueError("compute_ensemble_std_margins requires an ensemble model with ensemble_count > 1")
    
    ensemble_count = model.ensemble_count
    
    with torch.no_grad():
        for i in range(len(dataset)):
            targets, _ = dataset[i]
            
            # Extract observation-action pairs
            ((obs1, actions1), (obs2, actions2)) = targets
            
            # Add batch dimension
            obs1_batch = obs1.unsqueeze(0).to(device)
            actions1_batch = actions1.unsqueeze(0).to(device)
            obs2_batch = obs2.unsqueeze(0).to(device)
            actions2_batch = actions2.unsqueeze(0).to(device)
            
            # Expand inputs: (1, segment_len, ...) -> (ensemble_count, segment_len, ...)
            obs1_expanded = obs1_batch.repeat(ensemble_count, 1, 1)
            actions1_expanded = actions1_batch.repeat(ensemble_count, 1, 1)
            obs2_expanded = obs2_batch.repeat(ensemble_count, 1, 1)
            actions2_expanded = actions2_batch.repeat(ensemble_count, 1, 1)
            
            # Get predictions from all ensemble members
            # Shape: (ensemble_count, segment_len, output_dim)
            pred1_all = model(obs1_expanded, actions1_expanded)
            pred2_all = model(obs2_expanded, actions2_expanded)
            
            # Sum over segment length: (ensemble_count, segment_len, output_dim) -> (ensemble_count, output_dim)
            rewards1_all = pred1_all.sum(dim=1)  # Shape: (ensemble_count, output_dim)
            rewards2_all = pred2_all.sum(dim=1)  # Shape: (ensemble_count, output_dim)
            
            # Sum over output_dim if needed (usually output_dim=1, so this is just squeezing)
            if rewards1_all.dim() > 1:
                total1_all = rewards1_all.sum(dim=1)  # Shape: (ensemble_count,)
            else:
                total1_all = rewards1_all.squeeze(-1) if rewards1_all.dim() > 0 else rewards1_all
            
            if rewards2_all.dim() > 1:
                total2_all = rewards2_all.sum(dim=1)  # Shape: (ensemble_count,)
            else:
                total2_all = rewards2_all.squeeze(-1) if rewards2_all.dim() > 0 else rewards2_all
            
            # Calculate predicted margins for each ensemble member (without absolute value)
            # margin = prob_traj2_better - prob_traj1_better
            # Use vectorized operations for efficiency
            diff = total1_all - total2_all  # Shape: (ensemble_count,)
            prob_traj1_better = torch.sigmoid(diff)  # Shape: (ensemble_count,)
            prob_traj2_better = torch.sigmoid(-diff)  # Shape: (ensemble_count,)
            
            # Compute margins (without absolute value)
            margins_per_ensemble = prob_traj2_better - prob_traj1_better  # Shape: (ensemble_count,)
            
            # Compute standard deviation across ensemble members
            std_margin = margins_per_ensemble.std().item()
            std_margins.append(std_margin)
    
    return std_margins


def compute_info_gain_margins(model: LightningModule, dataset: Any, device: str = "cuda") -> List[float]:
    """
    Compute information gain for each comparison in the dataset.
    
    For each sample, computes the information gain based on ensemble predictions:
    - p_k: probability that model k predicts τ_1 is better
    - mean_p: ensemble average of p_k
    - total_entropy: entropy of mean_p
    - avg_entropy: average entropy across ensemble members
    - info_gain = total_entropy - avg_entropy
    
    Args:
        model: Trained reward model (must be ensemble model with ensemble_count > 1)
        dataset: Dataset containing comparison pairs
        device: Device to run inference on
    
    Returns:
        List of information gain values for each comparison
    """
    info_gains = []
    model.eval()
    model = model.to(device)  # Move model to device
    
    # Check if model is an ensemble model
    if not (hasattr(model, 'ensemble_count') and model.ensemble_count > 1):
        raise ValueError("compute_info_gain_margins requires an ensemble model with ensemble_count > 1")
    
    ensemble_count = model.ensemble_count
    eps = 1e-8  # Small epsilon to avoid log(0)
    
    with torch.no_grad():
        for i in range(len(dataset)):
            targets, _ = dataset[i]
            
            # Extract observation-action pairs
            ((obs1, actions1), (obs2, actions2)) = targets
            
            # Add batch dimension
            obs1_batch = obs1.unsqueeze(0).to(device)
            actions1_batch = actions1.unsqueeze(0).to(device)
            obs2_batch = obs2.unsqueeze(0).to(device)
            actions2_batch = actions2.unsqueeze(0).to(device)
            
            # Expand inputs: (1, segment_len, ...) -> (ensemble_count, segment_len, ...)
            obs1_expanded = obs1_batch.repeat(ensemble_count, 1, 1)
            actions1_expanded = actions1_batch.repeat(ensemble_count, 1, 1)
            obs2_expanded = obs2_batch.repeat(ensemble_count, 1, 1)
            actions2_expanded = actions2_batch.repeat(ensemble_count, 1, 1)
            
            # Get predictions from all ensemble members
            # Shape: (ensemble_count, segment_len, output_dim)
            pred1_all = model(obs1_expanded, actions1_expanded)
            pred2_all = model(obs2_expanded, actions2_expanded)
            
            # Sum over segment length: (ensemble_count, segment_len, output_dim) -> (ensemble_count, output_dim)
            rewards1_all = pred1_all.sum(dim=1)  # Shape: (ensemble_count, output_dim)
            rewards2_all = pred2_all.sum(dim=1)  # Shape: (ensemble_count, output_dim)
            
            # Sum over output_dim if needed (usually output_dim=1, so this is just squeezing)
            if rewards1_all.dim() > 1:
                total1_all = rewards1_all.sum(dim=1)  # Shape: (ensemble_count,)
            else:
                total1_all = rewards1_all.squeeze(-1) if rewards1_all.dim() > 0 else rewards1_all
            
            if rewards2_all.dim() > 1:
                total2_all = rewards2_all.sum(dim=1)  # Shape: (ensemble_count,)
            else:
                total2_all = rewards2_all.squeeze(-1) if rewards2_all.dim() > 0 else rewards2_all
            
            # Calculate p_k: probability that model k predicts τ_1 is better
            # p_k = sigmoid(total1 - total2)
            diff = total1_all - total2_all  # Shape: (ensemble_count,)
            p_k = torch.sigmoid(diff)  # Shape: (ensemble_count,)
            
            # Clamp to avoid log(0)
            p_k = torch.clamp(p_k, min=eps, max=1-eps)
            
            # Compute mean_p: ensemble average
            mean_p = p_k.mean()  # Scalar
            mean_p = torch.clamp(mean_p, min=eps, max=1-eps)
            
            # First term: total_entropy = -mean_p * log(mean_p) - (1-mean_p) * log(1-mean_p)
            total_entropy = -mean_p * torch.log(mean_p) - (1 - mean_p) * torch.log(1 - mean_p)
            
            # Second term: avg_entropy = mean_k[-p_k * log(p_k) - (1-p_k) * log(1-p_k)]
            individual_entropies = -p_k * torch.log(p_k) - (1 - p_k) * torch.log(1 - p_k)  # Shape: (ensemble_count,)
            avg_entropy = individual_entropies.mean()  # Scalar
            
            # Information gain
            info_gain = (total_entropy - avg_entropy).item()
            # if info_gain < 0:
            #     print(f"Warning: info_gain is negative: {info_gain}")
            #     import time
            #     time.sleep(10)
            info_gains.append(info_gain)
    
    return info_gains


def prune_dataset(
    dataset: Any,  # FeedbackDataset
    metric: str,
    prune_percent: float,
    prune_from_highest: bool = True,
) -> Union[Any, Subset]:  # FeedbackDataset or Subset
    """
    Prune dataset based on metric values or randomly.
    
    Args:
        dataset: The dataset to prune
        metric: Metric to use for pruning ('s_dist', 'predicted_margin', 'gt_return', 'random')
        prune_percent: Fraction of samples to remove (0.0 to 1.0)
        prune_from_highest: If True, removes samples with highest metric values; 
                           If False, removes samples with lowest metric values
                           (ignored for 'random' metric)
    
    Returns:
        Subset of the original dataset with pruned samples removed
    """
    if prune_percent is None or prune_percent <= 0:
        return dataset
    
    # Get metric values for filtering (must be accessed before creating Subset)
    original_dataset = dataset
    
    # Handle random pruning separately
    if metric == 'random':
        # For random pruning, use all valid indices from the dataset
        dataset_size = len(original_dataset)
        all_indices = list(range(dataset_size))
        
        # Calculate how many samples to keep
        n_samples_to_keep = int(dataset_size * (1 - prune_percent))
        n_samples_to_prune = dataset_size - n_samples_to_keep
        
        # Randomly select indices to keep
        np.random.shuffle(all_indices)
        final_indices = all_indices[:n_samples_to_keep]
        
        # Create subset of dataset
        pruned_dataset = Subset(original_dataset, final_indices)
        
        print(f"Randomly pruned {n_samples_to_prune} samples ({prune_percent*100:.1f}%)")
        print(f"Original dataset size: {len(original_dataset)}, "
              f"Pruned dataset size: {len(pruned_dataset)}")
        
        return pruned_dataset
    
    # Select values by metric for non-random pruning
    if metric == 's_dist':
        values_list = getattr(original_dataset, 's_dists', None)
        metric_name = 's_dists'
        use_absolute = False
    elif metric == 'predicted_margin' or metric == 'sec_pred_margin':
        values_list = getattr(original_dataset, 'predicted_margins', None)
        metric_name = 'predicted_margins'
        use_absolute = False
    elif metric == 'sec_abs_pred_margin':
        values_list = getattr(original_dataset, 'predicted_margins', None)
        metric_name = 'predicted_margins (absolute)'
        use_absolute = True
    elif metric == 'sec_ens_std':
        values_list = getattr(original_dataset, 'ens_std', None)
        metric_name = 'sec_ens_std'
        use_absolute = False
    elif metric == 'sec_info_gain':
        values_list = getattr(original_dataset, 'info_gain', None)
        metric_name = 'sec_info_gain'
        use_absolute = False
    elif metric == 'gt_return':
        values_list = getattr(original_dataset, 'gap_diffs', None)
        metric_name = 'gap_diffs'
        use_absolute = False
    else:
        values_list = None
        metric_name = metric
        use_absolute = False

    if values_list:
        # Filter out None values
        valid_indices = [i for i, v in enumerate(values_list) if v is not None]
        
        if valid_indices:
            # Gather metric values for valid indices
            valid_values = np.array([values_list[i] for i in valid_indices])
            # Apply absolute value if needed
            if use_absolute:
                valid_values = np.abs(valid_values)
            
            # Calculate how many samples to prune
            n_samples_to_prune = int(len(valid_values) * prune_percent)
            
            # Get indices to keep
            # Ascending order
            sorted_indices = np.argsort(valid_values)
            if prune_from_highest:
                # Drop highest values
                indices_to_keep = sorted_indices[:len(valid_values) - n_samples_to_prune]
            else:
                # Drop lowest values
                indices_to_keep = sorted_indices[n_samples_to_prune:]
            
            # Map back to original dataset indices
            final_indices = [valid_indices[i] for i in indices_to_keep]
            
            # Create subset of dataset
            pruned_dataset = Subset(original_dataset, final_indices)
            
            print(f"Pruned {n_samples_to_prune} samples ({prune_percent*100:.1f}%) "
                  f"{'with highest' if prune_from_highest else 'with lowest'} {metric_name}")
            print(f"Original dataset size: {len(original_dataset)}, "
                  f"Pruned dataset size: {len(pruned_dataset)}")
            
            return pruned_dataset
        else:
            print(f"No valid {metric_name} found, skipping pruning")
    else:
        print(f"Dataset has no {metric_name} attribute or it's empty, skipping pruning")
    
    return dataset
