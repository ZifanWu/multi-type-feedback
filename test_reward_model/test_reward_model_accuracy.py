"""Module for testing reward model accuracy."""

import os
import glob
import argparse
import socket
import numpy as np
import torch
import gymnasium as gym
from pytorch_lightning.loggers import WandbLogger
import wandb
from typing import List, Tuple

from multi_type_feedback.networks import (
    LightningCnnNetwork,
    LightningNetwork,
    LightningNetworkWithL2LastLayer,
    calculate_single_reward_loss,
)
from multi_type_feedback.feedback_dataset import LoadFeedbackDataset
from multi_type_feedback.utils import TrainingUtils

# Discount factors for different environments (same as train_reward_model.py)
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


def construct_model_id(
    algorithm: str,
    environment: str,
    seed: int,
    prune_percent: float = None,
    prune_from_highest: bool = False,
    metric: str = 'gt_return',
    initial_epochs: int = None,
    l2_weight: float = None,
    use_same_seed_for_second_stage: bool = False,
) -> str:
    """Construct model_id using the same logic as train_RL_agent.py."""
    env_name = (
        environment
        if "ALE" not in environment
        else environment.replace("/", "-")
    )
    feedback_id = f"{algorithm}_{env_name}_{seed}"
    model_id = f"{feedback_id}_comparative_{seed}"
    
    if prune_percent is not None and prune_percent > 0:
        model_id = model_id + "_{}_{}perc_".format(metric, int(prune_percent * 100))
        model_id = model_id + "pruned_from_highest" if prune_from_highest else model_id + "pruned_from_lowest"
    if initial_epochs is not None:
        model_id = model_id + f"_initial{initial_epochs}"
    if l2_weight is not None:
        l2_str = str(l2_weight).replace('.', '')
        model_id = model_id + f"_l2{l2_str}"
    if metric == 'sec_pred_margin':
        seed_suffix = "same_seed" if use_same_seed_for_second_stage else "diff_seed"
        model_id = model_id + f"_sec_{seed_suffix}"
    
    return model_id


class CombinedFeedbackDataset:
    """Custom dataset class to combine multiple FeedbackDatasets."""
    
    def __init__(self, datasets: List[LoadFeedbackDataset]):
        self.datasets = datasets
        self.cumulative_sizes = np.cumsum([len(d) for d in datasets])
        self.total_size = self.cumulative_sizes[-1] if len(self.cumulative_sizes) > 0 else 0
    
    def __len__(self):
        return self.total_size
    
    def __getitem__(self, idx):
        if idx < 0:
            if -idx > len(self):
                raise ValueError("absolute value of index should not exceed dataset length")
            idx = len(self) + idx
        dataset_idx = np.searchsorted(self.cumulative_sizes, idx + 1, side='left')
        if dataset_idx == 0:
            sample_idx = idx
        else:
            sample_idx = idx - self.cumulative_sizes[dataset_idx - 1]
        return self.datasets[dataset_idx][sample_idx]


def load_test_dataset(
    feedback_folder: str,
    environment: str,
    algorithm: str,
    seed: int,
    in_distribution: bool,
    n_feedback: int = -1,
    noise_level: float = 0.0,
):
    """
    Load test dataset based on in_distribution flag.
    
    Args:
        feedback_folder: Folder containing pkl files
        environment: Environment name
        algorithm: Algorithm name
        seed: Seed value
        in_distribution: If True, load single matching file; if False, load all files with environment (excluding the matching one)
        n_feedback: Number of feedback samples to use (-1 for all)
        noise_level: Noise level for dataset
    
    Returns:
        Dataset: The loaded test dataset
    """
    feedback_type = "comparative"
    env_name = (
        environment
        if "ALE" not in environment
        else environment.replace("/", "-")
    )
    feedback_id = f"{algorithm}_{env_name}_{seed}"
    matching_file = os.path.join(feedback_folder, f"{feedback_id}.pkl")
    
    # Setup environment for dataset loading
    tmp_env = TrainingUtils.setup_environment(environment, save_reset_wrapper=False)
    discount_factor = discount_factors.get(environment, 0.99)
    action_is_discrete = isinstance(tmp_env.action_space, gym.spaces.Discrete)
    
    if in_distribution:
        # Load single matching file
        if not os.path.exists(matching_file):
            raise FileNotFoundError(f"Feedback file not found: {matching_file}")
        
        print(f"Loading in-distribution test data from: {matching_file}")
        dataset = LoadFeedbackDataset(
            matching_file,
            feedback_type,
            n_feedback,
            env_name=environment,
            noise_level=noise_level,
            env=tmp_env if feedback_type == "demonstrative" else None,
            seed=seed,
            discount_factor=discount_factor,
        )
        dataset.action_is_discrete = action_is_discrete
    else:
        # Load all files containing the environment (excluding the matching one)
        all_pkl_files = glob.glob(os.path.join(feedback_folder, "*.pkl"))
        matching_files = [
            f for f in all_pkl_files
            if env_name in os.path.basename(f) and f != matching_file
        ]
        
        if len(matching_files) == 0:
            raise ValueError(f"No matching pkl files found for environment {environment} (excluding {matching_file})")
        
        print(f"Found {len(matching_files)} out-of-distribution files for environment {environment}")
        print(f"Files: {[os.path.basename(f) for f in matching_files]}")
        
        # Load each file and sample 1/9 of its data
        datasets = []
        for pkl_file in matching_files:
            try:
                temp_dataset = LoadFeedbackDataset(
                    pkl_file,
                    feedback_type,
                    n_feedback=-1,  # Load all first
                    env_name=environment,
                    noise_level=noise_level,
                    env=tmp_env if feedback_type == "demonstrative" else None,
                    seed=seed,
                    discount_factor=discount_factor,
                )
                temp_dataset.action_is_discrete = action_is_discrete
                
                # Sample 1/9 of the data
                dataset_size = len(temp_dataset)
                sample_size = max(1, dataset_size // 9)
                np.random.seed(seed)
                indices = np.random.choice(dataset_size, size=sample_size, replace=False)
                # Create a subset by manually selecting items
                subset_targets = [temp_dataset.targets[i] for i in indices]
                subset_preds = [temp_dataset.preds[i] for i in indices]
                
                # Create a new dataset-like object
                class SubsetDataset:
                    def __init__(self, targets, preds, action_is_discrete):
                        self.targets = targets
                        self.preds = preds
                        self.action_is_discrete = action_is_discrete
                    
                    def __len__(self):
                        return len(self.targets)
                    
                    def __getitem__(self, idx):
                        return self.targets[idx], self.preds[idx]
                
                subset = SubsetDataset(subset_targets, subset_preds, action_is_discrete)
                datasets.append(subset)
                print(f"  Loaded {sample_size} samples from {os.path.basename(pkl_file)} (total: {dataset_size})")
            except Exception as e:
                print(f"Warning: Failed to load {pkl_file}: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        if len(datasets) == 0:
            raise ValueError("No datasets were successfully loaded")
        
        # Combine all datasets
        dataset = CombinedFeedbackDataset(datasets)
        print(f"Total test samples: {len(dataset)}")
    
    try:
        tmp_env.close()
    except Exception:
        pass
    
    return dataset


def compute_comparative_accuracy(
    reward_model: torch.nn.Module,
    dataset,
    device: str = "cuda",
) -> Tuple[float, int, int]:
    """
    Compute accuracy for comparative feedback.
    
    Returns:
        Tuple of (accuracy, correct_predictions, total_predictions)
    """
    reward_model.eval()
    correct = 0
    total = 0
    
    action_is_discrete = getattr(dataset, 'action_is_discrete', False)
    
    with torch.no_grad():
        for i in range(len(dataset)):
            target, pred = dataset[i]
            
            # For comparative feedback, target is a tuple of (traj1, traj2)
            # pred is the preferred index (1 means first trajectory is better, but in the dataset
            # comp[2] is 1, meaning the preference is stored as 1)
            # Actually, looking at the code, comp[2] is the preference value (1)
            # and the targets are ordered so that the first one is the better one
            if isinstance(target, tuple) and len(target) == 2:
                traj1, traj2 = target
                # traj1 and traj2 are tuples of (observations, actions)
                obs1, actions1 = traj1
                obs2, actions2 = traj2
                
                # Convert to tensors (they might already be tensors)
                if isinstance(obs1, np.ndarray):
                    obs1_tensor = torch.as_tensor(obs1, device=device, dtype=torch.float32)
                else:
                    obs1_tensor = obs1.to(device).float()
                
                if isinstance(actions1, np.ndarray):
                    actions1_tensor = torch.as_tensor(actions1, device=device, dtype=torch.float32)
                else:
                    actions1_tensor = actions1.to(device).float()
                
                if isinstance(obs2, np.ndarray):
                    obs2_tensor = torch.as_tensor(obs2, device=device, dtype=torch.float32)
                else:
                    obs2_tensor = obs2.to(device).float()
                
                if isinstance(actions2, np.ndarray):
                    actions2_tensor = torch.as_tensor(actions2, device=device, dtype=torch.float32)
                else:
                    actions2_tensor = actions2.to(device).float()
                
                # Add batch dimension
                if len(obs1_tensor.shape) == 2:
                    obs1_tensor = obs1_tensor.unsqueeze(0)  # (1, seq_len, obs_dim)
                if len(actions1_tensor.shape) == 2:
                    actions1_tensor = actions1_tensor.unsqueeze(0)  # (1, seq_len, action_dim)
                if len(obs2_tensor.shape) == 2:
                    obs2_tensor = obs2_tensor.unsqueeze(0)
                if len(actions2_tensor.shape) == 2:
                    actions2_tensor = actions2_tensor.unsqueeze(0)
                
                # Handle discrete actions (one-hot encoding)
                if action_is_discrete:
                    # actions are already indices, need to one-hot encode
                    # Get action space dimension from the model or environment
                    # For now, assume actions are already in the right format
                    pass
                
                # Compute rewards
                if reward_model.ensemble_count > 1:
                    obs1_tensor = obs1_tensor.expand(reward_model.ensemble_count, *obs1_tensor.shape[1:])
                    actions1_tensor = actions1_tensor.expand(reward_model.ensemble_count, *actions1_tensor.shape[1:])
                    obs2_tensor = obs2_tensor.expand(reward_model.ensemble_count, *obs2_tensor.shape[1:])
                    actions2_tensor = actions2_tensor.expand(reward_model.ensemble_count, *actions2_tensor.shape[1:])
                
                rewards1 = reward_model(obs1_tensor, actions1_tensor)
                rewards2 = reward_model(obs2_tensor, actions2_tensor)
                
                # Reshape if ensemble and sum over sequence
                if reward_model.ensemble_count > 1:
                    rewards1 = rewards1.view(reward_model.ensemble_count, -1, 1)
                    rewards2 = rewards2.view(reward_model.ensemble_count, -1, 1)
                    rewards1 = torch.mean(rewards1, dim=0).sum(dim=0)  # Sum over sequence
                    rewards2 = torch.mean(rewards2, dim=0).sum(dim=0)
                else:
                    if len(rewards1.shape) > 1:
                        rewards1 = rewards1.sum(dim=1)  # Sum over sequence
                    if len(rewards2.shape) > 1:
                        rewards2 = rewards2.sum(dim=1)  # Sum over sequence
                
                # Get scalar values
                if rewards1.dim() > 0:
                    rewards1 = rewards1.squeeze()
                if rewards2.dim() > 0:
                    rewards2 = rewards2.squeeze()
                
                # Predict which trajectory is better
                # In the dataset, the first trajectory in the tuple is the better one (when pred=1)
                # So if rewards1 > rewards2, we predict preference = 1 (first is better)
                predicted_preference = 0 if rewards1.item() > rewards2.item() else 1
                ground_truth = int(pred)  # This should be 1 if first is better
                
                if predicted_preference == ground_truth:
                    correct += 1
                total += 1
    
    accuracy = correct / total if total > 0 else 0.0
    return accuracy, correct, total


def main():
    parser = argparse.ArgumentParser(description="Test reward model accuracy")
    parser.add_argument("--environment", type=str, required=True, help="Environment name")
    parser.add_argument("--algorithm", type=str, required=True, help="Algorithm name")
    parser.add_argument("--seed", type=int, required=True, help="Seed value")
    parser.add_argument("--prune-percent", type=float, default=None, help="Prune percent")
    parser.add_argument("--prune-from-highest", action="store_true", default=False, help="Prune from highest")
    parser.add_argument("--in-distribution", action="store_true", default=False, help="Use in-distribution test data")
    parser.add_argument("--feedback-folder", type=str, default="feedback", help="Folder containing feedback pkl files")
    parser.add_argument("--reward-model-folder", type=str, default="reward_models", help="Folder containing reward models")
    parser.add_argument("--metric", type=str, default='gt_return', help="Metric used for pruning")
    parser.add_argument("--initial-epochs", type=int, default=None, help="Initial epochs for two-stage training")
    parser.add_argument("--l2-weight", type=float, default=None, help="L2 regularization weight")
    parser.add_argument("--use-same-seed-for-second-stage", action="store_true", default=False, help="Use same seed for second stage")
    parser.add_argument("--cuda_num", type=str, default="0", help="CUDA device number")
    parser.add_argument("--n-feedback", type=int, default=-1, help="Number of feedback samples to use (-1 for all)")
    parser.add_argument("--noise-level", type=float, default=0.0, help="Noise level")
    parser.add_argument("--wandb-project-name", type=str, default="reward-model-accuracy-test", help="Wandb project name")
    
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_num
    
    # Setup wandb directory
    if "WANDB_DIR" not in os.environ:
        os.environ["WANDB_DIR"] = "/uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/"
    
    device = TrainingUtils.get_device()
     
    # Construct model_id (always uses comparative feedback)
    model_id = construct_model_id(
        args.algorithm,
        args.environment,
        args.seed,
        args.prune_percent,
        args.prune_from_highest,
        args.metric,
        args.initial_epochs,
        args.l2_weight,
        args.use_same_seed_for_second_stage,
    )
    
    # Construct reward model path
    reward_model_path = os.path.join(args.reward_model_folder, f"{model_id}.ckpt")
    
    if not os.path.exists(reward_model_path):
        print(f"Reward model not found at {reward_model_path}")
        return
    
    print(f"Loading reward model from: {reward_model_path}")
    print(f"Model ID: {model_id}")
    
    # Setup environment to get observation and action spaces
    tmp_env = TrainingUtils.setup_environment(args.environment, save_reset_wrapper=False)
    obs_space = tmp_env.observation_space
    act_space = tmp_env.action_space
    try:
        tmp_env.close()
    except Exception:
        pass
    
    # Determine architecture
    if args.l2_weight is not None:
        architecture_cls = LightningNetworkWithL2LastLayer
    elif "ALE/" in args.environment or "procgen" in args.environment:
        architecture_cls = LightningCnnNetwork
    else:
        architecture_cls = LightningNetwork
    
    # Load reward model
    reward_model = architecture_cls.load_from_checkpoint(
        reward_model_path,
        map_location=device,
        input_spaces=(obs_space, act_space),
        action_hidden_dim=32,
        loss_function=calculate_single_reward_loss,
        learning_rate=1e-5,
    )
    reward_model.to(device)
    reward_model.eval()
    
    # Load test dataset
    print(f"\nLoading test dataset (in_distribution={args.in_distribution})...")
    test_dataset = load_test_dataset(
        args.feedback_folder,
        args.environment,
        args.algorithm,
        args.seed,
        args.in_distribution,
        args.n_feedback,
        args.noise_level,
    )
    
    print(f"Test dataset size: {len(test_dataset)}")
    
    # Initialize wandb
    run_name = f"test_{model_id}_in_dist_{args.in_distribution}"
    wandb_logger = WandbLogger(
        project=args.wandb_project_name,
        name=run_name,
        save_dir=os.environ.get("WANDB_DIR", "/uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/"),
        notes=socket.gethostname(),
        config={
            "environment": args.environment,
            "algorithm": args.algorithm,
            "seed": args.seed,
            "model_id": model_id,
            "in_distribution": args.in_distribution,
            "prune_percent": args.prune_percent,
            "prune_from_highest": args.prune_from_highest,
            "metric": args.metric,
            "initial_epochs": args.initial_epochs,
            "l2_weight": args.l2_weight,
            "use_same_seed_for_second_stage": args.use_same_seed_for_second_stage,
            "n_feedback": args.n_feedback,
            "noise_level": args.noise_level,
            "test_dataset_size": len(test_dataset),
            "reward_model_path": reward_model_path,
            "feedback_folder": args.feedback_folder,
            "reward_model_folder": args.reward_model_folder,
        },
    )
    
    # Compute accuracy for comparative feedback
    accuracy, correct, total = compute_comparative_accuracy(
        reward_model, test_dataset, device
    )
    print(f"\n=== Comparative Feedback Accuracy ===")
    print(f"Accuracy: {accuracy:.4f} ({correct}/{total})")
    
    # Log results to wandb
    # wandb.log({
    #     "test/accuracy": accuracy,
    # })
    if hasattr(wandb_logger, 'experiment') and wandb_logger.experiment is not None:
        wandb_logger.experiment.log({
            "test/accuracy": accuracy,
        })
    
    # Also log as summary metrics
    # wandb.summary["test_accuracy"] = accuracy
    
    wandb.finish()


if __name__ == "__main__":
    main()

# python test_reward_model/test_reward_model_accuracy.py --environment HalfCheetah-v5 --algorithm ppo --seed 1111 --in-distribution --feedback-folder /uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/nopick_feedback/dense --reward-model-folder /uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/nopick_reward_models/dense --cuda_num 0