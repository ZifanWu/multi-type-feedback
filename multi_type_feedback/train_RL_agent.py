"""Module for training an RL agent."""

import os
import typing
import glob
import collections

# register custom envs
import numpy
import torch
import gymnasium as gym
from imitation.rewards.reward_function import RewardFn
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common import logger as sb_logger

from multi_type_feedback.networks import (
    LightningCnnNetwork,
    LightningNetwork,
    LightningNetworkWithL2LastLayer,
    calculate_single_reward_loss,
)
from multi_type_feedback.utils import TrainingUtils
from multi_type_feedback.callbacks import ReturnStdSACCallback, PredictedRewardCallback
from train_baselines.exp_manager import ExperimentManager


class CustomReward(RewardFn):
    """Custom reward based on fine-tuned reward model."""

    def __init__(
        self,
        reward_model_cls: typing.Union[LightningNetwork, LightningCnnNetwork] = None,
        reward_model_path: list[str] = [],
        vec_env_norm_fn: typing.Callable = None,
        action_is_discrete: bool = False,
        action_dim: int = 1,
        environment_name: str = "HalfCheetah-v5",
        device: str = "cuda",
    ):
        """Initialize custom reward."""
        super().__init__()
        self.device = device

        # Build minimal env to recover input spaces for model reconstruction
        tmp_env_for_model = TrainingUtils.setup_environment(environment_name, save_reset_wrapper=False)
        obs_space = tmp_env_for_model.observation_space
        act_space = tmp_env_for_model.action_space
        try:
            tmp_env_for_model.close()
        except Exception:
            pass

        # loss_function is required by the constructor but unused during inference
        self.reward_model = reward_model_cls.load_from_checkpoint(
            reward_model_path,
            map_location=device,
            input_spaces=(obs_space, act_space),
            action_hidden_dim=32,
            loss_function=calculate_single_reward_loss,
            learning_rate=1e-5,
        )

        self.rewards = []
        self.expert_rewards = []
        self.counter = 0
        self.action_is_discrete = action_is_discrete
        self.n_discrete_actions = action_dim

    def _one_hot_encode_batch(self, actions: torch.Tensor) -> torch.Tensor:
        """
        Convert nested batch of discrete actions to one-hot encoded format.

        Args:
            actions: Tensor of shape (1, batch_size) containing discrete action indices

        Returns:
            one_hot_actions: Tensor of shape (1, batch_size, n_discrete_actions)
        """
        outer_batch, inner_batch = actions.shape
        one_hot = torch.zeros(
            (outer_batch, inner_batch, self.n_discrete_actions), device=self.device
        )
        actions = actions.long().unsqueeze(-1)  # Add dimension for scatter
        return one_hot.scatter_(2, actions, 1)

    def __call__(
        self,
        state: numpy.ndarray,
        actions: numpy.ndarray,
        next_state: numpy.ndarray,
        _done: numpy.ndarray,
    ) -> list:
        """Return reward given the current state."""

        state = torch.as_tensor(state, device=self.device, dtype=torch.float).unsqueeze(
            0
        )
        actions = torch.as_tensor(
            actions, device=self.device, dtype=torch.float
        ).unsqueeze(0)

        if self.action_is_discrete:
            actions = self._one_hot_encode_batch(actions)

        with torch.no_grad():
            if self.reward_model.ensemble_count > 1:
                state = state.expand(self.reward_model.ensemble_count, *state.shape[1:])
                actions = actions.expand(
                    self.reward_model.ensemble_count, *actions.shape[1:]
                )

            rewards = self.reward_model(
                state,
                actions,
            )
            # Reshape rewards to always have 3 dimensions: (ensemble_count, batch_size, 1)
            rewards = rewards.view(self.reward_model.ensemble_count, -1, 1)
            # Take mean across ensemble dimension (dim=0)
            mean_rewards = torch.mean(rewards, dim=0).squeeze(-1)

            return mean_rewards.cpu().numpy()


def main():
    parser = TrainingUtils.setup_base_parser()
    parser.add_argument(
        "--reward-model-folder",
        type=str,
        default="/uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/reward_models",
        help="Folder of trained reward models",
    )
    parser.add_argument(
        "--save-folder",
        type=str,
        default="/uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/trained_agents",
        help="Folder for finished feedback RL agents",
    )
    parser.add_argument(
        "--feedback-folder",
        type=str,
        default="/uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/nopick_feedback/dense",
        help="Folder to load feedback dataset from",
    )
    parser.add_argument(
        "--feedback-type", type=str, default="evaluative", help="Type of feedback"
    )
    parser.add_argument(
        "--metric", type=str, default='gt_return', 
        help="Metric name to monitor: gt_return, opt_adv, s_dist, "
    )
    parser.add_argument(
        "--prune-percent", type=float, default=None,
        help="Prune percent of the dataset: gt_return, opt_adv, s_dist, "
    )
    parser.add_argument(
        "--prune-from-highest", action="store_true", default=False,
        help="Prune from the highest metric value"
    )
    parser.add_argument(
        "--initial-epochs", type=int, default=None,
        help="Initial epochs for two-stage training"
    )
    parser.add_argument(
        "--l2-weight", type=float, default=None,
        help="L2 regularization weight for the last layer"
    )
    parser.add_argument(
        "--use-same-seed-for-second-stage", action="store_true", default=False,
        help="Use the same seed for the second stage training"
    )
    parser.add_argument(
        "--cuda_num", type=str,
    )
    parser.add_argument(
        "--return-std-log-interval",
        type=int,
        default=0,
        help="For SAC only: log return std every N env steps (0 to disable).",
    )
    parser.add_argument(
        "--return-std-k",
        type=int,
        default=5,
        help="For SAC only: number of base samples k for future policies.",
    )
    parser.add_argument(
        "--return-std-m",
        type=int,
        default=2,
        help="For SAC only: number of gradient steps m per base sample.",
    )
    parser.add_argument(
        "--return-std-episodes",
        type=int,
        default=100,
        help="For SAC only: number of rollout episodes per future policy.",
    )
    parser.add_argument(
        "--n-gradient-samples",
        type=int,
        default=256, # default batch size for SAC
        help="Number of samples to use for gradient covariance matrix computation",
    )
    parser.add_argument(
        "--n-gradient-clusters",
        type=int,
        default=5,
        help="Number of clusters for k-means clustering of gradient covariance matrix",
    )
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_num
    os.environ["WANDB_DIR"] = "/uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/"
    
    if args.reward_model_folder == "/uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/bt_reward_models/dense":
        args.feedback_folder = "/uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/bt_feedback/dense"
    else:
        args.feedback_folder = "/uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/nopick_feedback/dense"

    TrainingUtils.set_seeds(args.seed)
    _, model_id = TrainingUtils.get_model_ids(args)
    # print(model_id) #ppo_HalfCheetah-v5_1111_comparative_1111
    if args.prune_percent is not None and args.prune_percent > 0:
        model_id = model_id + "_{}_{}perc_".format(args.metric, int(args.prune_percent * 100))
        model_id = model_id + "pruned_from_highest" if args.prune_from_highest else model_id + "pruned_from_lowest"
    if args.initial_epochs is not None:
        assert args.initial_epochs is not None, "Initial epochs are required for two-stage training"
        model_id = model_id + f"_initial{args.initial_epochs}"
    if args.l2_weight is not None:
        # Remove decimal point from l2_weight (e.g., 0.01 -> 001, 0.001 -> 0001)
        l2_str = str(args.l2_weight).replace('.', '')
        model_id = model_id + f"_l2{l2_str}"
    if args.metric == 'sec_pred_margin':
        seed_suffix = "same_seed" if args.use_same_seed_for_second_stage else "diff_seed"
        model_id = model_id + f"_sec_{seed_suffix}"
    if args.metric == 'sec_abs_pred_margin':
        seed_suffix = "same_seed" if args.use_same_seed_for_second_stage else "diff_seed"
        model_id = model_id + f"_sec_abs_{seed_suffix}"

    reward_model_path = (
        os.path.join(args.reward_model_folder, f"{model_id}.ckpt")
        if args.feedback_type != "baseline"
        else None
    )

    if not os.path.exists(reward_model_path):
        print(f"Reward model not found at {reward_model_path}. Stopped training.")
        return
    
    # Check if trained agent already exists for any run with matching model_id
    # The save path pattern is: args.save_folder/RL_{model_id}/{algorithm}/{env_name}_{run_id}/{env_name}.zip
    log_path = os.path.join(args.save_folder, f"RL_{model_id}", args.algorithm)
    print(f"Checking for existing trained agent at: {log_path}")
    if os.path.exists(log_path):
        # Find all matching run folders
        matching_runs = glob.glob(os.path.join(log_path, f"{args.environment}_[0-9]*"))
        if matching_runs:
            # Check if any of these runs finished successfully
            for run_path in matching_runs:
                model_file = os.path.join(run_path, f"{args.environment}.zip")
                completion_marker = os.path.join(run_path, "TRAINING_COMPLETED")
                if os.path.isfile(model_file) or os.path.isfile(completion_marker):
                    print(f"Trained agent already exists at {run_path}. Skipping training.")
                    print(f"Model ID: {model_id}")
                    print(f"Parameters: seed={args.seed}, metric={args.metric}, prune_percent={args.prune_percent}, prune_from_highest={args.prune_from_highest}")
                    return

    TrainingUtils.setup_wandb_logging(
        f"RL_{model_id}", args, wandb_project_name=args.wandb_project_name
    )

    architecture_cls = (
        LightningCnnNetwork
        if "ALE/" in args.environment or "procgen" in args.environment
        else LightningNetwork
    )
    
    if args.l2_weight is not None:
        architecture_cls = LightningNetworkWithL2LastLayer

    # Initialize env only to get the action space (supports custom envs like Metaworld)
    tmp_env = TrainingUtils.setup_environment(args.environment, args.seed, save_reset_wrapper=False)
    action_space = tmp_env.action_space
    try:
        tmp_env.close()
    except Exception:
        pass
    action_is_discrete = isinstance(action_space, gym.spaces.Discrete)
    action_dim = numpy.prod(action_space.shape) if not action_is_discrete else action_space.n

    exp_manager = ExperimentManager(
        args,
        args.algorithm,
        args.environment,
        os.path.join(args.save_folder, f"RL_{model_id}"),
        tensorboard_log=f"runs/RL_{model_id}",
        seed=args.seed,
        log_interval=-1,
        reward_function=(
            CustomReward(
                reward_model_cls=architecture_cls,
                reward_model_path=reward_model_path,
                action_is_discrete=action_is_discrete,
                action_dim=action_dim,
                environment_name=args.environment,
                device=TrainingUtils.get_device(),
            )
            if args.feedback_type != "baseline"
            else None
        ),
        use_wandb_callback=True,
    )

    results = exp_manager.setup_experiment()
    if results is not None:
        model, saved_hyperparams = results
        if model is not None:
            # Add callback to log predicted reward if using custom reward function
            if args.feedback_type != "baseline" and model.env is not None:
                # Find the RewardVecEnvWrapper in the environment chain
                from imitation.rewards.reward_wrapper import RewardVecEnvWrapper
                env = model.env
                reward_wrapper = None
                while env is not None:
                    if isinstance(env, RewardVecEnvWrapper):
                        reward_wrapper = env
                        break
                    if hasattr(env, 'venv'):
                        env = env.venv
                    else:
                        break
                
                if reward_wrapper is not None:
                    # Create and add callback to log predicted rewards
                    predicted_reward_callback = PredictedRewardCallback(
                        reward_wrapper.episode_rewards
                    )
                    predicted_reward_callback.init_callback(model)
                    # Add to the callbacks list (callbacks are created in setup_experiment)
                    if hasattr(exp_manager, 'callbacks') and exp_manager.callbacks:
                        exp_manager.callbacks.append(predicted_reward_callback)

            # For SAC only: add ReturnStdSACCallback if enabled
            if (
                args.algorithm.lower() == "sac"
                and args.return_std_log_interval is not None
                and args.return_std_log_interval > 0
            ):
                return_std_callback = ReturnStdSACCallback(
                    env_name=args.environment,
                    seed=args.seed,
                    k=args.return_std_k,
                    m=args.return_std_m,
                    eval_episodes=args.return_std_episodes,
                    log_interval_steps=args.return_std_log_interval,
                    device=TrainingUtils.get_device(),
                    verbose=1,
                    reward_model_path=reward_model_path if args.feedback_type != "baseline" else None,
                    reward_model_cls=architecture_cls if args.feedback_type != "baseline" else None,
                    feedback_type=args.feedback_type if args.feedback_type != "baseline" else None,
                    metric=args.metric,
                    prune_percent=args.prune_percent,
                    prune_from_highest=args.prune_from_highest,
                    algorithm=args.algorithm,
                    feedback_folder=getattr(args, 'feedback_folder', None),
                    n_gradient_samples=getattr(args, 'n_gradient_samples', 256),
                    n_gradient_clusters=getattr(args, 'n_gradient_clusters', 5),
                )
                return_std_callback.init_callback(model)
                if hasattr(exp_manager, "callbacks") and exp_manager.callbacks is not None:
                    exp_manager.callbacks.append(return_std_callback)
            
            exp_manager.learn(model)
            exp_manager.save_trained_model(model)


if __name__ == "__main__":
    main()
