"""Custom callbacks for RL training."""

import os
import typing
import tempfile
import random
from typing import Deque
from torch.utils.data import Subset

import numpy
import torch
import torch.nn.functional
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common import logger as sb_logger

from multi_type_feedback.networks import (
    LightningCnnNetwork,
    LightningNetwork,
    LightningNetworkWithL2LastLayer,
    calculate_single_reward_loss,
)
from multi_type_feedback.utils import TrainingUtils


class ReturnStdSACCallback(BaseCallback):
    """
    For SAC only: every `log_interval_steps` env steps, approximate
    the std of returns over k * m "future policies".

    Implementation (approximation of the user's definition):
    - For each of k samples:
        * Clone the current SAC model (sharing the replay buffer)
        * Perform m gradient steps using SAC's internal `_train`
        * After each gradient step, evaluate the cloned model on
          `eval_episodes` episodes in the environment and record the
          mean undiscounted return.
    - In total we obtain k * m mean returns and log their std.
    """

    def __init__(
        self,
        env_name: str,
        seed: int,
        k: int = 5,
        m: int = 2,
        eval_episodes: int = 100,
        log_interval_steps: int = 50_000,
        device: str = "auto",
        verbose: int = 0,
        reward_model_path: str = None,
        reward_model_cls: typing.Union[LightningNetwork, LightningCnnNetwork] = None,
        feedback_type: str = None,
        metric: str = None,
        prune_percent: float = None,
        prune_from_highest: bool = False,
        algorithm: str = None,
        feedback_folder: str = None,
        segment_len: int = 50,
        n_similarity_segments: int = 100,
        n_similarity_episodes: int = 10,
        n_gradient_samples: int = 20,
        n_gradient_clusters: int = 5,
    ):
        super().__init__(verbose)
        self.env_name = env_name
        self.seed = seed
        self.k = k
        self.m = m
        self.eval_episodes = eval_episodes
        self.log_interval_steps = log_interval_steps
        self.device = device
        self.eval_env = None
        self.reward_model_path = reward_model_path
        self.reward_model_cls = reward_model_cls
        self.reward_model = None
        self.feedback_type = feedback_type
        self.metric = metric
        self.prune_percent = prune_percent
        self.prune_from_highest = prune_from_highest
        self.algorithm = algorithm
        self.feedback_folder = feedback_folder
        self.n_gradient_samples = n_gradient_samples
        self.n_gradient_clusters = n_gradient_clusters
        self.segment_len = segment_len
        self.n_similarity_segments = n_similarity_segments
        self.n_similarity_episodes = n_similarity_episodes

    def _init_callback(self) -> None:
        """
        Called by SB3 after the callback is bound to a model.
        Here we create a single evaluation environment and load reward model.
        """
        # Only support SAC
        if not isinstance(self.model, SAC):
            self.eval_env = None
            return

        # Build a single env for evaluation (no SaveReset wrapper needed)
        self.eval_env = TrainingUtils.setup_environment(
            self.env_name, seed=self.seed, save_reset_wrapper=False
        )
        
        # Load reward model if available
        if self.reward_model_path and self.reward_model_cls and os.path.exists(self.reward_model_path):
            try:
                tmp_env = TrainingUtils.setup_environment(self.env_name, save_reset_wrapper=False)
                obs_space = tmp_env.observation_space
                act_space = tmp_env.action_space
                try:
                    tmp_env.close()
                except Exception:
                    pass
                
                self.reward_model = self.reward_model_cls.load_from_checkpoint(
                    self.reward_model_path,
                    map_location=self.device if self.device != "auto" else TrainingUtils.get_device(),
                    input_spaces=(obs_space, act_space),
                    action_hidden_dim=32,
                    loss_function=calculate_single_reward_loss,
                    learning_rate=1e-5,
                )
                self.reward_model.eval()
                self.reward_model = self.reward_model.to(self.device if self.device != "auto" else TrainingUtils.get_device())
            except Exception:
                self.reward_model = None

    def _clone_sac_model(self) -> typing.Optional[SAC]:
        """
        Clone current SAC model via save+load and share the replay buffer.
        This keeps the implementation independent of SAC internals.
        """
        if not isinstance(self.model, SAC):
            return None

        # If replay buffer is not ready yet, skip
        if not hasattr(self.model, "replay_buffer") or self.model.replay_buffer is None:
            return None

        # Use a temporary directory to serialize and reload the model
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = os.path.join(tmpdir, "tmp_sac_model")
            self.model.save(tmp_path)
            # Reuse the same vectorized env as the original model
            tmp_model = SAC.load(
                tmp_path,
                env=self.model.get_env(),
                device=self.device if self.device != "auto" else self.model.device,
            )
        # Share replay buffer so cloned models see the same data
        tmp_model.replay_buffer = self.model.replay_buffer
        # Set logger to avoid AttributeError during train()
        # Use the original model's logger or create a dummy one
        if hasattr(self.model, "_logger") and self.model._logger is not None:
            tmp_model._logger = self.model._logger
        else:
            # Create a minimal logger to avoid errors
            tmp_model._logger = sb_logger.configure(None, ["stdout"])
        return tmp_model

    def _evaluate_model(self, model: SAC) -> float:
        """
        Evaluate a SAC model on `eval_episodes` episodes and
        return the mean undiscounted return.
        """
        if self.eval_env is None:
            return 0.0

        returns = []
        for _ in range(self.eval_episodes):
            obs, _ = self.eval_env.reset()
            done = False
            ep_ret = 0.0
            while not done:
                action, _ = model.predict(obs, deterministic=False)
                next_obs, reward, terminated, truncated, _ = self.eval_env.step(action)
                done = bool(terminated) or bool(truncated)
                ep_ret += float(reward)
                obs = next_obs
            returns.append(ep_ret)

        if len(returns) == 0:
            return 0.0
        return float(numpy.mean(returns))
    
    def _get_reward_model_feature(self, observations: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """
        Get feature from reward model (second to last layer output).
        
        Args:
            observations: (batch_size, segment_length, obs_dim)
            actions: (batch_size, segment_length, action_dim)
        
        Returns:
            features: (batch_size, segment_length, feature_dim) - features from second to last layer
        """
        if self.reward_model is None:
            return None
        
        # Handle discrete actions
        if isinstance(self.reward_model, LightningNetwork) or isinstance(self.reward_model, LightningNetworkWithL2LastLayer):
            # For LightningNetwork, get feature from second to last layer
            # The network structure is: input -> hidden layers -> last linear -> output
            # We need to get output before the last linear layer
            
            # Flatten observations and actions
            if len(observations.shape) > 3:
                observations = observations.flatten(start_dim=2)
            
            batch_size, segment_length, obs_dim = observations.shape
            _, _, action_dim = actions.shape
            
            obs_flat = observations.reshape(-1, obs_dim)
            actions_flat = actions.reshape(-1, action_dim)
            batch = torch.cat((obs_flat, actions_flat), dim=1)
            
            # Pass through network except last layer
            # Find the last linear layer index
            network_modules = list(self.reward_model.network.children())
            last_linear_idx = None
            for i in range(len(network_modules) - 1, -1, -1):
                if isinstance(network_modules[i], torch.nn.Linear):
                    last_linear_idx = i
                    break
            
            if last_linear_idx is None:
                # Fallback: use all layers except the last one
                feature_layers = network_modules[:-1]
            else:
                # Use all layers before the last linear layer
                feature_layers = network_modules[:last_linear_idx]
            
            # Forward through feature layers
            feature = batch
            for layer in feature_layers:
                feature = layer(feature)
            
            # Reshape back to (batch_size, segment_length, feature_dim)
            feature = feature.reshape(batch_size, segment_length, -1)
            
            return feature
        elif isinstance(self.reward_model, LightningCnnNetwork):
            # For LightningCnnNetwork, get feature before the final fc layer
            # The structure is: conv_layers -> flatten -> action_in -> concat -> fc
            # We need output before fc layer
            
            batch_size, segment_length = observations.shape[:2]
            channels, height, width = observations.shape[2:]
            _, _, action_dim = actions.shape
            
            # Process observations through convolutional layers
            obs_flat = observations.reshape(
                batch_size * segment_length, channels, height, width
            )
            x = self.reward_model.conv_layers(obs_flat)
            x = self.reward_model.flatten(x)
            x = torch.nn.functional.relu(x)
            
            # Process actions
            actions_flat = actions.reshape(-1, action_dim)
            act = self.reward_model.action_in(actions_flat)
            if hasattr(self.reward_model, 'masksemble_out') and self.reward_model.masksemble_out is not None:
                act = self.reward_model.masksemble_out(act)
            act = torch.nn.functional.relu(act)
            
            # Concatenate (this is the feature before the final fc layer)
            feature = torch.cat((x, act), dim=1)  # (batch_size * segment_length, feature_dim)
            
            # Reshape back to (batch_size, segment_length, feature_dim)
            feature = feature.reshape(batch_size, segment_length, -1)
            
            return feature
        else:
            return None
    
    def _collect_segments_from_episodes(self, n_episodes: int = None, n_segments: int = None, segment_len: int = None) -> list:
        """
        Collect segments from episodes using current policy.
        
        Returns:
            List of segments, each segment is a list of (obs, action, reward, done) tuples
        """
        if self.eval_env is None:
            return []
        
        n_episodes = n_episodes or self.n_similarity_episodes
        n_segments = n_segments or self.n_similarity_segments
        segment_len = segment_len or self.segment_len
        
        all_transitions = []
        
        # Collect transitions from n_episodes
        for _ in range(n_episodes):
            obs, _ = self.eval_env.reset()
            done = False
            episode_transitions = []
            
            while not done:
                action, _ = self.model.predict(obs, deterministic=False)
                next_obs, reward, terminated, truncated, _ = self.eval_env.step(action)
                done = bool(terminated) or bool(truncated)
                
                episode_transitions.append((obs, action, reward, done))
                obs = next_obs
            
            all_transitions.extend(episode_transitions)
        
        # Sample n_segments of length segment_len
        segments = []
        if len(all_transitions) < segment_len:
            return segments
        
        random.seed(self.seed)
        max_start_idx = len(all_transitions) - segment_len
        
        for _ in range(n_segments):
            if max_start_idx < 0:
                break
            start_idx = random.randint(0, max_start_idx)
            segment = all_transitions[start_idx:start_idx + segment_len]
            segments.append(segment)
        
        return segments
    
    def _load_and_prune_dataset(self):
        """
        Load dataset and prune based on metric, prune_percent, etc.
        Returns the pruned dataset.
        """
        if not self.feedback_folder or not self.metric:
            return None
        
        from multi_type_feedback.feedback_dataset import LoadFeedbackDataset
        from multi_type_feedback.utils import prune_dataset
        
        # Get feedback_id
        env_name = (
            self.env_name
            if "ALE" not in self.env_name
            else self.env_name.replace("/", "-")
        )
        feedback_id = f"{self.algorithm}_{env_name}_{self.seed}"
        
        # Load environment for dataset
        tmp_env = TrainingUtils.setup_environment(self.env_name, save_reset_wrapper=False)
        
        # Load dataset
        dataset_path = os.path.join(self.feedback_folder, f"{feedback_id}.pkl")
        if not os.path.exists(dataset_path):
            try:
                tmp_env.close()
            except Exception:
                pass
            return None
        
        # Get discount factor (simplified - using default)
        discount_factor = 0.99
        
        try:
            dataset = LoadFeedbackDataset(
                dataset_path,
                self.feedback_type,
                n_feedback=-1,
                noise_level=0.0,
                env=None,
                env_name=self.env_name,
                seed=self.seed,
                discount_factor=discount_factor,
            )
        except Exception:
            try:
                tmp_env.close()
            except Exception:
                pass
            return None
        
        try:
            tmp_env.close()
        except Exception:
            pass
        
        # Prune if needed
        if self.prune_percent is not None and self.prune_percent > 0:
            try:
                dataset = prune_dataset(
                    dataset,
                    self.metric,
                    self.prune_percent,
                    self.prune_from_highest,
                )
            except Exception:
                return None
        
        return dataset
    
    def _compute_similarity_metrics(self):
        """
        Compute winner_similarity and loser_similarity metrics.
        Returns (winner_similarity, loser_similarity) or None if computation fails.
        """
        if self.reward_model is None:
            return None
        
        # Step 1: Collect segments and compute average feature f
        segments = self._collect_segments_from_episodes()
        if len(segments) == 0:
            return None
        
        # Convert segments to tensors and get features
        all_features = []
        device = self.device if self.device != "auto" else TrainingUtils.get_device()
        
        for segment in segments:
            obs_list = [s[0] for s in segment]
            action_list = [s[1] for s in segment]
            
            obs_tensor = torch.as_tensor(
                numpy.array(obs_list), device=device, dtype=torch.float32
            ).unsqueeze(0)  # (1, segment_len, obs_dim)
            action_tensor = torch.as_tensor(
                numpy.array(action_list), device=device, dtype=torch.float32
            ).unsqueeze(0)  # (1, segment_len, action_dim)
            
            with torch.no_grad():
                feature = self._get_reward_model_feature(obs_tensor, action_tensor)
                if feature is not None:
                    # Average over segment_length dimension to get one feature per segment
                    feature_avg = feature.mean(dim=1)  # (1, feature_dim)
                    all_features.append(feature_avg.squeeze(0))
        
        if len(all_features) == 0:
            return None
        
        # Compute average feature f
        f = torch.stack(all_features).mean(dim=0)  # (feature_dim,)
        
        # Step 2: Load and prune dataset
        dataset = self._load_and_prune_dataset()
        if dataset is None:
            return None
        
        # Step 3: Find top 100 samples with largest gap_diffs
        # Handle Subset case: get gap_diffs from original dataset
        subset_indices = None
        if isinstance(dataset, Subset):
            original_dataset = dataset.dataset
            subset_indices = dataset.indices
            # Get gap_diffs from original dataset
            if not hasattr(original_dataset, 'gap_diffs') or original_dataset.gap_diffs is None:
                return None
            # Map gap_diffs to subset indices
            gap_diffs = [original_dataset.gap_diffs[i] if i < len(original_dataset.gap_diffs) else None for i in subset_indices]
            original_preferences = getattr(original_dataset, 'original_preferences', None)
            original_opt_gaps = getattr(original_dataset, 'original_opt_gaps', None)
        else:
            gap_diffs = getattr(dataset, 'gap_diffs', None)
            original_preferences = getattr(dataset, 'original_preferences', None)
            original_opt_gaps = getattr(dataset, 'original_opt_gaps', None)
        
        if gap_diffs is None:
            return None
        
        # Get signed gap_diffs for determining winner/loser
        signed_gap_diffs = []
        
        if original_preferences is not None and original_opt_gaps is not None:
            # Handle Subset case: map original_preferences to subset indices
            if isinstance(dataset, Subset):
                # Map original_preferences to subset indices
                mapped_preferences = [original_preferences[i] if i < len(original_preferences) else None for i in subset_indices]
                for comp in mapped_preferences:
                    if comp is None or len(comp) < 2:
                        signed_gap_diffs.append(None)
                    else:
                        seg_a_idx, seg_b_idx = comp[0], comp[1]
                        if seg_a_idx < len(original_opt_gaps) and seg_b_idx < len(original_opt_gaps):
                            # Compute signed gap_diff: opt_gaps[a] - opt_gaps[b]
                            # gap_diff > 0 means seg_a has larger gap (worse), so seg_b is winner
                            # gap_diff < 0 means seg_a has smaller gap (better), so seg_a is winner
                            signed_gap_diff = original_opt_gaps[seg_a_idx] - original_opt_gaps[seg_b_idx]
                            signed_gap_diffs.append(signed_gap_diff)
                        else:
                            signed_gap_diffs.append(None)
            else:
                for i, comp in enumerate(original_preferences):
                    if comp is None or len(comp) < 2:
                        signed_gap_diffs.append(None)
                    else:
                        seg_a_idx, seg_b_idx = comp[0], comp[1]
                        if seg_a_idx < len(original_opt_gaps) and seg_b_idx < len(original_opt_gaps):
                            # Compute signed gap_diff: opt_gaps[a] - opt_gaps[b]
                            # gap_diff > 0 means seg_a has larger gap (worse), so seg_b is winner
                            # gap_diff < 0 means seg_a has smaller gap (better), so seg_a is winner
                            signed_gap_diff = original_opt_gaps[seg_a_idx] - original_opt_gaps[seg_b_idx]
                            signed_gap_diffs.append(signed_gap_diff)
                        else:
                            signed_gap_diffs.append(None)
        else:
            # Fallback: use absolute gap_diffs (but we can't determine winner/loser accurately)
            signed_gap_diffs = [None] * len(gap_diffs)
        
        # Use absolute gap_diffs for sorting (to find largest differences)
        gap_diffs_list = [(i, abs(g) if g is not None else 0.0) for i, g in enumerate(gap_diffs) if g is not None]
        if len(gap_diffs_list) < 100:
            return None
        
        # Sort by absolute gap_diff (descending) and take top 100
        gap_diffs_list.sort(key=lambda x: x[1], reverse=True)
        top_100_indices = [idx for idx, _ in gap_diffs_list[:100]]
        
        # Step 4: Get features for winner and loser segments
        # Note: preference pair is always (loser, winner) order
        # So targets = ((obs_loser, actions_loser), (obs_winner, actions_winner))
        winner_features = []
        loser_features = []
        
        for idx in top_100_indices:
            targets, _ = dataset[idx]
            ((obs_loser, actions_loser), (obs_winner, actions_winner)) = targets
            
            # Convert to tensors
            obs_loser_tensor = obs_loser.unsqueeze(0).to(device)  # (1, segment_len, obs_dim)
            actions_loser_tensor = actions_loser.unsqueeze(0).to(device)  # (1, segment_len, action_dim)
            obs_winner_tensor = obs_winner.unsqueeze(0).to(device)
            actions_winner_tensor = actions_winner.unsqueeze(0).to(device)
            
            with torch.no_grad():
                feature_loser = self._get_reward_model_feature(obs_loser_tensor, actions_loser_tensor)
                feature_winner = self._get_reward_model_feature(obs_winner_tensor, actions_winner_tensor)
                
                if feature_loser is not None and feature_winner is not None:
                    # Average over segment_length
                    feature_loser_avg = feature_loser.mean(dim=1).squeeze(0)  # (feature_dim,)
                    feature_winner_avg = feature_winner.mean(dim=1).squeeze(0)  # (feature_dim,)
                    
                    # Preference pair is (loser, winner), so:
                    # feature_loser corresponds to the first segment (loser)
                    # feature_winner corresponds to the second segment (winner)
                    loser_features.append(feature_loser_avg)
                    winner_features.append(feature_winner_avg)
        
        if len(winner_features) == 0 or len(loser_features) == 0:
            return None
        
        # Step 5: Compute similarities
        winner_features_tensor = torch.stack(winner_features)  # (n, feature_dim)
        loser_features_tensor = torch.stack(loser_features)  # (n, feature_dim)
        
        # Compute dot products
        winner_similarities = torch.matmul(winner_features_tensor, f)  # (n,)
        loser_similarities = torch.matmul(loser_features_tensor, f)  # (n,)
        
        # Average
        winner_similarity = float(winner_similarities.mean().cpu().item())
        loser_similarity = float(loser_similarities.mean().cpu().item())
        
        return (winner_similarity, loser_similarity)
    
    def _compute_gradient_covariance_matrix(self):
        """
        Compute gradient covariance matrix by:
        1. Sample n_gradient_samples batches from replay buffer
        2. For each batch, compute policy network gradients G_i
        3. Flatten gradients to 1D vectors
        4. Compute angle between each pair (G_i, G_j) as normalized inner product
        5. Apply k-means clustering and reorder matrix
        6. Return the reordered covariance matrix and permutation
        """
        if not isinstance(self.model, SAC):
            return None
        
        if (
            not hasattr(self.model, "replay_buffer")
            or self.model.replay_buffer is None
            or self.model.replay_buffer.size() < self.n_gradient_samples
        ):
            return None
        
        device = self.device if self.device != "auto" else TrainingUtils.get_device()
        if device == "auto":
            device = self.model.device
        
        # Sample n_gradient_samples batches
        gradients = []
        batch_size = self.model.batch_size
        
        for _ in range(self.n_gradient_samples):
            # Sample a batch from replay buffer
            # Don't pass env parameter to avoid normalize_obs issues
            replay_data = self.model.replay_buffer.sample(batch_size, env=None)
            
            # Convert to tensors
            observations = torch.as_tensor(replay_data.observations, device=device)
            actions = torch.as_tensor(replay_data.actions, device=device)
            
            # Get actor network
            actor = self.model.actor
            actor.zero_grad()
            
            # Compute policy loss (similar to SAC's policy loss computation)
            # Get action distribution parameters
            mean_actions, log_std, _ = actor.get_action_dist_params(observations)
            
            # Sample actions and compute log probability
            action_dist = actor.action_dist.proba_distribution(mean_actions, log_std)
            log_prob = action_dist.log_prob(actions)
            
            # Get Q values from critic (SAC uses critic for policy loss)
            # SAC has two critics, take the minimum
            q_values_1, q_values_2 = self.model.critic(observations, actions)
            q_values = torch.min(q_values_1, q_values_2)
            
            # Compute entropy coefficient
            if self.model.ent_coef == "auto":
                ent_coef = torch.exp(self.model.log_ent_coef.detach())
            else:
                ent_coef = torch.tensor(self.model.ent_coef, device=device)
            
            # Policy loss: -Q(s, a) + alpha * log_prob
            # Note: In SAC, policy loss is typically: (ent_coef * log_prob - q_values).mean()
            policy_loss = (ent_coef * log_prob - q_values).mean()
            
            # Compute gradients
            policy_loss.backward()
            
            # Extract gradients and flatten to 1D vector
            grad_vec = []
            for param in actor.parameters():
                if param.grad is not None:
                    grad_vec.append(param.grad.flatten())
            
            if len(grad_vec) > 0:
                grad_flat = torch.cat(grad_vec)
                gradients.append(grad_flat.detach().cpu())
            
            actor.zero_grad()
        
        if len(gradients) < max(2, self.n_gradient_clusters):
            return None
        
        # Stack gradients: (n_samples, grad_dim)
        gradients_tensor = torch.stack(gradients)  # (n_samples, grad_dim)
        n_samples = gradients_tensor.shape[0]
        
        # Compute normalized gradients (unit vectors)
        grad_norms = torch.norm(gradients_tensor, dim=1, keepdim=True)  # (n_samples, 1)
        # Avoid division by zero
        grad_norms = torch.clamp(grad_norms, min=1e-8)
        normalized_grads = gradients_tensor / grad_norms  # (n_samples, grad_dim)
        
        # Compute cosine similarity matrix (angle between gradients)
        cosine_sim = torch.matmul(normalized_grads, normalized_grads.T)  # (n_samples, n_samples)
        
        # Convert to numpy for logging (always move to CPU first)
        covariance_matrix = cosine_sim.detach().cpu().numpy()
        
        # We no longer do manual k-means reordering here; clustermap will handle clustering + ordering
        permutation = numpy.arange(n_samples)
        
        return covariance_matrix, permutation
    
    def _cluster_and_reorder_matrix(self, matrix: numpy.ndarray, n_clusters: int):
        """
        Apply k-means clustering to matrix entries (elements) and reorder matrix based on cluster assignments.
        Only clusters the upper triangular part (i < j), then uses symmetry for the lower part.
        
        Args:
            matrix: Symmetric covariance matrix (n_samples, n_samples)
            n_clusters: Number of clusters for k-means
        
        Returns:
            reordered_matrix: Matrix with rows and columns reordered by cluster
            permutation: The permutation indices used for reordering
        """
        from sklearn.cluster import KMeans
        
        n_samples = matrix.shape[0]
        
        # Extract upper triangular part (i < j) with their positions
        upper_tri_indices = []
        upper_tri_values = []
        for i in range(n_samples):
            for j in range(i + 1, n_samples):
                upper_tri_indices.append((i, j))
                upper_tri_values.append(matrix[i, j])
        
        upper_tri_values = numpy.array(upper_tri_values).reshape(-1, 1)
        
        # Cluster the values
        kmeans = KMeans(n_clusters=n_clusters, random_state=self.seed, n_init=10)
        cluster_labels = kmeans.fit_predict(upper_tri_values)
        
        # Group indices by cluster
        cluster_groups = {}
        for (i, j), label in zip(upper_tri_indices, cluster_labels):
            if label not in cluster_groups:
                cluster_groups[label] = []
            cluster_groups[label].append((i, j))
        
        # Build a graph: nodes that appear together in the same cluster should be close
        from collections import defaultdict
        # Track which clusters each node belongs to (through its connections)
        node_cluster_connections = defaultdict(lambda: defaultdict(int))
        for cluster_id, pairs in cluster_groups.items():
            for i, j in pairs:
                node_cluster_connections[i][cluster_id] += 1
                node_cluster_connections[j][cluster_id] += 1
        
        # Build permutation: group nodes by their cluster membership patterns
        # Nodes that share more clusters should be placed together
        node_cluster_signatures = {}
        for node in range(n_samples):
            # Create a signature: which clusters this node appears in
            clusters = tuple(sorted(node_cluster_connections[node].keys()))
            node_cluster_signatures[node] = clusters
        
        # Group nodes by their cluster signature
        signature_groups = defaultdict(list)
        for node, signature in node_cluster_signatures.items():
            signature_groups[signature].append(node)
        
        # Build permutation: iterate through signature groups
        permutation = []
        for signature in sorted(signature_groups.keys()):
            nodes_in_group = signature_groups[signature]
            # Within each group, sort by average similarity to other nodes in the same group
            if len(nodes_in_group) > 1:
                node_similarities = []
                for node in nodes_in_group:
                    # Average similarity to other nodes in the same group
                    other_nodes = [n for n in nodes_in_group if n != node]
                    if len(other_nodes) > 0:
                        avg_sim = numpy.mean([matrix[min(node, n), max(node, n)] for n in other_nodes])
                    else:
                        avg_sim = 0.0
                    node_similarities.append((avg_sim, node))
                # Sort by similarity (descending)
                node_similarities.sort(reverse=True)
                nodes_in_group = [node for _, node in node_similarities]
            permutation.extend(nodes_in_group)
        
        permutation = numpy.array(permutation)
        
        # Reorder matrix: apply same permutation to rows and columns (symmetric matrix)
        reordered_matrix = matrix[numpy.ix_(permutation, permutation)]
        
        return reordered_matrix, permutation
    
    def _on_step(self) -> bool:
        # If disabled or not properly initialized, do nothing
        if self.log_interval_steps is None or self.log_interval_steps <= 0:
            return True
        if not isinstance(self.model, SAC):
            return True
        if self.eval_env is None:
            return True

        # Trigger only every `log_interval_steps` env steps
        if self.num_timesteps % self.log_interval_steps != 0:
            return True

        # Replay buffer must contain at least one transition
        if (
            not hasattr(self.model, "replay_buffer")
            or self.model.replay_buffer is None
            or self.model.replay_buffer.size() == 0
        ):
            return True

        import numpy as np
        import wandb

        future_mean_returns = []
        # Store k_idx, m_idx, and return for table/scatter plot
        future_policy_data = []

        for k_idx in range(self.k):
            tmp_model = self._clone_sac_model()
            if tmp_model is None:
                continue

            # Starting from current policy, apply m gradient steps.
            # After each step, treat the updated policy as one "future policy".
            for m_idx in range(self.m):
                try:
                    # Check if replay buffer has enough samples
                    if tmp_model.replay_buffer.size() < tmp_model.batch_size:
                        break
                    
                    # Perform one gradient step by calling SAC's train method
                    # Based on SB3's OffPolicyAlgorithm.train() signature:
                    # train(gradient_steps: int, batch_size: int)
                    tmp_model.train(
                        gradient_steps=1,
                        batch_size=tmp_model.batch_size,
                    )
                    
                except Exception:  # pragma: no cover - safety net
                    break

                mean_ret = self._evaluate_model(tmp_model)
                future_mean_returns.append(mean_ret)
                # Store data for table/scatter plot
                future_policy_data.append({
                    "k_idx": k_idx,
                    "m_idx": m_idx,
                    "return": mean_ret,
                    "global_step": self.num_timesteps,
                })

        if len(future_mean_returns) == 0:
            return True

        ret_std = float(np.std(future_mean_returns))
        ret_mean = float(np.mean(future_mean_returns))
        ret_min = float(np.min(future_mean_returns))
        ret_max = float(np.max(future_mean_returns))
        
        assert isinstance(self.logger, sb_logger.Logger)
        self.logger.record("rollout/return_std", ret_std)
        # Explicitly dump to ensure immediate sync to wandb
        self.logger.dump(step=self.num_timesteps)
        
        # Create wandb Table for future policy returns
        # This will show as a table in wandb with columns: k_idx, m_idx, return, global_step
        table_data = [
            [data["k_idx"], data["m_idx"], data["return"], data["global_step"]]
            for data in future_policy_data
        ]
        
        future_policy_table = wandb.Table(
            columns=["k_idx", "m_idx", "return", "global_step"],
            data=table_data,
        )
        
        # Create scatter plot table (k_idx vs return)
        scatter_table_data = [
            [data["k_idx"], data["m_idx"], data["return"]]
            for data in future_policy_data
        ]
        scatter_table = wandb.Table(
            columns=["k_idx", "m_idx", "return"],
            data=scatter_table_data,
        )
        
        # Log table, scatter plot, and summary statistics to wandb
        # Note: step parameter is removed because wandb syncs with tensorboard
        # Instead, we log global_step as a metric
        # Use unique keys for table and scatter plot to avoid overwriting previous logs
        # Format: "rollout/future_policy_returns_table/step_{global_step}"
        step_key = f"step_{self.num_timesteps}"
        log_dict = {
            "rollout/return_std": ret_std,
            "rollout/future_policy_return_mean": ret_mean,
            "rollout/future_policy_return_min": ret_min,
            "rollout/future_policy_return_max": ret_max,
            "rollout/global_step": self.num_timesteps,  # Log global_step as metric
            f"rollout/future_policy_return_scatter/{step_key}": wandb.plot.scatter(
                scatter_table,
                "k_idx",
                "return",
                title=f"Future Policy Returns (step={self.num_timesteps})",
            ),
        }
        
        # Also log each future policy return as individual metrics for time series tracking
        for data in future_policy_data:
            log_dict[f"rollout/future_policy_return/k{data['k_idx']}_m{data['m_idx']}"] = data["return"]
        
        # Compute and log similarity metrics
        similarity_result = self._compute_similarity_metrics()
        if similarity_result is not None:
            winner_similarity, loser_similarity = similarity_result
            log_dict["rollout/winner_similarity"] = winner_similarity
            log_dict["rollout/loser_similarity"] = loser_similarity
        
        # Compute and log gradient covariance matrix
        gradient_result = self._compute_gradient_covariance_matrix()
        if gradient_result is not None:
            gradient_cov_matrix, permutation = gradient_result
            # Use seaborn clustermap to perform hierarchical clustering + reordering for visualization
            import matplotlib.pyplot as plt
            import seaborn as sns
            
            g = sns.clustermap(
                gradient_cov_matrix,
                cmap="coolwarm",
                center=0,
                vmin=-1,
                vmax=1,
                figsize=(10, 8),
                row_cluster=True,
                col_cluster=True,
                # standard_scale=1,  # optional: normalize by column
            )
            g.ax_heatmap.set_title(f"Gradient Covariance Matrix (clustermap, step={self.num_timesteps})")
            g.ax_heatmap.set_xlabel("Sample Index")
            g.ax_heatmap.set_ylabel("Sample Index")
            
            # Convert to wandb Image
            step_key = f"step_{self.num_timesteps}"
            log_dict[f"rollout/gradient_covariance_heatmap/{step_key}"] = wandb.Image(g.fig)
            plt.close(g.fig)
        
        wandb.log(log_dict)
        
        # Print logged metrics
        print(
            f"[ReturnStdSACCallback] step={self.num_timesteps}, "
            f"return_std={ret_std:.3f} over {len(future_mean_returns)} futures "
            f"(mean={ret_mean:.3f}, min={ret_min:.3f}, max={ret_max:.3f})"
        )
        if similarity_result is not None:
            print(
                f"[ReturnStdSACCallback] winner_similarity={winner_similarity:.4f}, "
                f"loser_similarity={loser_similarity:.4f}"
            )

        return True


class PredictedRewardCallback(BaseCallback):
    """Callback to log predicted reward from reward model in the same format as ground truth reward."""
    
    def __init__(self, episode_rewards: Deque[float], *args, **kwargs):
        """
        Args:
            episode_rewards: A queue that episode rewards will be placed into.
            *args: Passed through to `BaseCallback`.
            **kwargs: Passed through to `BaseCallback`.
        """
        self.episode_rewards = episode_rewards
        super().__init__(*args, **kwargs)
    
    def _on_step(self) -> bool:
        return True
    
    def _on_rollout_start(self) -> None:
        """Log mean predicted reward at the start of each rollout."""
        if len(self.episode_rewards) == 0:
            return
        mean = sum(self.episode_rewards) / len(self.episode_rewards)
        assert isinstance(self.logger, sb_logger.Logger)
        # Log in the same format as ground truth reward (rollout/ep_rew_mean)
        # but with a suffix to distinguish it as predicted reward
        self.logger.record("rollout/ep_rew_predicted_mean", mean)

