# Reward Model Accuracy Testing

This folder contains scripts for testing the accuracy of trained reward models.

## Files

- `test_reward_model_accuracy.py`: Main script for testing reward model accuracy on test datasets

## Usage

### Basic Usage

Test a reward model with in-distribution data:

```bash
python test_reward_model/test_reward_model_accuracy.py \
    --environment HalfCheetah-v5 \
    --algorithm ppo \
    --seed 1111 \
    --in-distribution \
    --cuda_num 0
```

Test a reward model with out-of-distribution data:

```bash
python test_reward_model/test_reward_model_accuracy.py \
    --environment HalfCheetah-v5 \
    --algorithm ppo \
    --seed 1111 \
    --cuda_num 0
```

### With Pruning Parameters

If the reward model was trained with pruning:

```bash
python test_reward_model/test_reward_model_accuracy.py \
    --environment HalfCheetah-v5 \
    --algorithm ppo \
    --seed 1111 \
    --prune-percent 0.1 \
    --prune-from-highest \
    --metric gt_return \
    --in-distribution \
    --cuda_num 0
```

### Arguments

- `--environment`: Environment name (e.g., HalfCheetah-v5)
- `--algorithm`: Algorithm name (e.g., ppo, sac)
- `--seed`: Seed value used for training
- `--in-distribution`: If set, use in-distribution test data (single matching pkl file). If not set, use out-of-distribution data (all pkl files with the environment, excluding the matching one)
- `--prune-percent`: Prune percent used during training (if applicable)
- `--prune-from-highest`: Whether pruning was done from highest metric values
- `--metric`: Metric used for pruning (gt_return, opt_adv, s_dist, etc.)
- `--initial-epochs`: Initial epochs for two-stage training (if applicable)
- `--l2-weight`: L2 regularization weight (if applicable)
- `--use-same-seed-for-second-stage`: Whether same seed was used for second stage (if applicable)
- `--feedback-folder`: Folder containing feedback pkl files (default: /uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/20k_feedback)
- `--reward-model-folder`: Folder containing reward model checkpoints (default: /uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/reward_models)
- `--cuda_num`: CUDA device number (default: 0)
- `--n-feedback`: Number of feedback samples to use (-1 for all, default: -1)
- `--noise-level`: Noise level (default: 0.0)
- `--wandb-project-name`: Wandb project name (default: reward-model-test)

## How It Works

### Model Path Construction

The script constructs the reward model path using the same logic as `train_RL_agent.py`:

1. Base model_id: `{algorithm}_{env_name}_{seed}_comparative_{seed}` (always uses comparative feedback)
2. If pruning: adds `_{metric}_{prune_percent}perc_pruned_from_{highest/lowest}`
3. If two-stage training: adds `_initial{initial_epochs}` or `_sec_{seed_suffix}`
4. If L2 regularization: adds `_l2{l2_weight}`

### Data Loading

#### In-Distribution (`--in-distribution` flag set)

- Loads a single pkl file matching: `{algorithm}_{env_name}_{seed}.pkl`
- Uses all samples from that file (or `--n-feedback` if specified)

#### Out-of-Distribution (`--in-distribution` flag not set)

- Finds all pkl files containing the environment name (excluding the in-distribution file)
- From each file, randomly samples 1/9 of the data
- Combines all samples to form the test set
- This ensures the test set size is approximately the same as the in-distribution case

### Accuracy Metrics

The script tests reward models trained on comparative feedback:

- Computes accuracy by comparing predicted preferences with ground truth
- For each pair of trajectories, predicts which one has higher reward
- Accuracy = (correct predictions) / (total predictions)

## Wandb Logging

The script automatically logs test results to wandb. The following information is logged:

- **Config**: All test parameters (environment, algorithm, seed, model_id, in_distribution, etc.)
- **Metrics**: 
  - `test/accuracy`: Test accuracy
  - `test/correct`: Number of correct predictions
  - `test/total`: Total number of predictions
- **Summary**: Final metrics are also saved as summary metrics

The wandb run name follows the pattern: `test_{model_id}_in_dist_{True/False}`

## Example Output

```
=== Comparative Feedback Accuracy ===
Accuracy: 0.8523 (8523/10000)
```

Results are automatically logged to wandb under the specified project name.

