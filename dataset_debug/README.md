# Dataset Debugging Module

This module provides functionality for debugging reward model training by corrupting a percentage of the dataset, optionally pruning low-confidence samples, and analyzing the results.

## Features

1. **Dataset Corruption**: Randomly flips (swaps traj1 and traj2) a specified percentage of samples in the dataset
2. **Training**: Trains a reward model on the corrupted dataset
3. **Optional Pruned Training**: Removes the lowest predicted margins and trains a second reward model on the pruned dataset
4. **Analysis**: Computes predicted margins for all samples, logs summary statistics, and reports corruption ratios by percentile

## Usage

### Basic Usage

```bash
python -m dataset_debug.train_with_debug \
    --environment HalfCheetah-v5 \
    --algorithm sac \
    --feedback-type comparative \
    --n-feedback 1000 \
    --flip-percent 0.1 \
    --max-epochs 100 \
    --seed 0 \
    --cuda_num 0
```

### Key Arguments

- `--flip-percent`: **Required**. Percentage of data points to corrupt (0.0 to 1.0). For example, `0.1` means 10% of samples will be flipped.
- `--train-on-pruned-dataset`: Enable a second training pass on a pruned dataset (disabled by default).
- `--prune-percent`: Percentage (0.0 to 1.0) of lowest predicted margins to remove when `--train-on-pruned-dataset` is set.
- `--max-epochs`: Maximum number of training epochs (default: 100)
- `--feedback-folder`: Folder containing feedback data (default: "feedback")
- `--save-folder`: Folder to save trained models (default: "reward_models")
- Other arguments are the same as the original `train_reward_model.py`

## How It Works

1. **Corruption**: The dataset is corrupted by:
   - Randomly selecting p% of samples
   - Swapping traj1 and traj2 for each selected sample
   - Flipping the preference label (0 ↔ 1)
   - Marking samples as corrupted

2. **Training**: The reward model is trained on the corrupted dataset using the standard training pipeline.

3. **Analysis**: After training:
   - Predicted margins are computed for all samples
   - Samples are ranked by predicted margin (lowest first)
   - For each percentile (10%, 20%, ..., p%), the ratio of corrupted samples is calculated
   - Summary statistics (mean/median/min/max/Q1/Q3) are logged to wandb

4. **Optional Pruning**:
   - Remove the lowest `--prune-percent` predicted margins (e.g., bottom 10%)
   - Train a new reward model on the pruned dataset
   - Save the checkpoint with the suffix `_pruneXXperc`

## Output

The module logs the following to wandb:

1. **Predicted Margin Statistics**: `dataset_debug/predicted_margin/mean`, `/median`, `/min`, `/max`, `/q1`, `/q3`
2. **Corruption Ratio by Percentile**: `dataset_debug/corruption_ratio/{percentile}` plus summary charts (`dataset_debug/corruption_ratio_line`, `dataset_debug/corruption_ratio_bar`)
3. **Standard Lightning Metrics**: Training/validation loss curves for each reward model (corrupted + optional pruned runs)

## Files

- `debug_dataset.py`: Extended dataset class with corruption tracking
- `analysis.py`: Functions for computing predicted margins and analyzing results
- `train_with_debug.py`: Main training script with debugging functionality

## Example

To debug with 20% corruption:

```bash
python -m dataset_debug.train_with_debug \
    --environment HalfCheetah-v5 \
    --algorithm sac \
    --feedback-type comparative \
    --n-feedback 2000 \
    --flip-percent 0.2 \
    --train-on-pruned-dataset \
    --prune-percent 0.1 \
    --max-epochs 100 \
    --seed 42 \
    --cuda_num 0 \
    --wandb-project-name dataset-debug
```

This will:
- Corrupt 20% of the dataset (400 samples)
- Train the reward model and save it as `..._corrupt20perc.ckpt`
- Compute predicted margins for all 2000 samples and log summary statistics
- Prune the lowest 10% predicted margins, retrain, and save `..._corrupt20perc_prune10perc.ckpt`
- Log metrics for both runs to wandb

