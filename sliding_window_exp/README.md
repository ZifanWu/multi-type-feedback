# Sliding Window Experiment

This directory contains code for training reward models using sliding window pruning.

## Overview

Instead of pruning from highest or lowest values, sliding window pruning creates multiple overlapping subsets of the dataset. For example, with `prune-percent=0.5` (50% window size), the dataset is sorted by the specified metric (low to high) and then divided into sliding windows:

- Window 1: [0%, 50%]
- Window 2: [10%, 60%]
- Window 3: [20%, 70%]
- Window 4: [30%, 80%]
- Window 5: [40%, 90%]
- Window 6: [50%, 100%]

Each window is used to train a separate reward model.

## Usage

### Basic Usage

```bash
python sliding_window_exp/train_reward_model_sliding_window.py \
    --environment HalfCheetah-v5 \
    --algorithm sac \
    --seed 1111 \
    --feedback-type comparative \
    --n-feedback 1111 \
    --metric gt_return \
    --prune-percent 0.5 \
    --max-epochs 100 \
    --save-folder reward_models \
    --feedback-folder feedback \
    --cuda_num 0
```

### Parameters

- `--prune-percent`: **Required**. Window size as fraction (e.g., 0.5 for 50% window). This determines the size of each sliding window.
- `--metric`: Metric to use for sorting the dataset before creating windows. Options: `gt_return`, `s_dist`, `predicted_margin`, `sec_pred_margin`, `random`
- `--max-epochs`: Maximum number of training epochs for each model
- `--save-folder`: Directory to save trained models
- `--feedback-folder`: Directory containing feedback data
- Other parameters are the same as in `train_reward_model.py`

### Output

Each trained model is saved with a naming convention that includes the window index:
- Format: `{base_model_id}_{metric}_{prune_percent}perc_sliding_sw{window_idx}of{total_windows}.ckpt`
- Example: `sac_HalfCheetah-v5_1111_comparative_1111_gt_return_50perc_sliding_sw1of6.ckpt`

## Differences from Original Training

1. **No `prune-from-highest` parameter**: Sliding window always sorts from low to high and creates overlapping windows
2. **Multiple models**: One model is trained per window
3. **Window naming**: Checkpoint names include window index (e.g., `sw1of6`)

## Example

For a dataset with 1000 samples and `prune-percent=0.5`:
- Window size: 500 samples
- Step size: 100 samples (10% of dataset)
- Windows created:
  - Window 1: samples 0-499
  - Window 2: samples 100-599
  - Window 3: samples 200-699
  - Window 4: samples 300-799
  - Window 5: samples 400-899
  - Window 6: samples 500-999

