"""Analysis functions for dataset debugging."""

from typing import List, Tuple
import numpy as np
import torch
import wandb
from pytorch_lightning import LightningModule

from multi_type_feedback.feedback_dataset import FeedbackDataset
from dataset_debug.debug_dataset import DebugFeedbackDataset


def compute_all_predicted_margins(
    model: LightningModule, 
    dataset: FeedbackDataset, 
    device: str = "cuda"
) -> List[float]:
    """
    Compute predicted margins for all samples in the dataset.
    
    Args:
        model: Trained reward model
        dataset: Dataset containing comparison pairs
        device: Device to run inference on
    
    Returns:
        List of predicted margins for each comparison
    """
    margins = []
    model.eval()
    model = model.to(device)
    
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
            rewards1 = model(obs1_batch, actions1_batch).sum(dim=1)
            rewards2 = model(obs2_batch, actions2_batch).sum(dim=1)
            
            # Calculate probabilities
            total1 = rewards1.item()
            total2 = rewards2.item()
            
            # Calculate probabilities using sigmoid
            prob_traj1_better = torch.sigmoid(torch.tensor(total1 - total2)).item()
            prob_traj2_better = torch.sigmoid(torch.tensor(total2 - total1)).item()
            
            # Compute margin: absolute difference in probabilities
            margin = prob_traj2_better - prob_traj1_better
            margins.append(margin)
    
    return margins


def analyze_corrupted_samples(
    dataset,
    predicted_margins: List[float],
    corrupt_percent: float,
) -> Tuple[dict, dict]:
    """
    Analyze corrupted samples based on predicted margins.
    
    Args:
        dataset: Dataset with corruption tracking
        predicted_margins: List of predicted margins for each sample
        corrupt_percent: Percentage of corrupted samples
    
    Returns:
        Tuple of (statistics_data, corruption_ratio_data)
        - statistics_data: All predicted margins (for computing overall statistics)
        - corruption_ratio_data: Data for corruption ratio by percentile
    """
    # Get all predicted margins (no need to separate corrupted/clean for overall stats)
    all_margins = predicted_margins
    
    statistics_data = {
        "all_margins": all_margins,
    }
    
    # Sort samples by predicted margin (lowest first)
    sorted_indices = np.argsort(predicted_margins)
    
    # Calculate corruption ratio for different percentiles
    dataset_size = len(predicted_margins)
    percentile_thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    
    # Only include percentiles up to corrupt_percent
    percentile_thresholds = [p for p in percentile_thresholds if p <= corrupt_percent]
    if corrupt_percent not in percentile_thresholds:
        percentile_thresholds.append(corrupt_percent)
    
    corruption_ratio_data = {}
    for percentile in percentile_thresholds:
        n_samples = int(dataset_size * percentile)
        top_n_indices = sorted_indices[:n_samples]
        
        # Count corrupted samples in top N
        is_corrupted_list = dataset.is_corrupted if hasattr(dataset, 'is_corrupted') else [False] * len(predicted_margins)
        n_corrupted = sum(1 for idx in top_n_indices if is_corrupted_list[idx])
        corruption_ratio = n_corrupted / n_samples if n_samples > 0 else 0.0
        
        corruption_ratio_data[f"top_{int(percentile*100)}%"] = corruption_ratio
    
    return statistics_data, corruption_ratio_data


def log_analysis_to_wandb(
    statistics_data: dict,
    corruption_ratio_data: dict,
    corrupt_percent: float,
):
    """
    Log analysis results to wandb.
    
    Args:
        statistics_data: Data containing all predicted margins (key: "all_margins")
        corruption_ratio_data: Data for corruption ratio by percentile
        corrupt_percent: Percentage of corrupted samples
    """
    # Log statistics for the entire corrupted dataset
    if len(statistics_data["all_margins"]) > 0:
        all_margins = np.array(statistics_data["all_margins"])
        wandb.log({
            "dataset_debug/predicted_margin/mean": np.mean(all_margins),
            "dataset_debug/predicted_margin/median": np.median(all_margins),
            "dataset_debug/predicted_margin/min": np.min(all_margins),
            "dataset_debug/predicted_margin/max": np.max(all_margins),
            "dataset_debug/predicted_margin/q1": np.percentile(all_margins, 25),
            "dataset_debug/predicted_margin/q3": np.percentile(all_margins, 75),
        })
    
    # Log corruption ratio by percentile as individual metrics (for tracking over time if needed)
    # for percentile_key, ratio in corruption_ratio_data.items():
    #     wandb.log({
    #         f"dataset_debug/corruption_ratio/{percentile_key}": ratio,
    #         "dataset_debug/corrupted_percentage": corrupt_percent * 100,
    #     })
        
    for percentile_key, ratio in corruption_ratio_data.items():
        percentile_num = int(percentile_key.replace("top_", "").replace("%", ""))
        wandb.log({"dataset_debug/corruption_ratio": ratio, "percentile": percentile_num})
    
    # Create line plot: X-axis = percentile, Y-axis = corruption_ratio
    # Extract numeric percentile values for sorting
    percentile_data = []
    for percentile_key, ratio in corruption_ratio_data.items():
        # Extract number from "top_10%" -> 10
        percentile_num = int(percentile_key.replace("top_", "").replace("%", ""))
        percentile_data.append([percentile_num, ratio])
    
    # Sort by percentile number
    percentile_data.sort(key=lambda x: x[0])
    
    # Create wandb table for line plot
    # line_table = wandb.Table(
    #     data=[[f"{p}%", r] for p, r in percentile_data],
    #     columns=["percentile", "corruption_ratio"]
    # )
    
    # wandb.log({
    #     "dataset_debug/corruption_ratio_line": wandb.plot.line(
    #         line_table,
    #         "percentile",
    #         "corruption_ratio",
    #         title="Corruption Ratio by Percentile (Lowest Margins First)"
    #     )
    # })
    
    # # Also log as a bar chart for comparison
    # wandb.log({
    #     "dataset_debug/corruption_ratio_bar": wandb.plot.bar(
    #         wandb.Table(
    #             data=[[f"{p}%", r] for p, r in percentile_data],
    #             columns=["percentile", "corruption_ratio"]
    #         ),
    #         "percentile",
    #         "corruption_ratio",
    #         title="Corruption Ratio by Percentile (Lowest Margins First)"
    #     )
    # })

