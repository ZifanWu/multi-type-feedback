"""Extended dataset class with corruption tracking for debugging."""

from typing import List
import numpy as np
import torch
from torch.utils.data import Dataset, Subset

from multi_type_feedback.feedback_dataset import FeedbackDataset


class DebugFeedbackDataset(FeedbackDataset):
    """Extended FeedbackDataset with corruption tracking."""
    
    def __init__(self, *args, **kwargs):
        """Initialize with corruption tracking."""
        super().__init__(*args, **kwargs)
        # Initialize is_corrupted list with False for all samples
        self.is_corrupted: List[bool] = [False] * len(self.targets)
        
        # Also initialize for gap_diffs, s_dists, predicted_margins if they exist
        if not hasattr(self, 'gap_diffs') or len(self.gap_diffs) == 0:
            self.gap_diffs = [None] * len(self.targets)
        if not hasattr(self, 's_dists') or len(self.s_dists) == 0:
            self.s_dists = [None] * len(self.targets)
        if not hasattr(self, 'predicted_margins') or len(self.predicted_margins) == 0:
            self.predicted_margins = [None] * len(self.targets)
    
    def corrupt_samples(self, corrupt_percent: float, seed: int = 0):
        """
        Corrupt (flip) a percentage of samples by swapping traj1 and traj2.
        
        Args:
            corrupt_percent: Percentage of samples to corrupt (0.0 to 1.0)
            seed: Random seed for reproducibility
        """
        if corrupt_percent <= 0 or corrupt_percent >= 1:
            return
        
        dataset_size = len(self.targets)
        n_samples_to_corrupt = int(dataset_size * corrupt_percent)
        
        # Randomly select indices to corrupt
        np.random.seed(seed)
        indices_to_corrupt = np.random.choice(
            dataset_size, 
            size=n_samples_to_corrupt, 
            replace=False
        )
        
        # Corrupt selected samples
        for idx in indices_to_corrupt:
            # Swap traj1 and traj2
            ((obs1, actions1), (obs2, actions2)) = self.targets[idx]
            self.targets[idx] = ((obs2, actions2), (obs1, actions1))
            
            # Flip the preference label
            # pred == 0 means traj1 is better, pred == 1 means traj2 is better
            # After swapping, we need to flip the label
            self.preds[idx] = 1 - self.preds[idx]
            
            # Mark as corrupted
            self.is_corrupted[idx] = True
        
        print(f"Corrupted {n_samples_to_corrupt} samples ({corrupt_percent*100:.1f}%)")
    
    def get_corrupted_indices(self) -> List[int]:
        """Get list of indices that are corrupted."""
        return [i for i, is_corr in enumerate(self.is_corrupted) if is_corr]


def corrupt_dataset(
    dataset: FeedbackDataset, 
    corrupt_percent: float, 
    seed: int = 0
) -> DebugFeedbackDataset:
    """
    Create a corrupted version of the dataset.
    
    Args:
        dataset: Original FeedbackDataset (can be a Subset)
        corrupt_percent: Percentage of samples to corrupt (0.0 to 1.0)
        seed: Random seed for reproducibility
    
    Returns:
        DebugFeedbackDataset with corrupted samples marked
    """
    # Handle Subset case - extract the actual dataset
    if isinstance(dataset, Subset):
        original_dataset = dataset.dataset
        subset_indices = dataset.indices
    else:
        original_dataset = dataset
        subset_indices = None
    
    # Create a debug dataset wrapper
    debug_dataset = DebugFeedbackDataset.__new__(DebugFeedbackDataset)
    
    # Copy all attributes from original dataset
    for attr in ['targets', 'preds', 'gap_diffs', 's_dists', 'predicted_margins']:
        if hasattr(original_dataset, attr):
            original_attr = getattr(original_dataset, attr)
            # If it's a list, make a copy; otherwise just assign
            if isinstance(original_attr, list):
                setattr(debug_dataset, attr, original_attr.copy())
            else:
                setattr(debug_dataset, attr, original_attr)
    
    # Initialize corruption tracking
    debug_dataset.is_corrupted = [False] * len(original_dataset.targets)
    
    # Corrupt the dataset
    if corrupt_percent > 0 and corrupt_percent < 1:
        dataset_size = len(original_dataset.targets)
        n_samples_to_corrupt = int(dataset_size * corrupt_percent)
        
        # Randomly select indices to corrupt
        np.random.seed(seed)
        indices_to_corrupt = np.random.choice(
            dataset_size, 
            size=n_samples_to_corrupt, 
            replace=False
        )
        
        # Corrupt selected samples
        for idx in indices_to_corrupt:
            # Swap traj1 and traj2
            ((obs1, actions1), (obs2, actions2)) = debug_dataset.targets[idx]
            debug_dataset.targets[idx] = ((obs2, actions2), (obs1, actions1))
            
            # Flip the preference label
            debug_dataset.preds[idx] = 1 - debug_dataset.preds[idx]
            
            # Mark as corrupted
            debug_dataset.is_corrupted[idx] = True
        
        print(f"Corrupted {n_samples_to_corrupt} samples ({corrupt_percent*100:.1f}%)")
    
    # If we had a Subset, we need to return a dataset that works with the subset indices
    # But since we corrupted the full dataset, we can just return the debug_dataset
    # and the subset indices will work correctly
    if subset_indices is not None:
        # Create a wrapper that preserves subset behavior but uses corrupted dataset
        class CorruptedSubsetWrapper:
            def __init__(self, dataset, indices):
                self.dataset = dataset
                self.indices = indices
                # Map corruption status for the subset
                self.is_corrupted = [dataset.is_corrupted[idx] for idx in indices]
            
            def __len__(self):
                return len(self.indices)
            
            def __getitem__(self, idx):
                return self.dataset[self.indices[idx]]
        
        return CorruptedSubsetWrapper(debug_dataset, subset_indices)
    
    return debug_dataset

