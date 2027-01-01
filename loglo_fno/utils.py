"""Helpers for training: seeding, parameter counting, high-frequency input noise and GPU memory tracking."""
import random
from types import TracebackType

import numpy as np
import torch
from torch import nn


def set_random_seeds(seed: int) -> None:
    """Make the initial weights, the input noise and the order of the samples reproducible."""
    torch.manual_seed(seed)   # the CPU and all GPUs; also determines the seeds of the DataLoader workers
    # not used by this package, but by other libraries
    np.random.seed(seed)
    random.seed(seed)


def num_trainable_params(model: nn.Module) -> int:
    """Number of trainable parameters as real numbers, i.e. a complex parameter counts as two."""
    return sum(param.numel() * (2 if param.is_complex() else 1) for param in model.parameters() if param.requires_grad)


def highfreq_dynamic_gaussian_noise(hf_features: torch.Tensor, scale_factor: float = 0.025, epsilon: float = 1e-6,
                                    detach: bool = True) -> torch.Tensor:
    """
    Gaussian noise whose statistics follow the high-frequency features of each sample:
    mean + scale_factor * std * N(0, 1), with the mean and std of hf_features over all dims but the batch.

    Args:
        hf_features: high-frequency features, [batch, *spatial, time * channels]
        scale_factor: scale of the noise relative to the standard deviation of the features
        epsilon: added to the standard deviation, for features that are constant
        detach: compute the statistics without tracking gradients through hf_features

    Returns:
        noise of the same shape as hf_features
    """
    if detach:
        hf_features = hf_features.detach()

    non_batch_dims = tuple(range(1, hf_features.ndim))
    mean = hf_features.mean(dim=non_batch_dims, keepdim=True)
    std = hf_features.std(dim=non_batch_dims, keepdim=True) + epsilon
    noise = torch.randn_like(hf_features)
    return mean + scale_factor * std * noise


class GPUMemoryTracker:
    """
    Context manager that records the peak GPU memory allocated in each `with` block.

        mem_tracker = GPUMemoryTracker(device)
        for epoch in range(epochs):
            mem_tracker.enabled = epoch == 0   # only measure the first epoch
            for batch in train_loader:
                with mem_tracker:
                    loss = ...
                    loss.backward()
                optimizer.step()
            if mem_tracker.enabled:
                mem_tracker.summary()
    """

    def __init__(self, device: torch.device, enabled: bool = True):
        self.device = device
        self.enabled = enabled
        self.peak_mems_bytes: list[int] = []

    def __enter__(self) -> None:
        if self.enabled and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)

    def __exit__(self, exc_type: type[BaseException] | None, exc_val: BaseException | None,
                 exc_tb: TracebackType | None) -> None:
        if self.enabled and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)   # wait for the block's kernels before reading the peak
            self.peak_mems_bytes.append(torch.cuda.max_memory_allocated(self.device))

    def get_stats(self) -> tuple[float, float]:
        """Mean and standard deviation of the recorded peaks, in GiB."""
        if not self.peak_mems_bytes:
            return 0.0, 0.0
        peak_mems_gb = np.array(self.peak_mems_bytes) / (1024**3)
        return float(np.mean(peak_mems_gb)), float(np.std(peak_mems_gb))

    def summary(self) -> None:
        """Print the mean and standard deviation of the recorded peaks."""
        if not self.peak_mems_bytes:
            print("No memory statistics were recorded.")
            return
        mean_gb, std_gb = self.get_stats()
        print(f"Peak Training Memory (1 epoch avg): {mean_gb:.2f} ± {std_gb:.2f} GB", flush=True)
