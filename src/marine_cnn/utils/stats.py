"""Normalization statistics computation and I/O."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple, Union

import numpy as np


def compute_channel_stats(
    data: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-channel mean and standard deviation.

    Args:
        data: Array of shape (N, C, H, W) containing image patches.

    Returns:
        Tuple of (mean, std) arrays, each of shape (C,).
    """
    if data.ndim != 4:
        raise ValueError(f"Expected 4D array (N, C, H, W), got shape {data.shape}")

    # Compute mean and std over N, H, W dimensions
    mean = data.mean(axis=(0, 2, 3))
    std = data.std(axis=(0, 2, 3))

    return mean.astype(np.float32), std.astype(np.float32)


def save_stats(
    path: Union[str, Path],
    mean: np.ndarray,
    std: np.ndarray,
) -> None:
    """Save normalization statistics to a .npz file.

    Args:
        path: Output file path.
        mean: Per-channel means of shape (C,).
        std: Per-channel standard deviations of shape (C,).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, mean=mean, std=std)


def load_stats(path: Union[str, Path]) -> Tuple[np.ndarray, np.ndarray]:
    """Load normalization statistics from a .npz file.

    Args:
        path: Input file path.

    Returns:
        Tuple of (mean, std) arrays.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Statistics file not found: {path}")

    data = np.load(path)
    return data["mean"], data["std"]
