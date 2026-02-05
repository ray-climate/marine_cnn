"""Pytest fixtures for marine_cnn tests."""

import tempfile
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pytest
import yaml


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test outputs."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def sample_image() -> np.ndarray:
    """Create a sample 12-channel image array."""
    # Shape: (C, H, W) = (12, 64, 64)
    np.random.seed(42)
    return np.random.randint(0, 10000, size=(12, 64, 64), dtype=np.uint16)


@pytest.fixture
def sample_mask() -> np.ndarray:
    """Create a sample binary mask array."""
    # Shape: (H, W) = (64, 64) with some positive pixels
    np.random.seed(42)
    mask = np.zeros((64, 64), dtype=np.uint8)
    # Add a square region of positive pixels
    mask[20:40, 20:40] = 1
    return mask


@pytest.fixture
def sample_patch(sample_image, sample_mask, temp_dir) -> Path:
    """Create and save a sample patch file."""
    patch_path = temp_dir / "patch_000001_test_r0_c0.npz"
    np.savez_compressed(
        patch_path,
        image=sample_image,
        mask=sample_mask,
        source_image="test_image",
        row=0,
        col=0,
    )
    return patch_path


@pytest.fixture
def sample_patches_dir(sample_image, sample_mask, temp_dir) -> Path:
    """Create a directory with multiple sample patches."""
    patches_dir = temp_dir / "patches"
    patches_dir.mkdir()

    # Create 10 patches
    for i in range(10):
        np.savez_compressed(
            patches_dir / f"patch_{i:06d}_test_r0_c{i}.npz",
            image=sample_image,
            mask=sample_mask if i % 2 == 0 else np.zeros_like(sample_mask),
            source_image="test_image",
            row=0,
            col=i * 10,
        )

    return patches_dir


@pytest.fixture
def minimal_config_dict() -> Dict:
    """Create a minimal valid configuration dictionary."""
    return {
        "data": {
            "raw_dir": "data/raw",
            "output_dir": "data/processed",
            "stats_path": "data/stats.npz",
            "bands": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
        },
        "preprocessing": {
            "patch_size": 256,
            "stride": 230,
            "min_mask_ratio": 0.0,
        },
        "split": {
            "train": 0.7,
            "val": 0.15,
            "test": 0.15,
            "seed": 42,
            "by_image": True,
        },
        "augmentation": {
            "enabled": True,
            "horizontal_flip": True,
            "vertical_flip": True,
            "random_rotate": True,
            "normalize": True,
        },
        "model": {
            "name": "unet",
            "encoder": "resnet18",
            "pretrained": False,  # Use False for faster tests
            "in_channels": 12,
            "num_classes": 1,
        },
        "train": {
            "epochs": 2,  # Small for testing
            "batch_size": 2,
            "learning_rate": 0.001,
            "weight_decay": 0.0,
            "warmup_epochs": 0,
            "min_lr": 1e-6,
            "patience": 5,
            "use_amp": False,
            "checkpoint_every": 0,
            "num_workers": 0,
            "seed": 42,
            "output_dir": "outputs",
        },
        "loss": {
            "dice_weight": 1.0,
            "focal_weight": 1.0,
        },
        "callbacks": {
            "monitor_metric": "val_loss",
            "monitor_mode": "min",
        },
    }


@pytest.fixture
def sample_config_file(minimal_config_dict, temp_dir) -> Path:
    """Create a sample config YAML file."""
    config_path = temp_dir / "config.yaml"
    with open(config_path, "w") as f:
        yaml.dump(minimal_config_dict, f)
    return config_path


@pytest.fixture
def small_image() -> np.ndarray:
    """Create a small image for quick patch extraction tests."""
    np.random.seed(42)
    return np.random.randint(0, 10000, size=(12, 32, 32), dtype=np.uint16)


@pytest.fixture
def small_mask() -> np.ndarray:
    """Create a small mask for quick tests."""
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[8:24, 8:24] = 1
    return mask
