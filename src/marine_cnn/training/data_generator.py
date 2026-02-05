"""Keras data generator for marine CNN training."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import albumentations as A
import numpy as np
from tensorflow.keras.utils import Sequence

logger = logging.getLogger(__name__)


class MarineDataGenerator(Sequence):
    """Keras Sequence generator for loading .npz patch files.

    Loads patches from .npz files and applies augmentation during training.
    """

    def __init__(
        self,
        file_paths: List[str | Path],
        batch_size: int = 32,
        dim: Tuple[int, int, int] = (256, 256, 12),
        n_channels: int = 12,
        n_classes: int = 1,
        shuffle: bool = True,
        augment: bool = False,
        normalize: bool = True,
        scale_factor: float = 10000.0,
    ):
        """Initialize the data generator.

        Args:
            file_paths: List of paths to .npz patch files.
            batch_size: Number of samples per batch.
            dim: Dimensions of input data (H, W, C).
            n_channels: Number of input channels.
            n_classes: Number of output classes.
            shuffle: Whether to shuffle data after each epoch.
            augment: Whether to apply data augmentation.
            normalize: Whether to normalize input data.
            scale_factor: Division factor for normalization (default 10000 for Sentinel-2).
        """
        self.file_paths = [str(p) for p in file_paths]
        self.batch_size = batch_size
        self.dim = dim
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.shuffle = shuffle
        self.augment = augment
        self.normalize = normalize
        self.scale_factor = scale_factor

        # Setup augmentation pipeline
        if self.augment:
            self.augmentations = A.Compose(
                [
                    A.HorizontalFlip(p=0.5),
                    A.VerticalFlip(p=0.5),
                    A.Rotate(limit=360, p=0.7),
                    A.RandomBrightnessContrast(
                        brightness_limit=0.2, contrast_limit=0.2, p=0.5
                    ),
                ],
                additional_targets={"mask": "mask"},
            )
        else:
            self.augmentations = None

        self.indexes = np.arange(len(self.file_paths))
        self.on_epoch_end()

    def __len__(self) -> int:
        """Return the number of batches per epoch."""
        return int(np.ceil(len(self.file_paths) / self.batch_size))

    def __getitem__(self, index: int) -> Tuple[np.ndarray, np.ndarray]:
        """Generate one batch of data.

        Args:
            index: Batch index.

        Returns:
            Tuple of (images, masks) arrays.
        """
        # Get batch indices
        start_idx = index * self.batch_size
        end_idx = min((index + 1) * self.batch_size, len(self.file_paths))
        batch_indexes = self.indexes[start_idx:end_idx]

        # Get file paths for this batch
        batch_files = [self.file_paths[i] for i in batch_indexes]

        # Generate data
        X, y = self._data_generation(batch_files)

        return X, y

    def on_epoch_end(self) -> None:
        """Shuffle indexes after each epoch."""
        if self.shuffle:
            np.random.shuffle(self.indexes)

    def _data_generation(
        self, batch_files: List[str]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate data for a batch.

        Args:
            batch_files: List of file paths for this batch.

        Returns:
            Tuple of (images, masks) arrays.
        """
        batch_len = len(batch_files)
        X = np.zeros((batch_len, *self.dim), dtype=np.float32)
        y = np.zeros((batch_len, self.dim[0], self.dim[1], 1), dtype=np.float32)

        for i, file_path in enumerate(batch_files):
            data = np.load(file_path)

            # Load image - handle both (C, H, W) and (H, W, C) formats
            image = data["image"]
            if image.shape[0] == self.n_channels:
                # Convert from (C, H, W) to (H, W, C)
                image = np.transpose(image, (1, 2, 0))

            # Select channels if needed
            image = image[:, :, : self.n_channels]

            # Load mask
            mask = data["mask"]

            # Normalize image
            if self.normalize:
                image = image / self.scale_factor

            # Ensure correct dtypes for augmentation
            image = image.astype(np.float32)
            mask = mask.astype(np.uint8)

            # Apply augmentation
            if self.augmentations is not None:
                augmented = self.augmentations(image=image, mask=mask)
                image = augmented["image"]
                mask = augmented["mask"]

            # Store in batch arrays
            X[i] = image
            y[i, :, :, 0] = mask.astype(np.float32)

        return X, y

    @classmethod
    def from_directory(
        cls,
        data_dir: str | Path,
        batch_size: int = 32,
        dim: Tuple[int, int, int] = (256, 256, 12),
        shuffle: bool = True,
        augment: bool = False,
        **kwargs,
    ) -> "MarineDataGenerator":
        """Create a generator from a directory of .npz files.

        Args:
            data_dir: Directory containing .npz patch files.
            batch_size: Number of samples per batch.
            dim: Dimensions of input data (H, W, C).
            shuffle: Whether to shuffle data.
            augment: Whether to apply augmentation.
            **kwargs: Additional arguments passed to __init__.

        Returns:
            MarineDataGenerator instance.
        """
        data_dir = Path(data_dir)
        if not data_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {data_dir}")

        file_paths = sorted(data_dir.glob("*.npz"))
        if not file_paths:
            raise ValueError(f"No .npz files found in {data_dir}")

        logger.info(f"Found {len(file_paths)} patches in {data_dir}")

        return cls(
            file_paths=file_paths,
            batch_size=batch_size,
            dim=dim,
            shuffle=shuffle,
            augment=augment,
            **kwargs,
        )
