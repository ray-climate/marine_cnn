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
        augmentation_config: Optional[dict] = None,
        balance_classes: bool = False,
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
            augmentation_config: Optional dict with augmentation parameters:
                - horizontal_flip (bool): Enable horizontal flip (default: True)
                - vertical_flip (bool): Enable vertical flip (default: True)
                - rotation_limit (int): Max rotation degrees (default: 360)
                - rotation_prob (float): Rotation probability (default: 0.7)
                - brightness_limit (float): Brightness adjustment limit (default: 0.2)
                - contrast_limit (float): Contrast adjustment limit (default: 0.2)
                - brightness_contrast_prob (float): Brightness/contrast probability (default: 0.5)
                - gaussian_noise (bool): Add Gaussian noise (default: False)
                - gaussian_noise_var_limit (tuple): Variance range for noise (default: (10.0, 50.0))
                - channel_shuffle (bool): Randomly shuffle channels (default: False)
                - elastic_transform (bool): Elastic deformation (default: False)
                - elastic_transform_prob (float): Elastic transform probability (default: 0.3)
            balance_classes: Whether to balance positive/negative patches via oversampling.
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
        self.balance_classes = balance_classes

        # Setup augmentation pipeline
        if self.augment:
            self.augmentations = self._build_augmentation_pipeline(augmentation_config)
        else:
            self.augmentations = None

        # Build class-balanced indexes if requested
        if self.balance_classes:
            self._positive_indices, self._negative_indices = self._scan_class_balance()
            logger.info(
                f"Class balance: {len(self._positive_indices)} positive, "
                f"{len(self._negative_indices)} negative patches"
            )

        self.indexes = np.arange(len(self.file_paths))
        self.on_epoch_end()

    def _build_augmentation_pipeline(
        self, config: Optional[dict] = None
    ) -> A.Compose:
        """Build the augmentation pipeline from config.

        Args:
            config: Augmentation configuration dict.

        Returns:
            Albumentations Compose pipeline.
        """
        config = config or {}

        transforms = []

        # Horizontal flip
        if config.get("horizontal_flip", True):
            transforms.append(A.HorizontalFlip(p=0.5))

        # Vertical flip
        if config.get("vertical_flip", True):
            transforms.append(A.VerticalFlip(p=0.5))

        # Rotation
        rotation_limit = config.get("rotation_limit", 360)
        rotation_prob = config.get("rotation_prob", 0.7)
        if rotation_limit > 0 and rotation_prob > 0:
            transforms.append(A.Rotate(limit=rotation_limit, p=rotation_prob))

        # Brightness and contrast
        brightness_limit = config.get("brightness_limit", 0.2)
        contrast_limit = config.get("contrast_limit", 0.2)
        bc_prob = config.get("brightness_contrast_prob", 0.5)
        if (brightness_limit > 0 or contrast_limit > 0) and bc_prob > 0:
            transforms.append(
                A.RandomBrightnessContrast(
                    brightness_limit=brightness_limit,
                    contrast_limit=contrast_limit,
                    p=bc_prob,
                )
            )

        # Gaussian noise
        if config.get("gaussian_noise", False):
            var_limit = config.get("gaussian_noise_var_limit", (10.0, 50.0))
            transforms.append(A.GaussNoise(var_limit=var_limit, p=0.3))

        # Elastic transform
        if config.get("elastic_transform", False):
            elastic_prob = config.get("elastic_transform_prob", 0.3)
            transforms.append(
                A.ElasticTransform(alpha=120, sigma=120 * 0.05, p=elastic_prob)
            )

        # Channel shuffle
        if config.get("channel_shuffle", False):
            transforms.append(A.ChannelShuffle(p=0.05))

        return A.Compose(transforms, additional_targets={"mask": "mask"})

    def _scan_class_balance(self) -> Tuple[np.ndarray, np.ndarray]:
        """Scan patches to classify as positive or negative.

        Returns:
            Tuple of (positive_indices, negative_indices) arrays.
        """
        positive = []
        negative = []
        for i, fp in enumerate(self.file_paths):
            data = np.load(fp)
            mask = data["mask"]
            if mask.sum() > 0:
                positive.append(i)
            else:
                negative.append(i)
        return np.array(positive), np.array(negative)

    def __len__(self) -> int:
        """Return the number of batches per epoch."""
        return int(np.ceil(len(self.indexes) / self.batch_size))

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
        """Update indexes after each epoch (shuffle and/or balance)."""
        if self.balance_classes and len(self._positive_indices) > 0 and len(self._negative_indices) > 0:
            # Oversample the minority class to match the majority
            n_pos = len(self._positive_indices)
            n_neg = len(self._negative_indices)
            max_count = max(n_pos, n_neg)

            if n_pos < n_neg:
                pos_sampled = np.random.choice(self._positive_indices, size=max_count, replace=True)
                neg_sampled = self._negative_indices.copy()
            else:
                pos_sampled = self._positive_indices.copy()
                neg_sampled = np.random.choice(self._negative_indices, size=max_count, replace=True)

            self.indexes = np.concatenate([pos_sampled, neg_sampled])
        else:
            self.indexes = np.arange(len(self.file_paths))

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
