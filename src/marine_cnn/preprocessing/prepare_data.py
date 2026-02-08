"""Main preprocessing logic for preparing the dataset."""

import logging
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from ..config import Config
from ..utils.stats import compute_channel_stats, save_stats
from .io import find_image_mask_pairs, load_geotiff, load_mask
from .patcher import Patch, extract_patches, save_patch

logger = logging.getLogger(__name__)


def _compute_ratio_bands(
    image: np.ndarray,
    bands: List[int],
    scale: float = 2000.0,
    eps: float = 1e-6,
) -> np.ndarray:
    """Compute spectral ratio bands and append to image.

    Computes NIR/green, NIR/red, green/blue ratios, scales them to
    match Sentinel-2 reflectance range, and concatenates to the image.

    Args:
        image: Array of shape (C, H, W) with selected bands.
        bands: List of 1-indexed band numbers corresponding to image channels.
        scale: Multiply ratios by this value (default 2000.0 so that after
               /10000 normalization, ratios land in ~0-1).
        eps: Small value to avoid division by zero.

    Returns:
        Array of shape (C+3, H, W) with ratio bands appended.
    """
    # Build index map: Sentinel-2 band number -> channel index
    band_to_idx = {b: i for i, b in enumerate(bands)}

    nir = image[band_to_idx[8]].astype(np.float64)
    green = image[band_to_idx[3]].astype(np.float64)
    red = image[band_to_idx[4]].astype(np.float64)
    blue = image[band_to_idx[2]].astype(np.float64)

    nir_green = (nir / (green + eps) * scale).astype(np.float32)
    nir_red = (nir / (red + eps) * scale).astype(np.float32)
    green_blue = (green / (blue + eps) * scale).astype(np.float32)

    ratios = np.stack([nir_green, nir_red, green_blue], axis=0)
    return np.concatenate([image, ratios], axis=0)


def split_by_image(
    image_paths: List[Path],
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> Dict[str, List[Path]]:
    """Split images into train/val/test sets.

    Args:
        image_paths: List of image paths.
        train_ratio: Fraction for training set.
        val_ratio: Fraction for validation set.
        seed: Random seed for reproducibility.

    Returns:
        Dictionary with 'train', 'val', 'test' keys mapping to lists of paths.
    """
    rng = np.random.default_rng(seed)
    n_images = len(image_paths)

    # Shuffle indices
    indices = rng.permutation(n_images)

    # Calculate split points
    n_train = int(n_images * train_ratio)
    n_val = int(n_images * val_ratio)

    # Split indices
    train_idx = indices[:n_train]
    val_idx = indices[n_train : n_train + n_val]
    test_idx = indices[n_train + n_val :]

    return {
        "train": [image_paths[i] for i in train_idx],
        "val": [image_paths[i] for i in val_idx],
        "test": [image_paths[i] for i in test_idx],
    }


def prepare_dataset(config: Config) -> Dict[str, int]:
    """Prepare the full dataset according to configuration.

    Args:
        config: Configuration object.

    Returns:
        Dictionary with patch counts per split.
    """
    raw_dir = Path(config.data.raw_dir)
    output_dir = Path(config.data.output_dir)
    stats_path = Path(config.data.stats_path)

    # Find all image-mask pairs
    pairs = find_image_mask_pairs(raw_dir)
    if not pairs:
        raise ValueError(f"No image-mask pairs found in {raw_dir}")

    logger.info(f"Found {len(pairs)} image-mask pairs")

    # Get list of image paths and create mapping to mask paths
    image_paths = [img for img, _ in pairs]
    image_to_mask = {img: mask for img, mask in pairs}

    # Split by source image
    if config.split.by_image:
        splits = split_by_image(
            image_paths,
            config.split.train,
            config.split.val,
            config.split.seed,
        )
    else:
        # If not splitting by image, put all in "all" and split patches later
        splits = {"all": image_paths}

    # Process each split
    patch_counts = defaultdict(int)
    all_train_patches: List[np.ndarray] = []  # For computing stats

    for split_name, split_images in splits.items():
        if not split_images:
            logger.warning(f"No images in {split_name} split")
            continue

        split_output_dir = output_dir / split_name
        split_output_dir.mkdir(parents=True, exist_ok=True)

        patch_idx = 0
        positive_pixels = 0
        total_pixels = 0

        for image_path in split_images:
            mask_path = image_to_mask[image_path]

            logger.info(f"Processing {image_path.name} for {split_name}")

            # Load image and mask
            image = load_geotiff(image_path, bands=config.data.bands)
            mask = load_mask(mask_path)

            # Compute and append ratio bands if requested
            if config.data.compute_ratios:
                image = _compute_ratio_bands(
                    image,
                    bands=config.data.bands,
                    scale=config.data.ratio_scale,
                )

            # Extract patches
            patches = extract_patches(
                image=image,
                mask=mask,
                patch_size=config.preprocessing.patch_size,
                stride=config.preprocessing.stride,
                source_name=image_path.stem,
                min_mask_ratio=config.preprocessing.min_mask_ratio,
            )

            # Save patches
            for patch in patches:
                save_patch(patch, split_output_dir, patch_idx)
                patch_idx += 1

                # Track class balance
                positive_pixels += patch.mask.sum()
                total_pixels += patch.mask.size

                # Collect training data for stats
                if split_name == "train":
                    all_train_patches.append(patch.image)

        patch_counts[split_name] = patch_idx

        # Log class balance
        if total_pixels > 0:
            pos_ratio = positive_pixels / total_pixels
            logger.info(
                f"{split_name}: {patch_idx} patches, "
                f"positive pixel ratio: {pos_ratio:.4f}"
            )

    # Compute and save normalization statistics from training data
    if all_train_patches:
        logger.info("Computing normalization statistics from training data...")
        train_data = np.stack(all_train_patches, axis=0)  # (N, C, H, W)
        mean, std = compute_channel_stats(train_data)
        save_stats(stats_path, mean, std)
        logger.info(f"Saved statistics to {stats_path}")

    return dict(patch_counts)
