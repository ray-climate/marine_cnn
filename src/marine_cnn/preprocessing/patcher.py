"""Patch extraction logic for creating training samples."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Union

import numpy as np


@dataclass
class Patch:
    """A single patch extracted from an image."""

    image: np.ndarray  # Shape: (C, H, W)
    mask: np.ndarray  # Shape: (H, W)
    source_image: str  # Name of source image for tracking
    row: int  # Top-left row in source image
    col: int  # Top-left column in source image

    @property
    def mask_ratio(self) -> float:
        """Fraction of positive pixels in the mask."""
        return float(self.mask.sum()) / self.mask.size


def extract_patches(
    image: np.ndarray,
    mask: np.ndarray,
    patch_size: int,
    stride: int,
    source_name: str = "",
    min_mask_ratio: float = 0.0,
) -> List[Patch]:
    """Extract overlapping patches from an image and mask.

    Args:
        image: Image array of shape (C, H, W).
        mask: Binary mask array of shape (H, W).
        patch_size: Size of square patches.
        stride: Step size between patches (overlap = patch_size - stride).
        source_name: Name of source image for tracking.
        min_mask_ratio: Minimum fraction of positive pixels to keep a patch.

    Returns:
        List of Patch objects.
    """
    if image.ndim != 3:
        raise ValueError(f"Image must be 3D (C, H, W), got shape {image.shape}")
    if mask.ndim != 2:
        raise ValueError(f"Mask must be 2D (H, W), got shape {mask.shape}")

    _, height, width = image.shape
    if mask.shape != (height, width):
        raise ValueError(
            f"Mask shape {mask.shape} doesn't match image shape (H={height}, W={width})"
        )

    patches = []

    for row in range(0, height - patch_size + 1, stride):
        for col in range(0, width - patch_size + 1, stride):
            # Extract patch
            img_patch = image[:, row : row + patch_size, col : col + patch_size]
            mask_patch = mask[row : row + patch_size, col : col + patch_size]

            patch = Patch(
                image=img_patch,
                mask=mask_patch,
                source_image=source_name,
                row=row,
                col=col,
            )

            # Filter by minimum mask ratio
            if patch.mask_ratio >= min_mask_ratio:
                patches.append(patch)

    return patches


def save_patch(patch: Patch, output_dir: Path, index: int) -> Path:
    """Save a patch to disk as a compressed .npz file.

    Args:
        patch: Patch object to save.
        output_dir: Directory to save the patch.
        index: Index for naming the file.

    Returns:
        Path to saved file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create filename with source image info
    safe_source = patch.source_image.replace("/", "_").replace("\\", "_")
    filename = f"patch_{index:06d}_{safe_source}_r{patch.row}_c{patch.col}.npz"
    output_path = output_dir / filename

    np.savez_compressed(
        output_path,
        image=patch.image,
        mask=patch.mask,
        source_image=patch.source_image,
        row=patch.row,
        col=patch.col,
    )

    return output_path


def load_patch(path: Path) -> Patch:
    """Load a patch from a .npz file.

    Args:
        path: Path to the .npz file.

    Returns:
        Patch object.
    """
    data = np.load(path)
    return Patch(
        image=data["image"],
        mask=data["mask"],
        source_image=str(data["source_image"]),
        row=int(data["row"]),
        col=int(data["col"]),
    )
