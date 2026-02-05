#!/usr/bin/env python
"""CLI to compute normalization statistics from training data."""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

# Add src to path for development
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from marine_cnn.utils.stats import compute_channel_stats, save_stats


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Compute normalization statistics from training patches."
    )
    parser.add_argument(
        "--train-dir",
        type=str,
        default="data/processed/train",
        help="Directory containing training patches (default: data/processed/train)",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="data/stats.npz",
        help="Output path for statistics file (default: data/stats.npz)",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose logging",
    )

    args = parser.parse_args()

    # Set up logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    logger = logging.getLogger(__name__)

    train_dir = Path(args.train_dir)
    if not train_dir.exists():
        logger.error(f"Training directory not found: {train_dir}")
        sys.exit(1)

    # Find all patch files
    patch_files = sorted(train_dir.glob("*.npz"))
    if not patch_files:
        logger.error(f"No .npz files found in {train_dir}")
        sys.exit(1)

    logger.info(f"Found {len(patch_files)} training patches")

    # Load all training images
    logger.info("Loading training data...")
    images = []
    for patch_file in patch_files:
        data = np.load(patch_file)
        images.append(data["image"])

    # Stack into single array
    data = np.stack(images, axis=0)
    logger.info(f"Training data shape: {data.shape}")

    # Compute statistics
    logger.info("Computing channel statistics...")
    mean, std = compute_channel_stats(data)

    # Save statistics
    output_path = Path(args.output)
    save_stats(output_path, mean, std)
    logger.info(f"Saved statistics to {output_path}")

    # Print statistics
    logger.info("Per-channel statistics:")
    for i, (m, s) in enumerate(zip(mean, std)):
        logger.info(f"  Band {i}: mean={m:.4f}, std={s:.4f}")


if __name__ == "__main__":
    main()
