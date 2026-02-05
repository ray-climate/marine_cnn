#!/usr/bin/env python
"""CLI entry point for data preprocessing."""

import argparse
import logging
import sys
from pathlib import Path

# Add src to path for development
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from marine_cnn.config import load_config
from marine_cnn.preprocessing import prepare_dataset


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Prepare marine CNN dataset from raw GeoTIFF images."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to configuration file (default: configs/default.yaml)",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose logging",
    )

    args = parser.parse_args()

    # Set up logging - only show INFO+ from our code, suppress third-party debug logs
    logging.basicConfig(
        level=logging.WARNING,  # Suppress third-party debug/info logs
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    # Set our loggers to desired level
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.getLogger("__main__").setLevel(log_level)
    logging.getLogger("marine_cnn").setLevel(log_level)
    logger = logging.getLogger(__name__)

    # Load configuration
    logger.info(f"Loading configuration from {args.config}")
    config = load_config(args.config)

    # Run preprocessing
    logger.info("Starting data preparation...")
    patch_counts = prepare_dataset(config)

    # Report results
    total = sum(patch_counts.values())
    logger.info("Data preparation complete!")
    logger.info(f"Total patches: {total}")
    for split, count in patch_counts.items():
        logger.info(f"  {split}: {count} patches")


if __name__ == "__main__":
    main()
