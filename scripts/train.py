#!/usr/bin/env python
"""Train the marine CNN segmentation model.

Usage:
    python scripts/train.py --config configs/train.yaml
    python scripts/train.py --config configs/train.yaml -o outputs/exp1 -v
    python scripts/train.py --config configs/train.yaml --resume outputs/checkpoints/latest.h5
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

# Set TensorFlow logging level before importing
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from marine_cnn.config import load_config
from marine_cnn.models import get_model
from marine_cnn.training import Trainer
from marine_cnn.training.data_generator import MarineDataGenerator


def setup_logging(verbose: bool) -> None:
    """Configure logging."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train submarine volcano segmentation model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        "-c",
        type=str,
        default="configs/train.yaml",
        help="Path to training config file (default: configs/train.yaml)",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Output directory for checkpoints and logs (overrides config)",
    )
    parser.add_argument(
        "--resume",
        "-r",
        type=str,
        default=None,
        help="Path to checkpoint to resume training from",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose logging",
    )
    return parser.parse_args()


def main() -> int:
    """Main entry point."""
    args = parse_args()
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)

    # Load configuration
    logger.info(f"Loading config from {args.config}")
    config = load_config(args.config)

    # Override output directory if specified
    output_dir = args.output if args.output else config.train.output_dir
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output directory: {output_dir}")

    # Check for GPU
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        logger.info(f"Found {len(gpus)} GPU(s): {[gpu.name for gpu in gpus]}")
        # Enable memory growth to avoid OOM
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError as e:
                logger.warning(f"Could not set memory growth: {e}")
    else:
        logger.warning("No GPU available, training on CPU (this will be slow)")

    # Setup data directories
    train_dir = Path(config.data.output_dir) / "train"
    val_dir = Path(config.data.output_dir) / "val"

    if not train_dir.exists():
        logger.error(f"Training data not found: {train_dir}")
        logger.error("Run 'python scripts/prepare_data.py' first")
        return 1

    if not val_dir.exists():
        logger.error(f"Validation data not found: {val_dir}")
        return 1

    # Create data generators
    logger.info("Creating data generators...")
    patch_size = config.preprocessing.patch_size
    n_channels = config.model.in_channels

    train_generator = MarineDataGenerator.from_directory(
        data_dir=train_dir,
        batch_size=config.train.batch_size,
        dim=(patch_size, patch_size, n_channels),
        shuffle=True,
        augment=config.augmentation.enabled,
        n_channels=n_channels,
    )
    val_generator = MarineDataGenerator.from_directory(
        data_dir=val_dir,
        batch_size=config.train.batch_size,
        dim=(patch_size, patch_size, n_channels),
        shuffle=False,
        augment=False,
        n_channels=n_channels,
    )

    logger.info(f"Training batches: {len(train_generator)}")
    logger.info(f"Validation batches: {len(val_generator)}")

    # Create model
    logger.info(f"Creating model: {config.model.name} with {config.model.encoder} encoder")
    model = get_model(
        name=config.model.name,
        encoder=config.model.encoder,
        in_channels=config.model.in_channels,
        num_classes=config.model.num_classes,
        pretrained=config.model.pretrained,
    )

    # Count parameters
    total_params = model.count_params()
    trainable_params = sum(
        tf.keras.backend.count_params(w) for w in model.trainable_weights
    )
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")

    # Create trainer
    trainer = Trainer(
        model=model,
        train_generator=train_generator,
        val_generator=val_generator,
        output_dir=output_dir,
        epochs=config.train.epochs,
        learning_rate=config.train.learning_rate,
        patience=config.train.patience,
        seed=config.train.seed,
    )

    # Compile model
    trainer.compile()

    # Resume from checkpoint if specified
    if args.resume:
        trainer.load_weights(args.resume)
        logger.info(f"Resumed from checkpoint: {args.resume}")

    # Train
    logger.info("Starting training...")
    history = trainer.train()

    logger.info("=" * 50)
    logger.info("Training complete!")

    # Report final metrics
    if history:
        final_iou = history.get("val_iou_score", [None])[-1]
        best_iou = max(history.get("val_iou_score", [0]))
        if final_iou is not None:
            logger.info(f"Final validation IoU: {final_iou:.4f}")
        if best_iou > 0:
            logger.info(f"Best validation IoU: {best_iou:.4f}")

    logger.info(f"Checkpoints saved to: {output_dir / 'checkpoints'}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
