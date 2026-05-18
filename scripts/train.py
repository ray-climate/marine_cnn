#!/usr/bin/env python
"""Train the marine CNN segmentation model.

Usage:
    python scripts/train.py --config configs/train.yaml
    python scripts/train.py -e exp_001_baseline --config configs/experiments/exp_001_baseline.yaml
    python scripts/train.py --experiment my_exp --config configs/train.yaml -v
    python scripts/train.py --config configs/train.yaml --resume experiments/exp_001/checkpoints/latest.h5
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
from marine_cnn.training import Experiment, Trainer
from marine_cnn.training.data_generator import MarineDataGenerator


def setup_logging(verbose: bool, log_file: Path = None) -> None:
    """Configure logging.

    Args:
        verbose: Enable debug logging.
        log_file: Optional path to log file.
    """
    level = logging.DEBUG if verbose else logging.INFO

    handlers = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file))

    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
    )


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train submarine volcano segmentation model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--experiment",
        "-e",
        type=str,
        default=None,
        help="Experiment name (e.g., 'exp_001_baseline'). Creates structured output in experiments/<name>/",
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
        help="Output directory (legacy mode, ignored if --experiment is set)",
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

    # Determine output directory
    if args.experiment:
        experiment = Experiment(
            name=args.experiment,
            config=None,  # Will be set after loading
            base_dir="experiments",
        )
        output_dir = experiment.dir
    else:
        output_dir = Path(args.output) if args.output else Path("outputs")
        experiment = None

    # Setup logging (log file will be set up after experiment directory is created)
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)

    # Load configuration
    logger.info(f"Loading config from {args.config}")
    config = load_config(args.config)

    # Setup experiment if using experiment mode
    if experiment:
        experiment.config = config
        try:
            experiment.setup()
        except FileExistsError as e:
            logger.error(str(e))
            return 1
        output_dir = experiment.dir

        # Add file logging to experiment directory
        file_handler = logging.FileHandler(experiment.logs_dir / "training.log")
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        )
        logging.getLogger().addHandler(file_handler)
    else:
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

    # Build augmentation config dict from config
    augmentation_config = {
        "horizontal_flip": config.augmentation.horizontal_flip,
        "vertical_flip": config.augmentation.vertical_flip,
        "rotation_limit": config.augmentation.rotation_limit,
        "rotation_prob": config.augmentation.rotation_prob,
        "brightness_limit": config.augmentation.brightness_limit,
        "contrast_limit": config.augmentation.contrast_limit,
        "brightness_contrast_prob": config.augmentation.brightness_contrast_prob,
        "gaussian_noise": config.augmentation.gaussian_noise,
        "gaussian_noise_var_limit": config.augmentation.gaussian_noise_var_limit,
        "channel_shuffle": config.augmentation.channel_shuffle,
        "elastic_transform": config.augmentation.elastic_transform,
        "elastic_transform_prob": config.augmentation.elastic_transform_prob,
    }

    train_generator = MarineDataGenerator.from_directory(
        data_dir=train_dir,
        batch_size=config.train.batch_size,
        dim=(patch_size, patch_size, n_channels),
        shuffle=True,
        augment=config.augmentation.enabled,
        n_channels=n_channels,
        augmentation_config=augmentation_config,
        balance_classes=config.augmentation.balance_classes,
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
        weight_decay=config.train.weight_decay,
        warmup_epochs=config.train.warmup_epochs,
        min_lr=config.train.min_lr,
        patience=config.train.patience,
        checkpoint_every=config.train.checkpoint_every,
        seed=config.train.seed,
        lr_schedule=config.train.lr_schedule,
        freeze_encoder_epochs=config.train.freeze_encoder_epochs,
        encoder_name=config.model.encoder,
    )

    # Compile model with loss weights from config
    trainer.compile(
        dice_weight=config.loss.dice_weight,
        focal_weight=config.loss.focal_weight,
    )

    # Resume from checkpoint if specified
    if args.resume:
        trainer.load_weights(args.resume)
        logger.info(f"Resumed from checkpoint: {args.resume}")

    # Train
    logger.info("Starting training...")
    history = trainer.train()

    logger.info("=" * 50)
    logger.info("Training complete!")

    # Collect metrics
    final_metrics = {}
    best_epoch = None
    total_epochs = len(history.get("loss", []))

    if history:
        # Final metrics
        for key in ["val_loss", "val_iou_score", "val_precision", "val_recall"]:
            if key in history and history[key]:
                final_metrics[key] = history[key][-1]

        # Best metrics
        if "val_iou_score" in history and history["val_iou_score"]:
            best_iou = max(history["val_iou_score"])
            best_epoch = history["val_iou_score"].index(best_iou) + 1
            final_metrics["best_val_iou_score"] = best_iou

        if "val_loss" in history and history["val_loss"]:
            best_loss = min(history["val_loss"])
            final_metrics["best_val_loss"] = best_loss

    # Report final metrics
    if final_metrics.get("val_iou_score"):
        logger.info(f"Final validation IoU: {final_metrics['val_iou_score']:.4f}")
    if final_metrics.get("best_val_iou_score"):
        logger.info(f"Best validation IoU: {final_metrics['best_val_iou_score']:.4f} (epoch {best_epoch})")

    # Save experiment summary
    if experiment:
        experiment.save_summary(
            metrics=final_metrics,
            best_epoch=best_epoch,
            total_epochs=total_epochs,
        )
        logger.info(f"Experiment summary saved to: {experiment.summary_path}")
        logger.info(f"Experiment registry updated: experiments/registry.csv")

    logger.info(f"Checkpoints saved to: {output_dir / 'checkpoints'}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
