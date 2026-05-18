#!/usr/bin/env python
"""Run model inference on saved patches and create visualization artefacts."""

from __future__ import annotations

import argparse
import csv
import logging
import os
import sys
from pathlib import Path

# Reduce TensorFlow verbosity before importing it
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from marine_cnn.config import load_config
from marine_cnn.inference import PatchPredictor, discover_positive_patches
from marine_cnn.models import get_model
import tensorflow as tf


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run inference on stored patches and create RGB/mask previews",
    )
    parser.add_argument(
        "--config",
        "-c",
        type=str,
        default="configs/train.yaml",
        help="Path to config used for training (defaults to configs/train.yaml)",
    )
    parser.add_argument(
        "--checkpoint",
        "-k",
        type=str,
        required=True,
        help="Path to Keras checkpoint (.h5) to load weights from",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=["train", "val", "test"],
        help="Dataset split to sample patches from (default: val)",
    )
    parser.add_argument(
        "--patch-dir",
        type=str,
        default=None,
        help="Optional override for patch directory (skips --split)",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Output directory for predictions (default: outputs/predictions/<exp>/<split>)",
    )
    parser.add_argument(
        "--experiment-name",
        "-e",
        type=str,
        default=None,
        help="Optional label for this prediction run (default inferred from checkpoint path)",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=12,
        help="Number of positive patches to predict (default: 12)",
    )
    parser.add_argument(
        "--min-positive-pixels",
        type=int,
        default=200,
        help="Minimum number of mask pixels required when sampling positives",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Probability threshold for binarizing predictions (default: 0.5)",
    )
    parser.add_argument(
        "--rgb-bands",
        nargs=3,
        type=int,
        default=[4, 3, 2],
        metavar=("R", "G", "B"),
        help="Band numbers (1-indexed) to use for RGB rendering (default: 4 3 2)",
    )
    parser.add_argument(
        "--rgb-scale",
        nargs=2,
        type=float,
        default=[0.0, 4000.0],
        metavar=("MIN", "MAX"),
        help="Input value range mapped to 0-255 for RGB composite (default: 0 4000)",
    )
    parser.add_argument(
        "--scale-factor",
        type=float,
        default=10000.0,
        help="Scale factor applied to raw pixel values (default: 10000)",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        help="Logging level (default: INFO)",
    )
    return parser.parse_args()


def infer_experiment_name(args: argparse.Namespace, checkpoint: Path) -> str:
    if args.experiment_name:
        return args.experiment_name
    try:
        exp_dir = checkpoint.resolve().parents[1]
        if exp_dir.parent.name == "experiments":
            return exp_dir.name
    except IndexError:
        pass
    return checkpoint.stem


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def write_summary(results, summary_path: Path) -> None:
    fieldnames = [
        "patch",
        "source_image",
        "row",
        "col",
        "true_positives",
        "false_positives",
        "false_negatives",
        "truth_pixels",
        "predicted_pixels",
        "precision",
        "recall",
        "iou",
        "dice",
        "relative_path",
    ]
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for prediction in results:
            metrics = prediction.metrics
            rel_path = Path(prediction.source_image) / prediction.patch_path.stem
            writer.writerow(
                {
                    "patch": prediction.patch_path.name,
                    "source_image": prediction.source_image,
                    "row": prediction.row,
                    "col": prediction.col,
                    "true_positives": metrics["true_positives"],
                    "false_positives": metrics["false_positives"],
                    "false_negatives": metrics["false_negatives"],
                    "truth_pixels": metrics["truth_pixels"],
                    "predicted_pixels": metrics["predicted_pixels"],
                    "precision": f"{metrics['precision']:.3f}",
                    "recall": f"{metrics['recall']:.3f}",
                    "iou": f"{metrics['iou']:.3f}",
                    "dice": f"{metrics['dice']:.3f}",
                    "relative_path": str(rel_path),
                }
            )


def main() -> int:
    args = parse_args()
    configure_logging(args.log_level)
    logger = logging.getLogger("predict")

    checkpoint = Path(args.checkpoint)
    if not checkpoint.exists():
        logger.error("Checkpoint not found: %s", checkpoint)
        return 1

    config = load_config(args.config)

    patch_dir = Path(args.patch_dir) if args.patch_dir else Path(
        config.data.output_dir
    ) / args.split
    if not patch_dir.exists():
        logger.error("Patch directory not found: %s", patch_dir)
        return 1

    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        logger.info("Using %d GPU(s): %s", len(gpus), [gpu.name for gpu in gpus])
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError as exc:
                logger.warning("Could not enable memory growth: %s", exc)
    else:
        logger.info("No GPU detected, running predictions on CPU")

    experiment_name = infer_experiment_name(args, checkpoint)
    default_output = (
        Path("outputs") / "predictions" / experiment_name / args.split
    )
    output_root = Path(args.output) if args.output else default_output

    logger.info("Loading model from %s", checkpoint)
    model = get_model(
        name=config.model.name,
        encoder=config.model.encoder,
        in_channels=config.model.in_channels,
        num_classes=config.model.num_classes,
        pretrained=False,
    )
    model.load_weights(checkpoint)

    predictor = PatchPredictor(
        model=model,
        raw_dir=config.data.raw_dir,
        patch_size=config.preprocessing.patch_size,
        n_channels=config.model.in_channels,
        scale_factor=args.scale_factor,
        threshold=args.threshold,
        rgb_bands=args.rgb_bands,
        rgb_scale=tuple(args.rgb_scale),
    )

    positive_patches = discover_positive_patches(
        data_dir=patch_dir,
        min_positive_pixels=args.min_positive_pixels,
        limit=args.num_samples,
    )

    if not positive_patches:
        logger.error(
            "No patches with at least %d positive pixels were found in %s",
            args.min_positive_pixels,
            patch_dir,
        )
        return 1

    logger.info(
        "Running predictions for %d patches; outputs in %s",
        len(positive_patches),
        output_root,
    )

    results = predictor.batch_predict(positive_patches, output_root)
    summary_path = output_root / "summary.csv"
    write_summary(results, summary_path)
    logger.info("Saved summary to %s", summary_path)
    logger.info("Inference complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
