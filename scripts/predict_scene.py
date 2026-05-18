#!/usr/bin/env python
"""Run whole-scene inference and export georeferenced masks + overlays."""

from __future__ import annotations

import argparse
import csv
import logging
import os
import sys
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import tensorflow as tf  # noqa: E402

from marine_cnn.config import load_config  # noqa: E402
from marine_cnn.inference import ScenePredictor  # noqa: E402
from marine_cnn.models import get_model  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict segmentation masks for full Sentinel-2 scenes.",
    )
    parser.add_argument(
        "--config",
        "-c",
        type=str,
        default="configs/train.yaml",
        help="Path to configuration file (default: configs/train.yaml)",
    )
    parser.add_argument(
        "--checkpoint",
        "-k",
        type=str,
        required=True,
        help="Path to trained checkpoint (.h5)",
    )
    parser.add_argument(
        "--scenes",
        nargs="*",
        default=None,
        help="Scene paths or basenames (without extension). Defaults to all *_all_bands.tif in raw dir.",
    )
    parser.add_argument(
        "--raw-dir",
        type=str,
        default=None,
        help="Override for raw directory (defaults to config.data.raw_dir)",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Output directory root (default: outputs/predictions_full/<experiment>/)",
    )
    parser.add_argument(
        "--mask-suffix",
        type=str,
        default="_RGB",
        help="Suffix to replace '_all_bands' when searching for reference masks (default: _RGB)",
    )
    parser.add_argument(
        "--mask-ext",
        type=str,
        default=".png",
        help="Mask file extension (default: .png)",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=128,
        help="Sliding window stride in pixels (default: 128)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Number of windows to infer per GPU batch (default: 16)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Probability threshold for binary mask (default: 0.5)",
    )
    parser.add_argument(
        "--rgb-bands",
        nargs=3,
        type=int,
        default=[4, 3, 2],
        metavar=("R", "G", "B"),
        help="Band numbers (1-indexed) for RGB composite (default: 4 3 2)",
    )
    parser.add_argument(
        "--rgb-scale",
        nargs=2,
        type=float,
        default=[0.0, 4000.0],
        metavar=("MIN", "MAX"),
        help="Input range mapped to 0-255 for RGB composite (default: 0 4000)",
    )
    parser.add_argument(
        "--false-rgb-bands",
        nargs=3,
        type=int,
        default=[8, 4, 3],
        metavar=("R", "G", "B"),
        help="Band numbers (1-indexed) for false-color composite (default: 8 4 3 = NIR-Red-Green)",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        help="Logging level (default: INFO)",
    )
    return parser.parse_args()


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def discover_scenes(raw_dir: Path, explicit: list[str] | None) -> list[Path]:
    if explicit:
        result: list[Path] = []
        for item in explicit:
            path = Path(item)
            if path.exists():
                result.append(path)
                continue
            candidate = raw_dir / item
            if candidate.exists():
                result.append(candidate)
                continue
            candidate = raw_dir / f"{item}.tif"
            if candidate.exists():
                result.append(candidate)
                continue
            candidate = raw_dir / f"{item}_all_bands.tif"
            if candidate.exists():
                result.append(candidate)
                continue
            raise FileNotFoundError(f"Scene not found: {item}")
        return result

    scenes = sorted(raw_dir.glob("*_all_bands.tif"))
    if not scenes:
        raise FileNotFoundError(f"No *_all_bands.tif files found in {raw_dir}")
    return scenes


def infer_experiment_name(checkpoint: Path) -> str:
    try:
        exp_dir = checkpoint.resolve().parents[1]
        if exp_dir.parent.name == "experiments":
            return exp_dir.name
    except IndexError:
        pass
    return checkpoint.stem


def write_summary(rows: list[dict], output_path: Path) -> None:
    fieldnames = [
        "scene",
        "width",
        "height",
        "has_reference_mask",
        "true_positives",
        "false_positives",
        "false_negatives",
        "precision",
        "recall",
        "iou",
        "dice",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> int:
    args = parse_args()
    configure_logging(args.log_level)
    logger = logging.getLogger("predict_scene")

    checkpoint = Path(args.checkpoint)
    if not checkpoint.exists():
        logger.error("Checkpoint not found: %s", checkpoint)
        return 1

    config = load_config(args.config)
    raw_dir = Path(args.raw_dir) if args.raw_dir else Path(config.data.raw_dir)
    if not raw_dir.exists():
        logger.error("Raw directory not found: %s", raw_dir)
        return 1

    scenes = discover_scenes(raw_dir, args.scenes)
    logger.info("Found %d scene(s) to process", len(scenes))

    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        logger.info("Using %d GPU(s): %s", len(gpus), [gpu.name for gpu in gpus])
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError as exc:
                logger.warning("Could not enable memory growth: %s", exc)
    else:
        logger.info("No GPU detected, running on CPU")

    model = get_model(
        name=config.model.name,
        encoder=config.model.encoder,
        in_channels=config.model.in_channels,
        num_classes=config.model.num_classes,
        pretrained=False,
    )
    model.load_weights(checkpoint)

    predictor = ScenePredictor(
        model=model,
        patch_size=config.preprocessing.patch_size,
        stride=args.stride,
        batch_size=args.batch_size,
        n_channels=config.model.in_channels,
        scale_factor=10000.0,
        threshold=args.threshold,
        rgb_bands=args.rgb_bands,
        rgb_scale=tuple(args.rgb_scale),
        bands=config.data.bands,
        compute_ratios=config.data.compute_ratios,
        ratio_scale=config.data.ratio_scale,
        false_rgb_bands=args.false_rgb_bands,
    )

    experiment_name = infer_experiment_name(checkpoint)
    output_root = (
        Path(args.output)
        if args.output
        else Path("outputs") / "predictions_full" / experiment_name
    )

    summary_rows: list[dict] = []
    for scene_path in scenes:
        mask_path = derive_mask_path(scene_path, args.mask_suffix, args.mask_ext)
        rel_dir = output_root / scene_path.stem
        logger.info("Processing %s", scene_path.name)
        prediction = predictor.predict_scene(
            scene_path,
            mask_path if mask_path and mask_path.exists() else None,
            rel_dir,
        )
        metrics = prediction.metrics or {}
        summary_rows.append(
            {
                "scene": scene_path.name,
                "width": prediction.probability_map.shape[1],
                "height": prediction.probability_map.shape[0],
                "has_reference_mask": bool(prediction.mask_path),
                "true_positives": metrics.get("true_positives", ""),
                "false_positives": metrics.get("false_positives", ""),
                "false_negatives": metrics.get("false_negatives", ""),
                "precision": f"{metrics.get('precision', float('nan')):.3f}"
                if metrics
                else "",
                "recall": f"{metrics.get('recall', float('nan')):.3f}"
                if metrics
                else "",
                "iou": f"{metrics.get('iou', float('nan')):.3f}" if metrics else "",
                "dice": f"{metrics.get('dice', float('nan')):.3f}" if metrics else "",
            }
        )

    summary_path = output_root / "summary.csv"
    write_summary(summary_rows, summary_path)
    logger.info("Saved summary to %s", summary_path)
    return 0


def derive_mask_path(scene_path: Path, suffix: str, ext: str) -> Path:
    if scene_path.stem.endswith("_all_bands"):
        base = scene_path.stem.replace("_all_bands", suffix)
    else:
        base = scene_path.stem + suffix
    return scene_path.with_name(f"{base}{ext}")


if __name__ == "__main__":
    raise SystemExit(main())
