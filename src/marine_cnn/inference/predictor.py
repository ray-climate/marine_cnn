"""Prediction utilities for running inference and visualizing patch results."""

from __future__ import annotations

import ctypes
import json
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import matplotlib

# Always use a non-interactive backend for CLI usage
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_libstdc = Path(sys.prefix) / "lib" / "libstdc++.so.6"
if _libstdc.exists():
    try:
        ctypes.CDLL(str(_libstdc), mode=ctypes.RTLD_GLOBAL)
    except OSError:
        pass

from osgeo import gdal
from tensorflow.keras.models import Model

logger = logging.getLogger(__name__)

# Ensure GDAL raises Python exceptions on IO errors
gdal.UseExceptions()


@dataclass
class PatchPrediction:
    """Container for a single patch prediction and related artefacts."""

    patch_path: Path
    source_image: str
    row: int
    col: int
    rgb_image: np.ndarray
    truth_mask: np.ndarray
    probabilities: np.ndarray
    binary_mask: np.ndarray
    metrics: dict


def discover_positive_patches(
    data_dir: str | Path,
    min_positive_pixels: int = 50,
    limit: int | None = None,
) -> List[Path]:
    """Return patch paths that contain a minimum number of positive pixels.

    Args:
        data_dir: Directory with .npz patch files.
        min_positive_pixels: Minimum number of mask pixels > 0 that must be present.
        limit: Optional cap on number of returned patches (highest-count first).

    Returns:
        List of patch file paths sorted by descending positive coverage.
    """
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Patch directory not found: {data_dir}")

    candidates: List[tuple[Path, int]] = []
    total_files = 0

    for patch_path in sorted(data_dir.glob("*.npz")):
        total_files += 1
        with np.load(patch_path) as data:
            mask = data["mask"]
            positives = int(mask.sum())
        if positives >= min_positive_pixels:
            candidates.append((patch_path, positives))

    candidates.sort(key=lambda item: item[1], reverse=True)
    if limit is not None:
        candidates = candidates[:limit]

    logger.info(
        "Selected %d positive patches (>= %d px) out of %d files in %s",
        len(candidates),
        min_positive_pixels,
        total_files,
        data_dir,
    )
    return [path for path, _ in candidates]


class PatchPredictor:
    """Loads a trained model to run inference on saved patch files."""

    def __init__(
        self,
        model: Model,
        raw_dir: str | Path,
        patch_size: int = 256,
        n_channels: int = 12,
        scale_factor: float = 10000.0,
        threshold: float = 0.5,
        rgb_bands: Sequence[int] = (4, 3, 2),
        rgb_scale: Tuple[float, float] = (0.0, 4000.0),
    ):
        self.model = model
        self.raw_dir = Path(raw_dir)
        self.patch_size = patch_size
        self.n_channels = n_channels
        self.scale_factor = scale_factor
        self.threshold = threshold
        self.rgb_bands = tuple(int(b) for b in rgb_bands)
        self.rgb_scale = rgb_scale

    def predict_patch(self, patch_path: Path) -> PatchPrediction:
        """Run inference on a single patch file."""
        image, mask, source_image, row, col = self._load_patch_arrays(patch_path)

        inputs = image.astype(np.float32) / self.scale_factor
        probabilities = self.model.predict(
            inputs[np.newaxis, ...], verbose=0
        )[0, ..., 0]

        binary_mask = probabilities >= self.threshold
        truth_mask = mask.astype(bool)

        try:
            rgb = self._load_rgb_from_raw(
                source_image=source_image, row=row, col=col
            )
        except FileNotFoundError:
            logger.warning(
                "Raw file for %s not found, falling back to patch channels for RGB",
                source_image,
            )
            rgb = self._build_rgb_from_patch(image)

        metrics = self._compute_metrics(binary_mask, truth_mask)

        return PatchPrediction(
            patch_path=patch_path,
            source_image=source_image,
            row=row,
            col=col,
            rgb_image=rgb,
            truth_mask=truth_mask,
            probabilities=probabilities,
            binary_mask=binary_mask,
            metrics=metrics,
        )

    def save_prediction_outputs(
        self, prediction: PatchPrediction, output_dir: Path
    ) -> None:
        """Persist probability maps, metadata, and visualizations."""
        output_dir.mkdir(parents=True, exist_ok=True)

        np.save(
            output_dir / "probabilities.npy",
            prediction.probabilities.astype(np.float32),
        )
        np.save(
            output_dir / "prediction_mask.npy",
            prediction.binary_mask.astype(np.uint8),
        )
        np.save(
            output_dir / "truth_mask.npy",
            prediction.truth_mask.astype(np.uint8),
        )

        metadata = {
            "patch": prediction.patch_path.name,
            "source_image": prediction.source_image,
            "row": prediction.row,
            "col": prediction.col,
            "threshold": self.threshold,
            "rgb_bands": list(self.rgb_bands),
            "rgb_scale": list(self.rgb_scale),
            "metrics": prediction.metrics,
        }
        with open(output_dir / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)

        figure_path = output_dir / "preview.png"
        self._save_visualization(prediction, figure_path)

    def batch_predict(
        self,
        patch_paths: Iterable[Path],
        output_root: Path,
    ) -> List[PatchPrediction]:
        """Predict multiple patches and persist outputs.

        Args:
            patch_paths: Iterable of patch file paths.
            output_root: Root directory for results.

        Returns:
            List of PatchPrediction objects.
        """
        results: List[PatchPrediction] = []
        for patch_path in patch_paths:
            prediction = self.predict_patch(patch_path)
            relative_dir = (
                Path(prediction.source_image) / patch_path.stem
            )
            self.save_prediction_outputs(
                prediction, output_root / relative_dir
            )
            results.append(prediction)
        return results

    def _load_patch_arrays(
        self, patch_path: Path
    ) -> Tuple[np.ndarray, np.ndarray, str, int, int]:
        with np.load(patch_path) as data:
            image = data["image"]
            mask = data["mask"]
            source_image = str(data["source_image"])
            row = int(data["row"])
            col = int(data["col"])

        if image.shape[0] == self.n_channels:
            image = np.transpose(image, (1, 2, 0))
        elif image.shape[-1] < self.n_channels:
            raise ValueError(
                f"Patch {patch_path} has {image.shape[-1]} channels, "
                f"expected at least {self.n_channels}"
            )

        image = image[:, :, : self.n_channels]
        return image, mask, source_image, row, col

    def _load_rgb_from_raw(
        self, source_image: str, row: int, col: int
    ) -> np.ndarray:
        raw_path = self.raw_dir / f"{source_image}.tif"
        if not raw_path.exists():
            raise FileNotFoundError(raw_path)

        scale = [self.rgb_scale[0], self.rgb_scale[1], 0, 255]
        options = gdal.TranslateOptions(
            format="MEM",
            bandList=list(self.rgb_bands),
            srcWin=[col, row, self.patch_size, self.patch_size],
            outputType=gdal.GDT_Byte,
            scaleParams=[scale] * len(self.rgb_bands),
        )
        translated = gdal.Translate("", str(raw_path), options=options)
        if translated is None:
            raise RuntimeError(f"GDAL translate failed for {raw_path}")
        array = translated.ReadAsArray()
        translated = None
        rgb = np.transpose(array, (1, 2, 0)).astype(np.float32) / 255.0
        return rgb

    def _build_rgb_from_patch(self, patch_image: np.ndarray) -> np.ndarray:
        indices = [
            i - 1 for i in self.rgb_bands if 0 <= i - 1 < patch_image.shape[-1]
        ]
        if len(indices) < 3:
            indices = list(range(min(3, patch_image.shape[-1])))
        rgb = patch_image[:, :, indices[:3]].astype(np.float32)
        lo, hi = self.rgb_scale
        rgb = np.clip((rgb - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        return rgb

    def _compute_metrics(
        self, prediction_mask: np.ndarray, truth_mask: np.ndarray
    ) -> dict:
        pred = prediction_mask.astype(bool)
        truth = truth_mask.astype(bool)

        tp = int(np.logical_and(pred, truth).sum())
        fp = int(np.logical_and(pred, np.logical_not(truth)).sum())
        fn = int(np.logical_and(np.logical_not(pred), truth).sum())

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        denom = tp + fp + fn
        iou = tp / denom if denom > 0 else 0.0
        dice = (2 * tp) / (2 * tp + fp + fn) if denom > 0 else 0.0

        return {
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "precision": precision,
            "recall": recall,
            "iou": iou,
            "dice": dice,
            "predicted_pixels": int(pred.sum()),
            "truth_pixels": int(truth.sum()),
        }

    def _save_visualization(
        self, prediction: PatchPrediction, figure_path: Path
    ) -> None:
        rgb = prediction.rgb_image
        pred_mask = prediction.binary_mask
        truth_mask = prediction.truth_mask

        overlay_pred = self._overlay(rgb, pred_mask, color=(1.0, 0.0, 0.0), alpha=0.4)
        comparison = self._build_comparison_overlay(rgb, pred_mask, truth_mask)

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].imshow(rgb)
        axes[0].set_title("Sentinel-2 RGB")
        axes[1].imshow(overlay_pred)
        metrics = prediction.metrics
        axes[1].set_title(
            f"Prediction ≥ {self.threshold:.2f}\nIoU {metrics['iou']:.3f} | "
            f"P {metrics['precision']:.3f} | R {metrics['recall']:.3f}"
        )
        axes[2].imshow(comparison)
        axes[2].set_title("TP (green) / FP (orange) / FN (purple)")

        for ax in axes:
            ax.axis("off")

        fig.tight_layout()
        fig.subplots_adjust(top=0.88)
        fig.savefig(figure_path, dpi=200)
        plt.close(fig)

    def _overlay(
        self,
        rgb: np.ndarray,
        mask: np.ndarray,
        color: Tuple[float, float, float],
        alpha: float,
    ) -> np.ndarray:
        output = rgb.copy()
        mask_bool = mask.astype(bool)
        overlay_color = np.array(color, dtype=np.float32)
        output[mask_bool] = (
            (1 - alpha) * output[mask_bool] + alpha * overlay_color
        )
        return output

    def _build_comparison_overlay(
        self,
        rgb: np.ndarray,
        pred_mask: np.ndarray,
        truth_mask: np.ndarray,
    ) -> np.ndarray:
        output = rgb.copy()
        pred_bool = pred_mask.astype(bool)
        truth_bool = truth_mask.astype(bool)

        tp = np.logical_and(pred_bool, truth_bool)
        fp = np.logical_and(pred_bool, np.logical_not(truth_bool))
        fn = np.logical_and(np.logical_not(pred_bool), truth_bool)

        output = self._overlay(output, tp, color=(0.0, 0.8, 0.0), alpha=0.5)
        output = self._overlay(output, fp, color=(1.0, 0.5, 0.0), alpha=0.5)
        output = self._overlay(output, fn, color=(0.7, 0.2, 0.9), alpha=0.5)
        return output
