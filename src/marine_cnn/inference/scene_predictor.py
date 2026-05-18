"""Run whole-scene inference and create visualization artefacts."""

from __future__ import annotations

import ctypes
import json
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import matplotlib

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

from marine_cnn.preprocessing.io import load_mask as load_binary_mask
from marine_cnn.preprocessing.prepare_data import compute_ratio_bands

logger = logging.getLogger(__name__)
gdal.UseExceptions()


@dataclass
class ScenePrediction:
    """Container for a full-scene prediction."""

    scene_path: Path
    mask_path: Optional[Path]
    probability_map: np.ndarray
    binary_mask: np.ndarray
    rgb_image: np.ndarray
    false_rgb_image: np.ndarray
    metrics: Optional[dict]


class ScenePredictor:
    """Predict segmentation masks for whole Sentinel-2 scenes."""

    def __init__(
        self,
        model: Model,
        patch_size: int = 256,
        stride: int = 128,
        batch_size: int = 16,
        n_channels: int = 12,
        scale_factor: float = 10000.0,
        threshold: float = 0.5,
        rgb_bands: Sequence[int] = (4, 3, 2),
        rgb_scale: Tuple[float, float] = (0.0, 4000.0),
        bands: Optional[List[int]] = None,
        compute_ratios: bool = False,
        ratio_scale: float = 2000.0,
        false_rgb_bands: Sequence[int] = (8, 4, 3),
    ):
        self.model = model
        self.patch_size = patch_size
        self.stride = stride
        self.batch_size = max(1, int(batch_size))
        self.n_channels = n_channels
        self.scale_factor = scale_factor
        self.threshold = threshold
        self.rgb_bands = tuple(int(b) for b in rgb_bands)
        self.rgb_scale = rgb_scale
        self.bands = bands
        self.compute_ratios = compute_ratios
        self.ratio_scale = ratio_scale
        self.false_rgb_bands = tuple(int(b) for b in false_rgb_bands)

    def predict_scene(
        self,
        scene_path: Path,
        mask_path: Optional[Path] = None,
        output_dir: Optional[Path] = None,
    ) -> ScenePrediction:
        scene_path = Path(scene_path)
        if not scene_path.exists():
            raise FileNotFoundError(scene_path)

        dataset = gdal.Open(str(scene_path), gdal.GA_ReadOnly)
        if dataset is None:
            raise FileNotFoundError(scene_path)

        width = dataset.RasterXSize
        height = dataset.RasterYSize

        prob_sum = np.zeros((height, width), dtype=np.float32)
        coverage = np.zeros((height, width), dtype=np.float32)
        window_positions = list(self._window_positions(height, width))
        if not window_positions:
            raise RuntimeError(
                f"No prediction windows generated for scene {scene_path}"
            )

        for idx in range(0, len(window_positions), self.batch_size):
            batch_positions = window_positions[idx : idx + self.batch_size]
            batch_inputs: list[np.ndarray] = []

            for row, col in batch_positions:
                patch = dataset.ReadAsArray(col, row, self.patch_size, self.patch_size)
                if self.bands is not None:
                    # Select specific bands (convert 1-indexed to 0-indexed)
                    band_indices = [b - 1 for b in self.bands]
                    patch = patch[band_indices, :, :]
                else:
                    patch = patch[: self.n_channels, :, :]

                if self.compute_ratios:
                    patch = compute_ratio_bands(
                        patch.astype(np.float32),
                        bands=self.bands,
                        scale=self.ratio_scale,
                    )

                patch = np.transpose(patch, (1, 2, 0)).astype(np.float32)
                patch /= self.scale_factor
                batch_inputs.append(patch)

            batch_array = np.stack(batch_inputs, axis=0)
            batch_preds = self.model.predict(batch_array, verbose=0)[..., 0]

            for (row, col), preds in zip(batch_positions, batch_preds):
                prob_sum[row : row + self.patch_size, col : col + self.patch_size] += preds
                coverage[row : row + self.patch_size, col : col + self.patch_size] += 1.0

        dataset = None
        probability_map = np.divide(
            prob_sum,
            coverage,
            out=np.zeros_like(prob_sum),
            where=coverage > 0,
        )
        binary_mask = (probability_map >= self.threshold).astype(np.uint8)

        rgb = self._load_rgb(scene_path, self.rgb_bands)
        false_rgb = self._load_rgb(scene_path, self.false_rgb_bands)
        truth_mask = None
        metrics = None
        if mask_path and Path(mask_path).exists():
            truth_mask = load_binary_mask(mask_path)
            truth_mask = truth_mask.astype(bool)
            metrics = self._compute_metrics(binary_mask.astype(bool), truth_mask)

        prediction = ScenePrediction(
            scene_path=scene_path,
            mask_path=Path(mask_path) if mask_path else None,
            probability_map=probability_map,
            binary_mask=binary_mask,
            rgb_image=rgb,
            false_rgb_image=false_rgb,
            metrics=metrics,
        )

        if output_dir:
            self._save_outputs(prediction, output_dir, truth_mask)

        return prediction

    def _window_positions(self, height: int, width: int) -> Iterable[Tuple[int, int]]:
        def positions(length: int) -> list[int]:
            if length <= self.patch_size:
                return [0]
            coords = list(range(0, length - self.patch_size + 1, self.stride))
            last_start = length - self.patch_size
            if coords[-1] != last_start:
                coords.append(last_start)
            return coords

        for row in positions(height):
            for col in positions(width):
                yield row, col

    def _load_rgb(self, scene_path: Path, band_list: Sequence[int]) -> np.ndarray:
        scale = [self.rgb_scale[0], self.rgb_scale[1], 0, 255]
        options = gdal.TranslateOptions(
            format="MEM",
            bandList=list(band_list),
            outputType=gdal.GDT_Byte,
            scaleParams=[scale] * len(band_list),
        )
        translated = gdal.Translate("", str(scene_path), options=options)
        if translated is None:
            raise RuntimeError(f"GDAL translate failed for {scene_path}")
        array = translated.ReadAsArray()
        translated = None
        rgb = np.transpose(array, (1, 2, 0)).astype(np.float32) / 255.0
        return rgb

    def _compute_metrics(
        self, pred_mask: np.ndarray, truth_mask: np.ndarray
    ) -> dict:
        tp = int(np.logical_and(pred_mask, truth_mask).sum())
        fp = int(np.logical_and(pred_mask, np.logical_not(truth_mask)).sum())
        fn = int(np.logical_and(np.logical_not(pred_mask), truth_mask).sum())
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        denom = tp + fp + fn
        iou = tp / denom if denom else 0.0
        dice = (2 * tp) / (2 * tp + fp + fn) if denom else 0.0
        return {
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "precision": precision,
            "recall": recall,
            "iou": iou,
            "dice": dice,
        }

    def _save_outputs(
        self,
        prediction: ScenePrediction,
        output_dir: Path,
        truth_mask: Optional[np.ndarray],
    ) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)

        np.save(output_dir / "probabilities.npy", prediction.probability_map)
        np.save(output_dir / "prediction_mask.npy", prediction.binary_mask)

        if truth_mask is not None:
            np.save(output_dir / "truth_mask.npy", truth_mask.astype(np.uint8))

        metadata = {
            "scene": prediction.scene_path.name,
            "threshold": self.threshold,
            "patch_size": self.patch_size,
            "stride": self.stride,
            "rgb_bands": list(self.rgb_bands),
            "rgb_scale": list(self.rgb_scale),
            "metrics": prediction.metrics,
        }
        with open(output_dir / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)

        self._save_visualization(
            prediction.rgb_image,
            prediction.false_rgb_image,
            prediction.binary_mask,
            prediction.metrics,
            output_dir / "preview.png",
        )

        self._write_geotiff(
            prediction.scene_path,
            prediction.probability_map,
            output_dir / "probabilities.tif",
            gdal.GDT_Float32,
        )
        self._write_geotiff(
            prediction.scene_path,
            prediction.binary_mask.astype(np.uint8),
            output_dir / "prediction_mask.tif",
            gdal.GDT_Byte,
        )

    def _write_geotiff(
        self,
        reference_path: Path,
        array: np.ndarray,
        output_path: Path,
        gdal_type: int,
    ) -> None:
        dataset = gdal.Open(str(reference_path), gdal.GA_ReadOnly)
        if dataset is None:
            raise FileNotFoundError(reference_path)
        try:
            driver = gdal.GetDriverByName("GTiff")
            dst = driver.Create(
                str(output_path),
                dataset.RasterXSize,
                dataset.RasterYSize,
                1,
                gdal_type,
            )
            dst.SetGeoTransform(dataset.GetGeoTransform())
            dst.SetProjection(dataset.GetProjection())
            dst.GetRasterBand(1).WriteArray(array)
            dst.FlushCache()
            dst = None
        finally:
            dataset = None

    def _save_visualization(
        self,
        rgb: np.ndarray,
        false_rgb: np.ndarray,
        pred_mask: np.ndarray,
        metrics: Optional[dict],
        figure_path: Path,
    ) -> None:
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        axes[0].imshow(rgb)
        axes[0].set_title("True Color (B4-B3-B2)")

        axes[1].imshow(false_rgb)
        false_label = f"False Color (B{self.false_rgb_bands[0]}-B{self.false_rgb_bands[1]}-B{self.false_rgb_bands[2]})"
        axes[1].set_title(false_label)

        axes[2].imshow(pred_mask, cmap="gray", vmin=0, vmax=1)
        title = f"Predicted Mask (threshold={self.threshold:.2f})"
        if metrics:
            title += (
                f"\nIoU {metrics['iou']:.3f} | "
                f"P {metrics['precision']:.3f} | R {metrics['recall']:.3f}"
            )
        axes[2].set_title(title)

        for ax in axes:
            ax.axis("off")
        fig.tight_layout()
        fig.subplots_adjust(top=0.88)
        fig.savefig(figure_path, dpi=150)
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
        pred = pred_mask.astype(bool)
        truth = truth_mask.astype(bool)
        tp = np.logical_and(pred, truth)
        fp = np.logical_and(pred, np.logical_not(truth))
        fn = np.logical_and(np.logical_not(pred), truth)
        output = self._overlay(output, tp, (0.0, 0.8, 0.0), 0.5)
        output = self._overlay(output, fp, (1.0, 0.5, 0.0), 0.5)
        output = self._overlay(output, fn, (0.7, 0.2, 0.9), 0.5)
        return output
