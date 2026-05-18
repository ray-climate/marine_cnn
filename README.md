# Marine CNN

A CNN-based project for marine image analysis.

## Project Structure

```
marine_cnn/
├── data/           # Datasets (tracked with DVC)
│   ├── train/
│   │   ├── images/
│   │   └── masks/
│   ├── val/
│   └── predict/
├── src/            # Source code
└── models/         # Trained models
```

## Setup

```bash
# Clone repository
git clone https://github.com/ray-climate/marine_cnn.git
cd marine_cnn

# Install DVC and pull data
pip install "dvc[gdrive]"
dvc pull
```

## Data Management

This project uses [DVC](https://dvc.org/) with Google Drive for data versioning.

```bash
# Add new training data
dvc add data/train/
git add data/train.dvc
git commit -m "Add training data"
dvc push

# Pull data on new machine
dvc pull
```

## Prediction & Visualization

After training an experiment you can render Sentinel-2 RGB previews with predicted masks using:

```bash
python scripts/predict.py \
  --config experiments/exp_C_loss_overlap/config.yaml \
  --checkpoint experiments/exp_C_loss_overlap/checkpoints/best.h5 \
  --split val \
  --num-samples 12 \
  --min-positive-pixels 200 \
  --rgb-bands 4 3 2 \
  --rgb-scale 0 4000
```

The script finds positive patches in `data/processed/<split>`, runs inference, and saves artefacts under
`outputs/predictions/<run>/<split>/source_image/patch_xxx/`. Each folder contains:

- `preview.png`: Sentinel-2 RGB, prediction overlay, and TP/FP/FN comparison.
- `probabilities.npy`, `prediction_mask.npy`, `truth_mask.npy`: raw arrays for further analysis.
- `metadata.json`: Patch coordinates and scalar metrics.
- `summary.csv` (per run) consolidates IoU/precision/recall for quick review.

> **Note:** The predictor relies on GDAL (`osgeo`) for Sentinel-2 RGB rendering. Install it via your package
> manager or `conda install gdal` if it's not already available in your environment.

To upscale the same workflow to whole Sentinel-2 scenes (geo-referenced masks + RGB overlays), run:

```bash
python scripts/predict_scene.py \
  --config experiments/exp_C_loss_overlap/config.yaml \
  --checkpoint experiments/exp_C_loss_overlap/checkpoints/best.h5 \
  --scenes s2_l1c_2022-07-09_-8.9921N_157.9961E_all_bands \
  --stride 128 \
  --rgb-bands 4 3 2 \
  --rgb-scale 0 4000
```

Outputs land in `outputs/predictions_full/<experiment>/<scene>/` and include `probabilities.tif`,
`prediction_mask.tif`, NumPy arrays, metadata, and a scene-wide `preview.png`. If a reference mask
`*_RGB.png` exists beside the GeoTIFF it is loaded automatically to compute whole-image precision/recall.
Customize the visualization bands and scaling with `--rgb-bands` and `--rgb-scale` to match your preferred
Sentinel‑2 composite (e.g., SWIR false colour or alternative reflectance ranges).

## Sentinel-2 Scene Fetching

To collect new Sentinel-2 L1C mosaics for prediction campaigns, submit Google Earth Engine exports using:

```bash
python scripts/fetch_sentinel_l1c.py \
  --center-lat -19.18 \
  --center-lon -174.87 \
  --width-km 50 \
  --start-date 2018-12-01 \
  --end-date 2024-12-31 \
  --gdrive-folder GEE_Epi-B_Exports
```

The script mosaics each day in the requested date range over a 50×50 km AOI centered on the given coordinates,
exports `_all_bands.tif` and `_RGB.tif` files to Google Drive, and defaults to the high-volume Earth Engine
endpoint. Additional flags let you change the collection ID, spectral bands, pixel scale, or add cloud filters;
run `python scripts/fetch_sentinel_l1c.py --help` for the complete CLI. To fetch a single day, add
`--date YYYY-MM-DD` (e.g., `--date 2019-01-05`) which overrides the broader date range.

## Reference Imagery for Annotation

When reviewing or re-annotating the training set, you can automatically produce two helper GeoTIFFs per
`*_all_bands.tif` scene:

```bash
python scripts/generate_reference_imagery.py \
  --raw-dir data/raw \
  --output-dir data/reference_imagery \
  --rgb-scale 0 4000 \
  --false-scale 0 5 \
  --sync-remote google:marine_cnn/reference_imagery
```

Each scene-specific folder contains:

- `reference_rgb.tif`: Sentinel-2 RGB composite (bands 4/3/2) for visual context.
- `false_rgb.tif`: Ratio-based composite (NIR/green, NIR/red, green/blue) scaled into 8-bit so files stay lightweight for cloud tools; adjust `--false-scale` if you need a wider range.

Use GIS tools to display the true-colour image as a locator and annotate directly on the false-colour file.

Adding `--sync-remote <rclone target>` flattens every scene into a single folder (filenames include the
scene name) and mirrors it to Google Drive via `rclone`. Provide your own remote path, and include
`--dry-run` first if you want to preview the sync operation. The script relies on GDAL for realistic RGB
rendering; adjust `--rgb-scale` to match your preferred reflectance range (default 0–4000) and `--false-scale`
to re-map the ratio composites (default 0–5, values beyond the range are saturated).
