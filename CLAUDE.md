# Marine CNN Project Context

## Overview
CNN-based segmentation model for marine/submarine volcano detection from satellite imagery (GeoTIFF). Uses TensorFlow/Keras for deep learning and DVC for data versioning with Google Drive backend.

## Project Structure
```
marine_cnn/
├── src/marine_cnn/           # Main package
│   ├── config.py             # YAML config loading with dataclasses
│   ├── preprocessing/        # Data preparation pipeline
│   │   ├── prepare_data.py   # Main orchestration (split_by_image, prepare_dataset)
│   │   ├── patcher.py        # Patch extraction (Patch class, extract_patches, save/load)
│   │   └── io.py             # GeoTIFF I/O (load_geotiff, load_mask, find_image_mask_pairs)
│   ├── models/               # Model architectures
│   │   ├── __init__.py       # Exports get_model, create_model
│   │   └── unet.py           # U-Net with pretrained encoder support
│   ├── training/             # Training pipeline (TensorFlow/Keras)
│   │   ├── __init__.py       # Exports Trainer, MarineDataGenerator
│   │   ├── trainer.py        # Trainer class with Dice+Focal loss
│   │   ├── data_generator.py # Keras Sequence for batch loading
│   │   └── callbacks.py      # Checkpointing, early stopping, plotting
│   ├── data/                 # Data utilities
│   │   ├── dataset.py        # MarineDataset (PyTorch, for reference)
│   │   └── transforms.py     # Augmentations (flip, rotate90, normalize)
│   └── utils/
│       └── stats.py          # Channel-wise mean/std computation
├── scripts/                  # CLI entry points
│   ├── train.py              # Training script: python scripts/train.py --config configs/train.yaml
│   ├── sync_data.py          # Sync data from Google Drive
│   ├── prepare_data.py       # Run preprocessing
│   ├── compute_stats.py      # Compute normalization stats
│   ├── visualize_patches.py  # Visualize training patches
│   └── slurm/                # SLURM job scripts
│       ├── train_gpu.sh      # GPU training job
│       ├── submit_train.sh   # Convenience submission script
│       └── test_gpu.sh       # Quick GPU test (verify setup)
├── configs/
│   ├── default.yaml          # Default preprocessing configuration
│   ├── train.yaml            # Training hyperparameters
│   └── sync.yaml             # Google Drive sync folder mappings
├── outputs/                  # Training outputs (checkpoints, logs, plots)
└── data/                     # Datasets (DVC-tracked)
    ├── raw/                  # Input GeoTIFFs (image.tif + image_mask.tif pairs)
    ├── processed/            # Output patches (.npz files)
    │   ├── train/            # 2106 patches
    │   ├── val/              # 356 patches
    │   └── test/             # 195 patches
    └── stats.npz             # Normalization statistics
```

## Development Status

### Completed
- [x] **Project infrastructure**
  - YAML-based configuration system with validation
  - DVC integration for data versioning
  - Modular package structure
  - Google Drive sync via rclone (sync_data.py)

- [x] **Data preprocessing pipeline**
  - GeoTIFF loading with rasterio (configurable band selection)
  - Image-mask pair discovery (expects `image.tif` + `image_mask.tif`)
  - Patch extraction with configurable size (256px), stride (230px), overlap
  - Train/val/test splitting by source image (70/15/15) to prevent data leakage
  - Minimum mask ratio filtering for patch quality control
  - Patches saved as compressed .npz files

- [x] **PyTorch Dataset**
  - `MarineDataset` class loads .npz patches
  - Automatic normalization using computed statistics
  - Class weight computation for handling imbalanced data

- [x] **Data augmentation transforms**
  - Horizontal flip (p=0.5)
  - Vertical flip (p=0.5)
  - Random 90° rotation (p=0.5)
  - Channel-wise normalization
  - Separate train/val transform pipelines

- [x] **Normalization statistics**
  - Per-channel mean/std computed from training data
  - Automatically computed during preprocessing
  - Standalone script for recomputation

- [x] **Model architecture (U-Net)**
  - U-Net with ResNet18 encoder via segmentation_models library
  - 14.4M parameters, supports multiple backbones
  - **Pretrained weight transfer**: ImageNet weights adapted for 12-channel input
  - First conv layer expanded from 3→12 channels, remaining layers copied directly

- [x] **Training pipeline (TensorFlow/Keras)**
  - Trainer class with Dice + Focal loss (handles class imbalance)
  - Adam optimizer with early stopping (patience=100)
  - Metrics: Precision, Recall, IoU Score
  - Data augmentation: flips, rotations, brightness/contrast
  - Model checkpointing (best + final)
  - Training history plots (loss, precision, recall, IoU)
  - CSV logging for all metrics

- [x] **SLURM GPU job submission**
  - Configured for JASMIN orchid partition (A100 GPUs)
  - Scripts: train_gpu.sh, submit_train.sh, test_gpu.sh
  - Automatic output directory management

### Not Yet Implemented
- [ ] Inference/prediction pipeline
- [ ] Test set evaluation
- [ ] Hyperparameter tuning

## Key Technical Details

### Data Format
- **Input**: Sentinel-2 L2A GeoTIFF images from GEE
  - Naming: `*_all_bands.tif` (13 bands: B1-B12 + SCL)
  - Using 12 spectral bands (excluding SCL scene classification)
- **Masks**: Binary PNG masks from GEE
  - Naming: `*_RGB_mask.png`
- **Patches**: 256x256 pixels, stored as .npz with keys: `image`, `mask`, `source_image`, `row`, `col`

### Configuration (configs/default.yaml)
```yaml
data:
  bands: [1,2,3,4,5,6,7,8,9,10,11,12]  # 12 spectral bands (skip SCL)
preprocessing:
  patch_size: 256
  stride: 230       # 26px overlap
  min_mask_ratio: 0.0
split:
  train: 0.7, val: 0.15, test: 0.15
  by_image: true    # Prevents data leakage
```

### Key Design Decisions
- **Split by image**: Patches from same source image stay in same split (no data leakage)
- **Overlapping patches**: stride < patch_size allows more training samples
- **12-band input**: Sentinel-2 bands excluding 60m resolution band 11
- **Inverse frequency weighting**: Available via `dataset.get_class_weights()` for imbalanced data

## Workflow

### Stage 1: Data Preparation (CURRENT)
```bash
# Step 1: Pull raw data from Google Drive
python scripts/sync_data.py pull --only raw

# Step 2: Preprocess into patches
python scripts/prepare_data.py --config configs/default.yaml -v

# Step 3: Verify patches visually
python scripts/visualize_patches.py --positive-only --overlay --save data/processed/preview.png

# Step 4: Push processed data to Google Drive
python scripts/sync_data.py push --only processed
```

### Stage 2: Model Training (GPU via SLURM)
```bash
# Step 1: Pull latest processed data (if on different machine)
python scripts/sync_data.py pull --only processed

# Step 2: (Optional) Test GPU setup
sbatch scripts/slurm/test_gpu.sh

# Step 3: Submit training job
sbatch scripts/slurm/train_gpu.sh
# Or with custom experiment name:
./scripts/slurm/submit_train.sh my_experiment configs/train.yaml

# Step 4: Monitor training
squeue -u $USER                              # Check job status
tail -f outputs/my_experiment/slurm_*.out    # Watch output

# Step 5: Push trained model to Google Drive
python scripts/sync_data.py push --only models
```

### Local Training (CPU/single GPU)
```bash
python scripts/train.py --config configs/train.yaml -o outputs/local_test -v
```

### Stage 3: Inference/Prediction (TODO)
```bash
# Step 1: Pull prediction data from Google Drive
python scripts/sync_data.py pull --only predict

# Step 2: Run inference
python scripts/predict.py --model models/best.pt --input data/predict

# Step 3: Push results to Google Drive
python scripts/sync_data.py push --only results
```

## Quick Reference

| Task | Command |
|------|---------|
| Pull raw data | `python scripts/sync_data.py pull --only raw` |
| Preprocess | `python scripts/prepare_data.py -v` |
| Visualize patches | `python scripts/visualize_patches.py --positive-only --overlay --save out.png` |
| Push processed | `python scripts/sync_data.py push --only processed` |
| List sync folders | `python scripts/sync_data.py --list` |
| Recompute stats | `python scripts/compute_stats.py` |
| **Training** | |
| Test GPU setup | `sbatch scripts/slurm/test_gpu.sh` |
| Submit training | `sbatch scripts/slurm/train_gpu.sh` |
| Submit with name | `./scripts/slurm/submit_train.sh exp01 configs/train.yaml` |
| Train locally | `python scripts/train.py --config configs/train.yaml -v` |
| Check job status | `squeue -u $USER` |
| Watch output | `tail -f outputs/<exp>/slurm_*.out` |
| Cancel job | `scancel <jobid>` |

## Development Log

### 2026-02-02
- Initial CLAUDE.md created with full project documentation
- Data preprocessing pipeline fully implemented and documented
- Added Google Drive sync script (sync_data.py) with configurable folder mappings
- GEE exports folder: `google:marine_cnn/training_data` -> `data/raw/`
- Updated io.py to handle GEE naming convention (*_all_bands.tif + *_RGB_mask.png)
- Added PNG mask support via PIL
- Fixed band config: using bands 1-12 (spectral), excluding band 13 (SCL)
- Added visualize_patches.py for patch verification (side-by-side and overlay modes)
- Added bidirectional sync: pull (GDrive->local) and push (local->GDrive)
- Push folders configured: processed, models, results -> google:marine_cnn/

### 2026-02-04
- Fixed train.py: converted from PyTorch to TensorFlow/Keras to match trainer/model
- Implemented pretrained weight transfer for multi-channel input (ImageNet → 12 bands)
  - First conv layer expanded from (7,7,3,64) to (7,7,12,64)
  - Extra channels initialized with mean of RGB weights
  - All other encoder layers copied directly
- Created SLURM job scripts for GPU training on JASMIN orchid partition
  - train_gpu.sh: Main training job (A100 GPU, 24h, 32GB)
  - submit_train.sh: Convenience wrapper for custom experiments
  - test_gpu.sh: Quick GPU verification test
- Updated project structure and documentation

---
*Update this file as the project evolves to maintain continuity across sessions.*
