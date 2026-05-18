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
│   │   ├── __init__.py       # Exports Trainer, Experiment, MarineDataGenerator
│   │   ├── trainer.py        # Trainer class with Dice+Focal loss, LR scheduling
│   │   ├── data_generator.py # Keras Sequence with configurable augmentation
│   │   ├── callbacks.py      # Checkpointing, early stopping, plotting
│   │   └── experiment.py     # Experiment tracking and registry
│   └── utils/
│       └── stats.py          # Channel-wise mean/std computation
│
├── scripts/                  # CLI entry points
│   ├── train.py              # Training with experiment tracking
│   ├── sync_data.py          # Sync data from Google Drive
│   ├── prepare_data.py       # Run preprocessing
│   ├── compute_stats.py      # Compute normalization stats
│   ├── visualize_patches.py  # Visualize training patches
│   └── slurm/                # SLURM job scripts
│       ├── train_gpu.sh      # GPU training job (experiment-aware)
│       └── submit_grid.sh    # Helper to launch 8-run grid + log runs
│
├── configs/
│   ├── base/                 # Base configuration files
│   │   ├── preprocessing.yaml
│   │   ├── model.yaml
│   │   └── training.yaml
│   ├── experiments/          # Self-contained experiment configs
│   │   ├── exp_001_baseline.yaml
│   │   ├── exp_002_improved.yaml
│   │   ├── exp_A_lr_sweep.yaml
│   │   ├── exp_B_plateau.yaml
│   │   ├── exp_C_loss_overlap.yaml
│   │   ├── exp_D_loss_balanced.yaml
│   │   ├── exp_E_freeze_encoder.yaml
│   │   ├── exp_F_resnet34.yaml
│   │   ├── exp_G_efficientnetb3.yaml
│   │   └── exp_H_strong_aug.yaml
│   ├── default.yaml          # Legacy preprocessing config
│   ├── train.yaml            # Legacy training config
│   └── sync.yaml             # Google Drive sync mappings
│
├── experiments/              # Experiment outputs (structured)
│   ├── README.md             # Grid overview + launch checklist
│   ├── runs.csv              # sbatch submission log
│   ├── registry.csv          # Summary of all experiments
│   └── <exp_name>/
│       ├── config.yaml       # Frozen config copy
│       ├── checkpoints/      # Model checkpoints (best.h5, final.h5)
│       ├── logs/             # Training logs (metrics.csv)
│       ├── plots/            # Training visualizations
│       └── summary.json      # Final metrics
│
├── tests/                    # Test suite
│   ├── conftest.py           # Pytest fixtures
│   ├── test_config.py
│   ├── test_patcher.py
│   ├── test_data_generator.py
│   ├── test_experiment.py
│   ├── test_callbacks.py
│   ├── test_model.py
│   ├── test_trainer.py
│   └── test_io.py
│
├── outputs/                  # Legacy training outputs
└── data/                     # Datasets (DVC-tracked)
    ├── raw/
    ├── processed/
    │   ├── train/
    │   ├── val/
    │   └── test/
    └── stats.npz
```

## Development Status

### Completed
- [x] **Project infrastructure**
  - YAML-based configuration system with validation
  - DVC integration for data versioning
  - Modular package structure
  - Google Drive sync via rclone (sync_data.py)
  - **Experiment tracking system** (v2.0)

- [x] **Data preprocessing pipeline**
  - GeoTIFF loading with rasterio (configurable band selection)
  - Image-mask pair discovery (expects `image.tif` + `image_mask.tif`)
  - Patch extraction with configurable size (256px), stride (230px), overlap
  - Train/val/test splitting by source image (70/15/15) to prevent data leakage
  - Patches saved as compressed .npz files

- [x] **Model architecture (U-Net)**
  - U-Net with ResNet18 encoder via segmentation_models library
  - 14.4M parameters, supports multiple backbones
  - Pretrained weight transfer: ImageNet weights adapted for 12-channel input

- [x] **Training pipeline (TensorFlow/Keras)**
  - Trainer class with Dice + Focal loss (configurable weights)
  - AdamW optimizer with weight decay
  - Learning rate warmup and ReduceLROnPlateau
  - Configurable augmentation (rotation, brightness, contrast)
  - Model checkpointing (best, latest, periodic)
  - Training history plots and CSV logging

- [x] **Experiment tracking (v2.0)**
  - Structured experiment directories
  - Config freezing for reproducibility
  - Experiment registry (CSV summary)
  - Summary JSON with metrics and timing

- [x] **Test suite**
  - Comprehensive pytest tests for all modules
  - Fixtures for sample data generation
  - Slow test markers for integration tests

### Not Yet Implemented
- [ ] Inference/prediction pipeline
- [ ] Test set evaluation
- [ ] Hyperparameter tuning

## Key Technical Details

### Configuration
The project uses dataclass-based configuration with YAML files. Key config sections:

- **data**: Paths and band selection
- **preprocessing**: Patch size, stride, min_mask_ratio
- **split**: Train/val/test ratios
- **model**: Architecture, encoder, pretrained
- **train**: Epochs, batch_size, LR, weight_decay, warmup, patience
- **loss**: dice_weight, focal_weight
- **augmentation**: flip, rotation, brightness parameters
- **callbacks**: Monitor metric and mode

### Experiment Tracking
New experiment-based training creates structured output:
```bash
python scripts/train.py -e exp_001_baseline --config configs/experiments/exp_001_baseline.yaml
```

Creates:
- `experiments/exp_001_baseline/config.yaml` - Frozen config
- `experiments/exp_001_baseline/checkpoints/` - Model files
- `experiments/exp_001_baseline/logs/metrics.csv` - Training log
- `experiments/exp_001_baseline/plots/history.png` - Training curves
- `experiments/exp_001_baseline/summary.json` - Final metrics
- `experiments/registry.csv` - Updated with new experiment

## Workflow

### Stage 1: Data Preparation
```bash
python scripts/sync_data.py pull --only raw
python scripts/prepare_data.py --config configs/default.yaml -v
python scripts/visualize_patches.py --positive-only --save preview.png
python scripts/sync_data.py push --only processed
```

### Stage 2: Model Training

**With experiment tracking (recommended):**
```bash
python scripts/train.py \
    -e exp_001_baseline \
    --config configs/experiments/exp_001_baseline.yaml \
    -v
```

**Legacy mode:**
```bash
python scripts/train.py --config configs/train.yaml -o outputs/local_test -v
```

**SLURM submission (single run):**
```bash
# Pass EXP_ID/CONFIG_PATH so outputs land under experiments/<exp_id>/
sbatch --export=ALL,EXP_ID=exp_test,CONFIG_PATH=configs/experiments/exp_001_baseline.yaml,EXTRA_ARGS=-v \
    scripts/slurm/train_gpu.sh
```

**8-run nightly grid (recommended):**
```bash
chmod +x scripts/slurm/submit_grid.sh                # one-time
DRY_RUN=1 ./scripts/slurm/submit_grid.sh             # preview sbatch calls
./scripts/slurm/submit_grid.sh                       # submit + log to experiments/runs.csv
```

### Running Tests
```bash
# Install test dependencies
pip install pytest pytest-cov

# Run all tests (excluding slow)
PYTHONPATH=src pytest tests/ -v -m "not slow"

# Run with coverage
PYTHONPATH=src pytest tests/ --cov=src/marine_cnn --cov-report=html

# Run specific test file
PYTHONPATH=src pytest tests/test_config.py -v
```

## Quick Reference

| Task | Command |
|------|---------|
| Pull raw data | `python scripts/sync_data.py pull --only raw` |
| Preprocess | `python scripts/prepare_data.py -v` |
| Visualize patches | `python scripts/visualize_patches.py --positive-only --save out.png` |
| **Training (new)** | `python scripts/train.py -e exp_name --config configs/experiments/exp_001_baseline.yaml` |
| Train (legacy) | `python scripts/train.py --config configs/train.yaml -v` |
| Submit SLURM grid | `./scripts/slurm/submit_grid.sh` (uses configs/experiments/exp_*) |
| List experiments | `ls experiments/` |
| View registry | `cat experiments/registry.csv` |
| Run tests | `PYTHONPATH=src pytest tests/ -v -m "not slow"` |

## Development Log

### 2026-02-02
- Initial CLAUDE.md created with full project documentation
- Data preprocessing pipeline fully implemented and documented
- Added Google Drive sync script (sync_data.py)

### 2026-02-04
- Implemented pretrained weight transfer for multi-channel input (ImageNet → 12 bands)
- Created SLURM job scripts for GPU training on JASMIN orchid partition

### 2026-02-05 (v2.0 Restructuring)
- **Removed unused PyTorch code** (src/marine_cnn/data/)
- **Added experiment tracking module** (experiment.py)
  - Structured experiment directories
  - Config freezing for reproducibility
  - Experiment registry CSV
- **Updated train.py** with -e/--experiment flag
- **Implemented unused config fields**
  - weight_decay → AdamW optimizer
  - warmup_epochs → LR warmup scheduler
  - min_lr → ReduceLROnPlateau callback
  - checkpoint_every → periodic checkpointing
- **Made hardcoded values configurable**
  - Loss weights (dice_weight, focal_weight)
  - Augmentation parameters (rotation_limit, brightness_limit, etc.)
- **Added comprehensive test suite**
  - test_config.py, test_patcher.py, test_data_generator.py
  - test_experiment.py, test_callbacks.py, test_model.py
  - test_trainer.py, test_io.py
- **Reorganized config files**
  - configs/base/ - Base configurations
  - configs/experiments/ - Self-contained experiment configs
- Created v1.0-baseline git tag before restructuring

### 2026-02-05 (Training Improvements)
- **Cosine annealing LR schedule** (`lr_schedule: "cosine"` in TrainConfig)
  - Unified warmup + cosine decay in single callback
  - Falls back to plateau mode (`lr_schedule: "plateau"`) for original behavior
- **Encoder freezing** (`freeze_encoder_epochs` in TrainConfig)
  - Freezes all encoder layers for first N epochs, then unfreezes and recompiles
  - Uses layer name heuristic (non-decoder layers = encoder)
  - `freeze_encoder()` / `unfreeze_encoder()` utilities in models/unet.py
- **Enhanced augmentation** (new AugmentationConfig fields)
  - `gaussian_noise`, `elastic_transform`, `channel_shuffle` toggles
  - Configurable noise variance and elastic transform probability
- **Class-balanced sampling** (`balance_classes` in AugmentationConfig)
  - Oversamples minority class (positive/negative) per epoch
  - Scans .npz files on init to classify patches
- **New experiment config**: `configs/experiments/exp_002_improved.yaml`
  - LR 0.0001, cosine schedule, 200 epochs, encoder freeze 10 epochs
  - Dice weight 2.0, Gaussian noise + elastic transform, balanced sampling
- **Fixed pre-existing test bug**: validation tests now wrap `load_config()` in `pytest.raises`

### 2026-02-06 (Grid launch automation)
- `scripts/slurm/train_gpu.sh` now accepts `EXP_ID`/`CONFIG_PATH` env vars, writes to `slurm_logs/%x_%j.*`, and prints run metadata banners.
- Added `scripts/slurm/submit_grid.sh` to submit the curated 8-run experiment grid, log each `sbatch` call, and append rows to `experiments/runs.csv`.
- Created eight new configs (`exp_A_lr_sweep` … `exp_H_strong_aug`) covering LR schedule, loss mix, encoder/backbone, freezing, and heavy augmentation variants.
- Added `experiments/README.md` (grid overview + instructions) and initialized `experiments/runs.csv` header for consistent tracking.

---
*Update this file as the project evolves to maintain continuity across sessions.*
