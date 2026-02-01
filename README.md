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
