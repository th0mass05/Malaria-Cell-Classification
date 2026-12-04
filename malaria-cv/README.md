# Malaria cell classification: COMP3204 CW2

This project compares hand-crafted computer vision features with deep features for detecting malaria parasites in thin blood smear cells. It uses the NIH "Cell Images for Detecting Malaria" dataset: 27,558 segmented red blood cells, 13,779 Parasitized and 13,779 Uninfected.

- **System A (classical):** segmentation, then hand-crafted features (colour moments, DoG blobs, region properties and shape descriptors), then an SVM or kNN classifier. A dense-SIFT bag of visual words is evaluated as an alternative and as an addition.
- **System B (CNN):** not written yet (`src/cnn.py` is a stub).

Every system is evaluated with the same **patient-level 5-fold cross-validation**, so no patient's cells appear in both the training and test folds.

## Current results (System A)

These are means over the 5 patient-level folds, with Parasitized as the positive class.

| Classifier | Features (dims) | Accuracy | Recall | ROC-AUC |
|---|---|---|---|---|
| SVM (tuned) | colour moments + DoG + region + shape (52) | 95.7 ± 1.7 | 94.4 | 0.986 |
| kNN (tuned) | colour moments + DoG + region + shape (52) | 95.0 ± 1.5 | 95.1 | 0.976 |
| SVM | colour histogram + moments (530) | 93.2 ± 1.4 | 92.0 | 0.978 |
| SVM | SIFT BoVW, K = 500 | 89.4 ± 2.1 | 87.2 | 0.961 |

The raw per-fold numbers are in `results/main.csv`, and the feature ablation is in `results/ablation.csv`.

## Setup

You need Python 3.11 or newer (the project has been run with 3.13).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

For a GPU build of PyTorch, install it from [pytorch.org](https://pytorch.org) before running the line above.

### Getting the data

1. Create a Kaggle API token (Kaggle → Settings → *Create New Token*) and save it to `~/.kaggle/kaggle.json`.
2. Run `bash scripts/download_data.sh`.

The images should end up in `data/cell_images/{Parasitized,Uninfected}/`. The Kaggle zip also contains a duplicate `data/cell_images/cell_images/` folder. Ignore it: all code reads image paths from `splits.csv`, so it is never used.

## Running System A

Run everything from this folder (`malaria-cv/`) as modules, using `python -m src.<name>`.

```bash
python -m src.make_splits      # only if splits.csv is missing. It is committed, so don't regenerate it
python -m src.build_features   # extracts every feature group and caches it to cache/features/*.npy
python -m src.svm              # SVM on the 52-dim best set
python -m src.knn              # kNN on the same features
python -m src.ablation         # single-group and leave-one-out ablation
python -m src.bovw_svm         # SIFT BoVW, alone or combined with the 52-dim features
python -m src.image_stats      # image size statistics, written to results/image_size_stats.csv
```

Some behaviour is controlled by flags at the top of each script, not by command-line arguments:

| File | Flag | Effect |
|---|---|---|
| `build_features.py` | `OVERWRITE` | rebuilds feature caches that already exist |
| `build_features.py` | `BUILD_SIFT` | also builds the dense-SIFT cache needed by `bovw_svm.py` (large) |
| `build_features.py` | `TEST_LIMIT` | runs on a small balanced subset while developing |
| `svm.py`, `knn.py` | `GRID_SEARCH` | tunes hyper-parameters on inner patient-grouped folds |
| `svm.py` | `ABLATION` | runs the extra leave-one-out rows instead of the main model |
| `bovw_svm.py` | `VOCAB_SIZES`, `GROUPS` | vocabulary sizes to try, and which cached groups to append |

Results are **appended** to `results/<experiment>.csv`, one row per fold. Re-running a system adds duplicate rows, so remove the old ones first if you need a clean table.

## Pipeline

1. **Load:** each image is converted from BGR to RGB and resized to 128 × 128 (`IMG_SIZE` in `config.py`).
2. **Cell mask:** the greyscale image is thresholded at > 10 and holes are filled (`colours.cell_mask`).
3. **Parasite mask:** a darkness image is computed inside the cell mask, after shrinking it by 3 px to drop the dark rim. It is thresholded at the larger of the Otsu threshold and *median + 0.12*. A 3 × 3 morphological opening removes noise, then connected regions under 6 px are discarded (`region.parasite_mask`).
4. **Features:**

| Group | Module | Dims | Contents |
|---|---|---|---|
| `colour` | `colours.py` | 530 | 8×8×8 HSV histogram (512) + colour moments (18) |
| `colour_moments` | `colours.py` | 18 | mean, std and skew of the R, G, B, H, S and V channels |
| `dog` | `interest_points.py` | 4 | DoG blob count, mean radius, max radius and peak darkness (σ from 1.5 to 8) |
| `region` | `region.py` | 7 | region count, stained-area ratio, largest-region ratio and area, darkness mean and std, mean saturation |
| `shape` | `shape.py` | 23 | largest stained region: 7 log Hu moments, circularity, eccentricity, solidity. Cell outline: 10 Fourier descriptors, circularity, eccentricity, solidity |
| BoVW | `interest_points.py` | K | dense SIFT on a 16 × 16 grid, with a k-means vocabulary learned on training folds only |

5. **Classify:** features are standardised, then classified with an RBF SVM (C ∈ {1, 10}, γ ∈ {scale, 0.01}) or kNN (k ∈ {3, 5, 11, 21}). Grid search uses 3 inner patient-grouped folds.

## Project layout

```
malaria-cv/
├── splits.csv            # filename, label, patient_id, fold (shared by every system)
├── src/
│   ├── config.py         # paths, classes, seed, number of folds, image size
│   ├── data.py           # load_splits, fold_indices, load_image
│   ├── make_splits.py    # builds splits.csv with StratifiedGroupKFold by patient
│   ├── evaluate.py       # metrics and results CSV writer (use this for every system)
│   ├── run_cv.py         # shared 5-fold loop
│   ├── classical.py      # combine_features, tune (grid search)
│   ├── build_features.py # caches every feature group
│   ├── svm.py, knn.py, bovw_svm.py, ablation.py
│   ├── image_stats.py    # dataset size statistics
│   ├── features/         # one module per feature group, each exposing extract(img, mask=None)
│   └── cnn.py, corrupt.py, segment.py, preprocess.py   # stubs (not written yet)
├── scripts/download_data.sh
├── results/              # per-fold CSVs
└── cache/, data/         # git-ignored
```

**Note on segmentation:** `segment.py` is empty, so the parasite mask comes from the fallback in `features/region.py` (`P1_DONE = False`). If `segment.py` is implemented and that flag is turned on, the cached features must be rebuilt and every System A result will change.
