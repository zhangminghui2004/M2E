# M2E Utilities

This repository contains the optical-flow feature extraction, SVM evaluation, and result-visualization code used in the M2E experiments. The current code computes TV-L1 optical flow between an onset frame and a high-motion frame, extracts facial landmark and region-level motion features, evaluates three-class micro-expression recognition with leave-one-subject-out (LOSO) SVMs, and creates publication-ready figures.

## Pipeline

The repository implements the following stages:

1. **Optical-flow and facial motion extraction** (`optical_fow_compensation/`) — finds paired `*_first.jpg` and `*_high.jpg` images, computes TV-L1 dense optical flow, detects 468 facial landmarks with MediaPipe Face Mesh, and extracts landmark-level and facial-region motion features.
2. **LOSO SVM evaluation** (`svm_based/`) — treats every CSV in an input directory as an independent dataset, infers subject IDs from `sample_path`, and evaluates a class-balanced SVM using leave-one-subject-out validation.
3. **Result visualization** (`figure/`) — generates a cross-dataset UF1/UAR bar chart and row-normalized confusion-matrix comparisons for anchor-based and MEFlowNet-based results.

## Repository Structure

| Path | Description |
|---|---|
| `optical_fow_compensation/openflow_pluplus-two picture.py` | Computes TV-L1 optical flow for onset/high-motion frame pairs; saves a color-coded flow image and compressed UV arrays; extracts 468-point landmark flow features and 12 region-level motion features. |
| `svm_based/svm.py` | Runs an independent three-class LOSO SVM experiment for every CSV in a directory and exports fold-level, dataset-level, and merged metrics. |
| `figure/cross_dataset_mmew.py` | Plots the hard-coded MMEW-only and shared-training-pool UF1/UAR results as PDF and PNG. |
| `figure/confusion.py` | Reads LOSO prediction files, validates that the compared methods use identical samples, and plots six row-normalized confusion matrices. |
| `requirements.txt` | Lists the direct Python dependencies and the exact versions used in the current environment. |
| `environment.yml` | Provides the original full Conda environment snapshot, including CUDA/PyTorch and development packages. |

## Environment Setup

```bash
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Alternatively, the full Conda snapshot can be created with:

```bash
conda env create -f environment.yml
conda activate pytorch
```

## Input Data

### Optical-flow extraction

The optical-flow script recursively searches the directory supplied through `--base-folder`. A sample directory is processed when it contains one JPEG whose stem ends in `_first` and one whose stem ends in `_high` (matching is case-insensitive). The first directory level below the base directory is used as the expression label.

For each successfully detected face, the script produces:

- `<sample>.jpg`: HSV color visualization of optical-flow direction and magnitude.
- `<sample>_raw_uv.npz`: `raw_u`, `raw_v`, `corrected_u`, and `corrected_v` arrays.
- One landmark-feature CSV row containing `dx`, `dy`, and magnitude for each of the 468 MediaPipe landmarks.
- One region-feature CSV row containing eyebrow, cheek, mouth-corner, and chin motion descriptors.

### SVM evaluation

Each input CSV must contain:

- `sample_path`: a sample identifier beginning with a subject/folder identifier.
- `emotion`: one of `negative`, `positive`, or `surprise`.
- One or more additional numeric feature columns.

Subject IDs are inferred from leading values such as `sub01`, `s01`, or a three-digit identifier. Otherwise, the text before the first underscore is used.

## Usage

### 1. Extract optical-flow features

Before running this stage, assign real CSV filenames to `landmark_csv_path` and `region_csv_path` in `openflow_pluplus-two picture.py`; they are empty path placeholders in the supplied source.

```bash
python "optical_fow_compensation/openflow_pluplus-two picture.py" \
  --base-folder <dataset_root> \
  --skip-existing
```

Use `--limit N` to process only the first `N` sample directories during a quick test.

### 2. Run LOSO SVM evaluation

```bash
python svm_based/svm.py \
  --reports-dir <directory_containing_feature_csvs> \
  --output-dir <svm_results_directory>
```

Optional model arguments are:

```text
--kernel {linear,rbf,poly,sigmoid}   default: rbf
--c FLOAT                            default: 0.5
--gamma {scale,auto,FLOAT}           default: scale
--seed INTEGER                       default: 511
--max-folders INTEGER                optional debugging limit
```

Reported metrics include accuracy, weighted F1, unweighted F1 (UF1), and unweighted average recall (UAR).

### 3. Generate the cross-dataset MMEW plot

```bash
python figure/cross_dataset_mmew.py
```

The script writes `figure/cross_dataset_mmew.png` and `figure/cross_dataset_mmew.pdf`. The plotted values are defined in the `RESULTS` constant near the top of the script.

### 4. Generate confusion-matrix comparisons

Each method result root must have the following structure:

```text
<result_root>/
├── raw_uv_regions_smic/loso_predictions.csv
├── raw_uv_regions_camse2/loso_predictions.csv
└── raw_uv_regions_samm/loso_predictions.csv
```

Each prediction CSV must contain `sample_path`, `emotion`, and `pred_emotion`. Both method roots must contain the same labeled samples for every dataset.

Before running this script, replace the empty `DEFAULT_FIXED_RESULTS = existing_or_fallback(...)` placeholder in `figure/confusion.py` with valid paths. After that, either configure both defaults in the source or provide the result directories explicitly:

```bash
python figure/confusion.py \
  --fixed-results-dir <anchor_based_svm_results> \
  --meflownet-results-dir <meflownet_svm_results> \
  --output-prefix figure/all_confusion \
  --dpi 600
```

The command writes `<output-prefix>.pdf` and `<output-prefix>.png`.

## Notes

- Dataset paths and result paths are local placeholders and must be supplied before running the corresponding stages.
- The optical-flow script requires face detection to succeed on the `_first` frame; samples without a detected face are skipped as failures.
- `figure/cross_dataset_mmew.py` requests Times New Roman and `figure/confusion.py` requests Arial. Matplotlib may substitute another font when these fonts are unavailable.
- The dataset key used by `figure/confusion.py` is spelled `camse2` in the source and therefore expects a directory named `raw_uv_regions_camse2`.
