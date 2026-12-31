# Euclid Q1 Galaxy Morphology ML

**Project:** *Learning Galaxy Morphology from Euclid Q1: Comparing Tabular ML, Precomputed Image Embeddings and CNNs on Image Cutouts*

This project asks how well catalogue measurements predict the continuous Zoobot-derived featured-or-disk morphology score, compared with compact image embeddings and raw image cutouts. All three experiments are complete on the shared tile-grouped split. The final report compares their predictive performance, computational cost, and methodological limitations.

## Current test results

| Representation | Model | Test MAE | Test RMSE | Test R² |
| --- | --- | ---: | ---: | ---: |
| Catalogue, 22 features | XGBoost | 0.1088 | 0.1475 | 0.6702 |
| Raw VIS+Y cutouts | Small CNN | 0.0577 | 0.0829 | 0.8958 |
| PCA-40 | Ridge | 0.0253 | 0.0337 | 0.9828 |
| PCA-100 | Ridge | 0.0230 | 0.0309 | 0.9855 |
| Catalogue + astrophysical features, 25 | XGBoost | 0.1066 | 0.1446 | 0.6830 |

The 25-feature row is a secondary ablation. All models predict scores produced by the Euclid Q1/Zoobot morphology pipeline; these metrics do not establish independent morphological ground truth. See the [compiled final report PDF](reports/final_project_report.pdf), [LaTeX source](reports/final_project_report.tex), [Markdown report](reports/final_project_report.md), [standalone project guide](reports/project_guide.pdf), and [Google Slides presentation](https://docs.google.com/presentation/d/1IsSPw3-llg-42lRC0scv0XCmXCOv_DXU7Ct1cV3b5BY/edit) for methods, interpretation, figures, and limitations. The detailed [Experiment 1–2 report](reports/experiment_1_2_report.md) retains the validation comparisons and subgroup analyses.

![Held-out test MAE by representation](reports/figures/final_test_mae_comparison.png)

## Data and project layout

The local inputs are the four Parquet files from [Zenodo release v4](https://zenodo.org/records/15106473). Put them in `data/raw/` (expected MD5 checksums verified in `data/splits/tile_split_summary.json`):

- `morphology_catalogue.parquet` (`79e7880d5989e05ec23205782c30025a`)
- `useful_physical_measurements.parquet` (`2bdaea95a50fdddbccbff2e7b1a05996`)
- `representations_pca_40.parquet` (`a43e3edfe6df3ef0ad9bd10da67d3dae`)
- `representations_pca_100.parquet` (`d007c08ccb52450d542eca13591118bf`)

`data/raw/`, generated `results/`, model files, Colab checkpoints, `reports/tectonic.exe`, and `reports/_build/` are excluded from Git. The reusable spatial split is saved under `data/splits/` and is tracked.

Key files:

- `src/data_loader.py` — verified joins, shared split loading, predictor sets.
- `src/prepare_common_data.py` — join checks and reproducible tile-grouped split.
- `src/run_regression_baselines.py` — Dummy, Ridge, Random Forest, and XGBoost validation baselines.
- `src/run_validation_tuning.py` — limited validation grid and tabular feature ablations.
- `src/evaluate_frozen_models.py` — refit frozen choices on train plus validation and score the test set.
- `src/build_exp12_report_assets.py` — figures and descriptive subgroup/feature-importance tables.
- `reports/experiment_1_2_report.md` — concise scientific report.
- `notebooks/05_experiment_3_cnn_colab.ipynb` — Colab setup, verified Zenodo downloads, shared tile split, development benchmark, full-split CNN training, validation-based early stopping, one-time test evaluation, and summary figure.
- `reports/final_project_report.tex` and `reports/final_project_report.pdf` — IEEE conference-format final report source and compiled PDF.
- `reports/final_project_report.md` — Markdown version of the final comparison across all three experiments.
- `reports/project_guide.pdf` — visual, code-independent introduction to the project and findings (rebuilding via `src/build_project_guide.py` requires `checkpoints/cnn_final_test_metrics.json` and `checkpoints/cnn_final_training_history.json` from the Colab/Drive run).

## Environment Setup

Create the CPU environment and install dependencies from `requirements.txt`:

```powershell
conda create -n euclid-ml python=3.11 -y
conda activate euclid-ml
pip install -r requirements.txt
```

## Reproduce Experiments 1 and 2

Use Windows PowerShell from the repository root with the `euclid-ml` Conda environment activated. The commands below assume the four Parquet files are already in `data/raw/`.

```powershell
conda activate euclid-ml
python src/prepare_common_data.py
python src/run_regression_baselines.py
python src/run_validation_tuning.py
python src/evaluate_frozen_models.py
python src/build_exp12_report_assets.py
```

The final evaluation script does not tune on the test split. Run it after model and feature choices are fixed. Re-running it reproduces the reported final evaluation; do not use test metrics to revise settings.

## Reproduce Experiment 3

Open `notebooks/05_experiment_3_cnn_colab.ipynb` in Google Colab, select a GPU runtime, and authorize Drive for persistent checkpoints. Run the notebook cells in order. It downloads the verified 3.82 GB cutout archive, stages the shared split, selects the CNN checkpoint using validation MAE, and scores the held-out test split once. Checkpoints and predictions are written to Drive and are not included in this repository.

## Environment

Experiments 1 and 2 were run on CPU with Python 3.11.18. Experiment 3 used Python 3.13.18, PyTorch 2.14.1, and a Tesla T4 Colab GPU. The local `requirements.txt` covers the CPU pipeline; the CNN notebook uses the Colab runtime's PyTorch stack.

## Scientific and implementation notes

- Splits are grouped by `tile_index`; no tile appears in more than one split. Unequal tile sizes produce row fractions of 69.54% train, 16.67% validation, and 13.78% test.
- The target is continuous. Zoobot/Galaxy Zoo answer fractions, identifiers, coordinates, tile, warning flag, and image paths are excluded from predictors.
- Imputation and scaling are fitted on training data. Final Experiment 1-2 models are refit on train plus validation after model selection. The CNN uses the training split for fitting and validation for checkpoint selection, so its final fit uses fewer galaxies.
- The local catalogue schema has no Dirichlet concentration fields although the Zenodo documentation describes them. Label-uncertainty weighting/filtering is therefore not implemented.
- PCA features are compressed Zoobot embeddings, not representations learned exclusively from Euclid Q1. See the report’s provenance discussion.
