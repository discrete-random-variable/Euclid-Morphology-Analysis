# Euclid Q1 Galaxy Morphology ML

**Project:** *Learning Galaxy Morphology from Euclid Q1: Comparing Tabular ML, Precomputed Image Embeddings and CNNs on Image Cutouts*

This project asks how well catalogue measurements predict the continuous Zoobot-derived featured-or-disk morphology score, compared with compact image embeddings and, later, raw image cutouts. Experiments 1 and 2 are implemented, tuned on validation data, evaluated once on the spatially held-out test tiles, and documented. The CNN experiment has not started.

## Current test results

| Representation | Model | Test MAE | Test RMSE | Test R² |
| --- | --- | ---: | ---: | ---: |
| Catalogue, 22 features | XGBoost | 0.1088 | 0.1475 | 0.6702 |
| PCA-40 | Ridge | 0.0253 | 0.0337 | 0.9828 |
| PCA-100 | Ridge | 0.0230 | 0.0309 | 0.9855 |
| Catalogue + astrophysical features, 25 | XGBoost | 0.1066 | 0.1446 | 0.6830 |

The 25-feature row is a secondary ablation. All models predict scores produced by the Euclid Q1/Zoobot morphology pipeline; these metrics do not establish independent morphological ground truth. See the [Experiment 1–2 report](reports/experiment_1_2_report.md) for methodology, validation comparisons, limitations, and figures.

![Held-out test MAE by representation](reports/figures/test_mae_comparison.png)

## Data and project layout

The local inputs are the four Parquet files from [Zenodo release v4](https://zenodo.org/records/15106473). Put them in `data/raw/`:

- `morphology_catalogue.parquet`
- `useful_physical_measurements.parquet`
- `representations_pca_40.parquet`
- `representations_pca_100.parquet`

`data/raw/`, generated `results/`, and `models/` are excluded from Git. The reusable spatial split is saved under `data/splits/` and is not ignored.

Key files:

- `src/data_loader.py` — verified joins, shared split loading, predictor sets.
- `src/prepare_common_data.py` — join checks and reproducible tile-grouped split.
- `src/run_regression_baselines.py` — Dummy, Ridge, Random Forest, and XGBoost validation baselines.
- `src/run_validation_tuning.py` — limited validation grid and tabular feature ablations.
- `src/evaluate_frozen_models.py` — refit frozen choices on train plus validation and score the test set.
- `src/build_exp12_report_assets.py` — figures and descriptive subgroup/feature-importance tables.
- `reports/experiment_1_2_report.md` — concise scientific report.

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

## Environment

The work was run with Python 3.11.18. Exact package versions are listed in [requirements.txt](requirements.txt). The initial validation pipeline and final report use CPU models; no GPU is required for these experiments.

## Scientific and implementation notes

- Splits are grouped by `tile_index`; no tile appears in more than one split. Unequal tile sizes produce row fractions of 69.54% train, 16.67% validation, and 13.78% test.
- The target is continuous. Zoobot/Galaxy Zoo answer fractions, identifiers, coordinates, tile, warning flag, and image paths are excluded from predictors.
- Imputation and scaling are fitted on training data. Final models are refit on train plus validation only after model selection.
- The local catalogue schema has no Dirichlet concentration fields although the Zenodo documentation describes them. Label-uncertainty weighting/filtering is therefore not implemented.
- PCA features are compressed Zoobot embeddings, not representations learned exclusively from Euclid Q1. See the report’s provenance discussion.
