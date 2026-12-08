# Experiments 1 and 2: Catalogue and PCA models

**Project:** *Learning Galaxy Morphology from Euclid Q1: Comparing Tabular ML, Precomputed Image Embeddings and CNNs on Image Cutouts*  
**Status:** Experiments 1 and 2 are implemented and evaluated. CNN experiment is not included in this report.

## Research question and target

We compare how much of the Euclid Q1 morphology score can be reproduced from (1) numerical catalogue measurements and (2) compact, image-derived PCA features. The primary target is `smooth-or-featured_featured-or-disk_fraction`, a continuous value from 0 to 1.

The score is produced by the Zoobot/Galaxy Zoo morphology pipeline. The results measure agreement with this model-derived score; they are not an independent discovery or validation of true galaxy morphology. The published work describes Zoobot’s image features as coming from a pretrained foundation model, with morphology mappings learned from Galaxy Zoo volunteer annotations. The PCA features are compressed Zoobot embeddings, and the paper notes that these embeddings were not created using Euclid data. [Zenodo v4 documentation](https://zenodo.org/records/15106473), [Galaxy Zoo Euclid data page](https://data.galaxyzoo.org/index.html), [Walmsley et al., *A&A* (2026)](https://doi.org/10.1051/0004-6361/202555140).

## Data, joins, and evaluation design

The four local Parquet files match the published Zenodo v4 checksums. The morphology catalogue has 380,111 rows and 342 tiles. The physical-measurements table has 399,562 rows; every catalogue object matches, with 19,451 additional physical-table objects excluded by using the morphology catalogue as the base set. PCA-40 and PCA-100 each match the catalogue exactly by `id_str`.

| Split | Galaxies | Tiles | Row share |
| --- | ---: | ---: | ---: |
| Train | 264,343 | 238 | 69.54% |
| Validation | 63,378 | 52 | 16.67% |
| Test | 52,390 | 52 | 13.78% |

The split uses two deterministic `GroupShuffleSplit` steps, grouped by `tile_index`; the same saved assignments are reused across the experiments. No tile crosses splits. Tile sizes are unequal, so the row proportions differ from the requested 70/15/15. Tile-disjoint evaluation reduces same-tile overlap but does not guarantee statistical independence between neighboring tiles.

The primary tabular set has 22 numerical predictors: 9 photometric and 13 structural measurements. Redshift, stellar mass, and star-formation-rate estimates are a separate 3-feature ablation. Sparse DECam bands are not in the primary feature set. Identifiers, sky coordinates, tile, morphology answer fractions, the target, the warning flag, and image paths are not predictors. Non-finite values are converted to missing values; median imputation and Ridge scaling are fitted on training rows only. The reliability flag is retained only for descriptive error analysis.

The local catalogue schema contains no Dirichlet concentration columns even though the dataset documentation describes them. No label-uncertainty weighting or filtering was performed.

## Models and selection

The initial comparison included a mean `DummyRegressor`, Ridge regression, Random Forest, and XGBoost. Model families were selected using validation MAE. Ridge alpha was then compared over `{0.01, 0.1, 1, 10, 100}`. The tabular XGBoost grid varied tree count `{150, 250}` and depth `{3, 5}`; learning rate and other settings were held fixed. This is a small, declared search, not an exhaustive optimization.

The Random Forest used 40 trees, a maximum depth of 14, a 256-leaf cap, and half-sample bootstrapping to keep CPU use manageable. Its results are a compute-limited baseline. Imputation/scaling were applied within training-only pipelines. After settings were fixed, models were refit on train plus validation and scored once on test. Test scores were not used to choose models.

### Initial validation comparison

| Representation | Model | MAE | RMSE | R² |
| --- | --- | ---: | ---: | ---: |
| Tabular | Dummy mean | 0.2193 | 0.2570 | ~0.000 |
| Tabular | Ridge | 0.1490 | 0.1893 | 0.4575 |
| Tabular | Random Forest | 0.1225 | 0.1601 | 0.6120 |
| Tabular | XGBoost | 0.1120 | 0.1504 | 0.6573 |
| PCA-40 | Dummy mean | 0.2193 | 0.2570 | ~0.000 |
| PCA-40 | Ridge | 0.0253 | 0.0336 | 0.9829 |
| PCA-40 | Random Forest | 0.0449 | 0.0578 | 0.9494 |
| PCA-40 | XGBoost | 0.0260 | 0.0356 | 0.9808 |
| PCA-100 | Dummy mean | 0.2193 | 0.2570 | ~0.000 |
| PCA-100 | Ridge | 0.0230 | 0.0310 | 0.9855 |
| PCA-100 | Random Forest | 0.0546 | 0.0683 | 0.9293 |
| PCA-100 | XGBoost | 0.0258 | 0.0353 | 0.9811 |

The tuning grid selected XGBoost with 250 trees and depth 5 for tabular predictors (validation MAE 0.1073). Ridge was selected for both PCA representations at alpha 100. PCA Ridge scores were nearly unchanged across the alpha grid; the alpha choice is not a meaningful performance distinction.

## Final held-out test results

The models below were refit on 327,721 train-plus-validation galaxies. All were scored on the same 52,390 test galaxies.

| Approach | Representation | Model | Features | MAE | RMSE | R² |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Tabular | Catalogue measurements | XGBoost | 22 | 0.1088 | 0.1475 | 0.6702 |
| Image-derived | PCA-40 Zoobot embedding | Ridge | 40 | 0.0253 | 0.0337 | 0.9828 |
| Image-derived | PCA-100 Zoobot embedding | Ridge | 100 | 0.0230 | 0.0309 | 0.9855 |
| Tabular secondary ablation | 22 + astrophysical features | XGBoost | 25 | 0.1066 | 0.1446 | 0.6830 |

![Test MAE comparison](figures/test_mae_comparison.png)

![Observed and predicted test scores](figures/test_predicted_vs_observed.png)

### Tabular feature ablation

Using the fixed selected XGBoost configuration, structural features outperform photometric features alone. Combining them improves validation MAE further. Adding the optional redshift, stellar-mass, and star-formation-rate features yields a small additional gain. These ablations share the validation set with model selection and are exploratory; the optional-feature version was also evaluated on the held-out test set above.

| Validation feature set | Features | MAE | RMSE | R² |
| --- | ---: | ---: | ---: | ---: |
| Photometric only | 9 | 0.1392 | 0.1781 | 0.5199 |
| Structural only | 13 | 0.1159 | 0.1567 | 0.6281 |
| Combined | 22 | 0.1073 | 0.1455 | 0.6792 |
| Combined + astrophysical | 25 | 0.1052 | 0.1427 | 0.6918 |

![Validation feature ablation](figures/tabular_feature_ablation.png)

The primary tabular XGBoost model assigns high split-gain importance to segmentation area, `mumax_minus_mag`, Sérsic index, semimajor axis, asymmetry, and concentration-related measurements. This is model-specific importance, not a causal analysis or permutation test.

![Tabular XGBoost feature importance](figures/tabular_feature_importance.png)

## Error checks

Error was higher for the primary tabular model in the largest training-defined segmentation-area quartile (MAE 0.1273) than in the smallest quartile (0.0909). PCA-40 and PCA-100 also had slightly higher errors in the largest size quartile. Error was not monotonically higher for fainter galaxies: the tabular model’s largest errors occurred in the brightest quartile, while both PCA models had their lowest errors around the middle magnitude quartiles. Quartile cut points were computed from training data.

The catalogue warning marks galaxies in a size range expected to have less reliable morphology predictions. In this test set, the flagged group nevertheless had lower MAE than the unflagged group for all three primary models. This is a descriptive result: the groups differ in size and brightness mix, and the file provides no Dirichlet uncertainty values to explain the pattern.

![Test error by reliability flag](figures/test_error_by_warning.png)

![Test error by galaxy size and brightness](figures/test_error_by_size_brightness.png)

## Conclusions and limitations

1. Catalogue measurements provide useful but substantially weaker prediction of the target score than the PCA embeddings on this spatial split.
2. PCA-100 modestly outperforms PCA-40; both outperform the tested tabular models by a wide margin.
3. Structural measurements carry more predictive signal than the selected photometric block. The optional astrophysical features add a modest improvement but change the interpretation of the catalogue baseline.
4. The strong PCA scores should be read as reproduction of Zoobot-related morphology information, not independent confirmation of morphology. The target and embedding provenance are linked.
5. Results come from one tile-grouped split and a limited validation grid. No confidence intervals or repeated spatial splits were computed. Runtime measurements are machine-specific and are not presented as formal benchmarks.
6. Raw-image CNN training, label-uncertainty analysis, and broader feature-importance stability checks remain future work.

## Reproducibility artifacts

- [Validation candidate metrics](../results/validation_metrics.csv)
- [Validation tuning and ablations](../results/validation_tuning_and_ablations.csv)
- [Frozen-model test metrics](../results/final_test_metrics.csv)
- [Final test predictions](../results/final_test_predictions.parquet)
- [Test subgroup metrics](../results/test_error_by_reliability_flag.csv) and [train-defined size/brightness quartiles](../results/test_error_by_train_quartile.csv)
- [Feature importance table](../results/tabular_xgboost_gain_importance.csv)
- [Saved split assignments](../data/splits/tile_split.csv) and [split summary](../data/splits/tile_split_summary.json)
- [Report asset builder](../src/build_exp12_report_assets.py)
- [Frozen test evaluator](../src/evaluate_frozen_models.py)

## References

- Walmsley et al., “Euclid Quick Data Release (Q1): IX. First visual morphology catalogue,” *Astronomy & Astrophysics* (2026), [doi:10.1051/0004-6361/202555140](https://doi.org/10.1051/0004-6361/202555140).
- Galaxy Zoo, [Euclid Q1 data and representation notes](https://data.galaxyzoo.org/index.html).
- Euclid Q1 morphology files, [Zenodo record v4](https://zenodo.org/records/15106473).
