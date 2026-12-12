# Learning Galaxy Morphology from Euclid Q1

## Comparing catalogue measurements, image embeddings, and raw-image CNNs

**Project status:** Experiments 1, 2, and 3 completed.

**Primary task:** Regression of the continuous target `smooth-or-featured_featured-or-disk_fraction`.

## Executive summary

This project compares three ways of predicting a Euclid Q1 galaxy morphology score: numerical catalogue measurements, compact PCA image embeddings, and VIS+Y image cutouts processed by a CNN. All models predict a Zoobot-derived score. The metrics therefore measure how well each representation reproduces that pipeline's score, not whether it independently identifies true galaxy morphology.

On the shared tile-grouped test set of 52,390 galaxies, PCA-100 Ridge performed best (MAE 0.0230, RMSE 0.0309, R² 0.9855). A small CNN trained directly on the images achieved MAE 0.0577, RMSE 0.0829, and R² 0.8958. It substantially improved on catalogue XGBoost (MAE 0.1088, RMSE 0.1475, R² 0.6702), but did not surpass either PCA representation. The answer to the research question is therefore that catalogue data contains useful signal, image-derived features capture much more of the target information, and the tested raw-image CNN lies between the two.

![Held-out test MAE comparison across representations](figures/final_test_mae_comparison.png)

## Research question and scientific scope

**How much morphology-score information can inexpensive catalogue measurements recover, compared with precomputed image embeddings and models trained directly on galaxy images?**

The target ranges from 0 to 1 and represents the Zoobot-derived featured-or-disk fraction. It is not an independently verified morphology label. High predictive performance should be interpreted as agreement with the Euclid Q1 / Zoobot label pipeline.

## Data and shared evaluation design

The analysis uses the Euclid Q1 morphology catalogue, physical measurements, PCA-40 and PCA-100 representations, and the VIS+Y cutout archive. The morphology catalogue contains 380,111 galaxies across 342 tiles. Catalogue-to-physical-table joins and PCA identifiers were checked before modeling. The PCA representations are compressed image features from a pretrained representation and were not learned exclusively from Euclid Q1; their provenance is discussed in the [Experiment 1-2 methods report](experiment_1_2_report.md).

All experiments use the same deterministic, two-stage `GroupShuffleSplit` grouped by `tile_index`. No tile crosses splits. Because tiles contain unequal numbers of galaxies, realized row shares differ from the requested 70/15/15.

| Split | Galaxies | Tiles | Row share |
| --- | ---: | ---: | ---: |
| Train | 264,343 | 238 | 69.54% |
| Validation | 63,378 | 52 | 16.67% |
| Test | 52,390 | 52 | 13.78% |

The CNN test prediction file was checked against the saved split assignments: its 52,390 unique IDs exactly match the held-out test IDs, with no tile mismatches. Training and validation throughput records are consistent with the full train and validation counts.

## Experiment 1: catalogue measurements

The primary model uses 22 numerical photometric and structural predictors. Identifiers, coordinates, tile, target-related labels and answer fractions, warning flag, and image paths are excluded from predictors. Non-finite values are handled within training-only pipelines. A secondary ablation adds redshift, stellar mass, and star-formation-rate estimates, yielding 25 features.

Dummy, Ridge, Random Forest, and XGBoost baselines were compared. Validation selection chose XGBoost with 250 trees and depth 5. Frozen choices were refit on train plus validation (327,721 galaxies) and evaluated on the held-out test set.

| Catalogue model | Features | Test MAE | Test RMSE | Test R² |
| --- | ---: | ---: | ---: | ---: |
| XGBoost, primary | 22 | 0.1088 | 0.1475 | 0.6702 |
| XGBoost, astrophysical-feature ablation | 25 | 0.1066 | 0.1446 | 0.6830 |

Structural predictors carried more validation signal than the selected photometric block alone. Adding astrophysical estimates gave a modest improvement. XGBoost gain importance highlighted segmentation area, `mumax_minus_mag`, Sersic index, semimajor axis, asymmetry, and concentration-related measurements. These are model-specific associations, not causal effects.

## Experiment 2: PCA image embeddings

PCA-40 and PCA-100 were evaluated with Dummy, Ridge, Random Forest, and XGBoost models. Ridge was selected for both representations using validation data. The selected models were refit on train plus validation before test scoring.

| Representation | Selected model | Test MAE | Test RMSE | Test R² |
| --- | --- | ---: | ---: | ---: |
| PCA-40 | Ridge, alpha 100 | 0.0253 | 0.0337 | 0.9828 |
| PCA-100 | Ridge, alpha 100 | 0.0230 | 0.0309 | 0.9855 |

PCA-100 modestly outperformed PCA-40. The best nonlinear alternatives did not improve on Ridge, suggesting that a regularized linear mapping from these embedding coordinates already reproduces the target very well. The close relationship between Zoobot-derived features and a Zoobot-derived target is a key provenance limitation, not independent validation of morphology.

## Experiment 3: raw-image CNN

The CNN was trained on VIS+Y cutouts with a compact three-stage convolutional architecture. Images were resized to 128×128 RGB. The model used batch size 64, AdamW (learning rate 0.001, weight decay 0.0001), mixed precision, validation-MAE checkpoint selection, and a 15-epoch cap with early-stopping patience of four. Training ran on a Tesla T4 GPU. Epoch 14 gave the best validation MAE; epoch 15 was slightly worse. The run reached its epoch cap rather than the early-stopping condition.

| CNN split/result | Galaxies | MAE | RMSE | R² |
| --- | ---: | ---: | ---: | ---: |
| Best validation checkpoint, epoch 14 | 63,378 | 0.0575 | 0.0829 | 0.8958 |
| Held-out test, epoch 14 checkpoint | 52,390 | 0.0577 | 0.0829 | 0.8958 |

The full 15-epoch training and validation loops took about 98 minutes in total (about 80 minutes training and 19 minutes validation). Held-out inference took about 100 seconds. Downloading the 3.82 GB image archive took about 24 minutes in the recorded Colab session. These are measurements from one T4 session, not general hardware benchmarks.

![CNN validation learning curve and held-out test predictions](figures/cnn_final_summary.png)

The validation and test errors are close, indicating similar performance on the held-out tiles. The prediction-density plot shows a clear overall trend with scatter and some shrinkage toward the middle of the target range.

## Final comparison

| Approach | Representation | Model | Test MAE | Test RMSE | Test R² |
| --- | --- | --- | ---: | ---: | ---: |
| Tabular | 22 catalogue features | XGBoost | 0.1088 | 0.1475 | 0.6702 |
| Image-derived | PCA-40 | Ridge | 0.0253 | 0.0337 | 0.9828 |
| Raw images | VIS+Y cutouts | Small CNN | 0.0577 | 0.0829 | 0.8958 |
| Image-derived | PCA-100 | Ridge | 0.0230 | 0.0309 | 0.9855 |

![Observed and predicted test scores for Experiments 1 and 2](figures/test_predicted_vs_observed.png)

The CNN's test MAE is about 47% lower than catalogue XGBoost's, showing that direct image pixels provide useful morphology-score information. PCA-100's MAE is about 2.5 times lower than the CNN's. In the recorded local fit, PCA-100 Ridge took 0.69 seconds to fit and 0.0068 seconds to predict the test matrix; catalogue XGBoost took 3.60 seconds and 0.0356 seconds. CNN training plus validation took about 98 minutes on a T4, with 100.5 seconds for test inference through the image loader. These timings came from different hardware and timing scopes, so they are indicative rather than a controlled speed benchmark. The cost of producing the precomputed PCA features upstream is not included. The CNN remains a useful direct-image baseline, especially where pretrained embeddings are unavailable or unsuitable.

### Training-protocol qualification

The held-out test galaxies and split membership are the same across experiments. The final Experiment 1-2 models were refit on train plus validation after model selection. For the CNN, the validation set selected the best epoch, so the final model was trained on the 264,343 training galaxies only. The test-set comparison is valid for the frozen CNN checkpoint, but the fitted training sample sizes are not identical. This difference should be kept visible when interpreting small performance gaps.

## What the results establish

1. Catalogue measurements alone provide useful but substantially weaker prediction of the target score than image-derived representations.
2. PCA-100 is the strongest tested representation; PCA-40 is close behind.
3. A compact CNN trained from scratch on raw cutouts improves substantially over catalogue XGBoost, but does not match PCA-100.
4. For the available precomputed features, PCA-100 Ridge was quick to fit and predict; its upstream feature-generation cost was not measured. The raw-image CNN learned useful signal directly from VIS+Y pixels, at a meaningful GPU training cost.
5. These results do not prove independent discovery of galaxy morphology because the target is model-derived and the PCA embeddings are linked to the same broader Zoobot pipeline.

## Limitations and open analyses

- Only one spatially grouped split was evaluated. No repeated tile splits or tile-cluster confidence intervals were computed.
- The target is a Zoobot-derived score rather than independent expert ground truth.
- The PCA embedding provenance is linked to the target pipeline and may explain much of its exceptionally high score.
- The CNN is a small from-scratch baseline at 128×128 and was not compared with transfer learning or larger architectures.
- The CNN fit on train only, whereas final Experiment 1-2 fits used train plus validation.
- The local catalogue schema lacked the documented Dirichlet concentration fields, so uncertainty-weighted regression and label-confidence analysis were not performed.
- CNN-specific error breakdowns by galaxy size, brightness, or reliability flag were not completed.
- Tile grouping prevents same-tile overlap, but neighboring tiles may still be correlated.
- The catalogue model may support low-cost screening, but operational triage thresholds and downstream utility were not tested.

## Reproducibility artifacts

- [Detailed Experiment 1-2 methods, validation results, and subgroup figures](experiment_1_2_report.md)
- [Shared split assignments](../data/splits/tile_split.csv) and [split summary](../data/splits/tile_split_summary.json)
- [Colab CNN notebook](../notebooks/05_experiment_3_cnn_colab.ipynb)
- CNN metrics, training history, and predictions are generated in the locally ignored `checkpoints/` folder; the final metrics and learning curve are reproduced in this report and figure.
- Experiment 1-2 generated metrics and predictions are stored in the locally ignored `results/` folder; use the commands in the README to regenerate them.
- [Project guide builder](../src/build_project_guide.py)

## References

- Walmsley et al., “Euclid Quick Data Release (Q1): IX. First visual morphology catalogue,” *Astronomy & Astrophysics* (2026), [doi:10.1051/0004-6361/202555140](https://doi.org/10.1051/0004-6361/202555140).
- Galaxy Zoo, [Euclid Q1 data and representation notes](https://data.galaxyzoo.org/index.html).
- Euclid Q1 morphology files, [Zenodo record v4](https://zenodo.org/records/15106473).
