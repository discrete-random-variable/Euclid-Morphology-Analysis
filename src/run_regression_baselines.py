"""Train validation-only baselines for Euclid Q1 Experiments 1 and 2.

Run from the repository root inside the euclid-ml environment:
    python src/run_regression_baselines.py

Models fit only on the saved training split. Validation results select the best
model family for each representation; the test split is not scored here.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from data_loader import TARGET, load_pca_dataset, load_tabular_dataset


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
RANDOM_STATE = 42
N_JOBS = 6


def non_finite_to_nan(values: Any) -> np.ndarray:
    """Convert +/-inf feature values to NaN before train-fitted imputation."""
    array = np.asarray(values, dtype=np.float64).copy()
    array[~np.isfinite(array)] = np.nan
    return array


def finite_value_step() -> tuple[str, FunctionTransformer]:
    return (
        "non_finite_to_nan",
        FunctionTransformer(non_finite_to_nan, feature_names_out="one-to-one"),
    )


def make_candidates() -> dict[str, tuple[Pipeline, dict[str, Any]]]:
    """Return fixed, documented baselines; selection uses validation MAE."""
    candidates: dict[str, tuple[Pipeline, dict[str, Any]]] = {}
    candidates["dummy_mean"] = (
        Pipeline(
            [
                finite_value_step(),
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("model", DummyRegressor(strategy="mean")),
            ]
        ),
        {"strategy": "mean"},
    )
    candidates["ridge"] = (
        Pipeline(
            [
                finite_value_step(),
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=1.0)),
            ]
        ),
        {"alpha": 1.0, "scaling": "standard"},
    )
    candidates["random_forest"] = (
        Pipeline(
            [
                finite_value_step(),
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=40,
                        max_depth=14,
                        max_leaf_nodes=256,
                        max_features="sqrt",
                        min_samples_leaf=10,
                        max_samples=0.5,
                        n_jobs=N_JOBS,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        {
            "n_estimators": 40,
            "max_depth": 14,
            "max_leaf_nodes": 256,
            "max_features": "sqrt",
            "min_samples_leaf": 10,
            "max_samples": 0.5,
            "n_jobs": N_JOBS,
            "random_state": RANDOM_STATE,
        },
    )
    candidates["xgboost"] = (
        Pipeline(
            [
                finite_value_step(),
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                (
                    "model",
                    XGBRegressor(
                        objective="reg:squarederror",
                        eval_metric="rmse",
                        n_estimators=150,
                        max_depth=5,
                        learning_rate=0.05,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        reg_lambda=1.0,
                        tree_method="hist",
                        max_bin=128,
                        n_jobs=N_JOBS,
                        random_state=RANDOM_STATE,
                        verbosity=0,
                    ),
                ),
            ]
        ),
        {
            "n_estimators": 150,
            "max_depth": 5,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
            "tree_method": "hist",
            "max_bin": 128,
            "n_jobs": N_JOBS,
            "random_state": RANDOM_STATE,
        },
    )
    return candidates


def evaluate_representation(
    representation: str,
    frame: pd.DataFrame,
    feature_columns: list[str],
) -> tuple[list[dict[str, Any]], pd.DataFrame, dict[str, Any]]:
    allowed = frame["split"].isin(["train", "validation"])
    work = frame.loc[allowed]
    train = work["split"].eq("train").to_numpy()
    validation = work["split"].eq("validation").to_numpy()
    if not train.any() or not validation.any():
        raise ValueError(f"{representation} is missing train or validation rows")

    X_train = work.loc[train, feature_columns]
    y_train = work.loc[train, TARGET].to_numpy(dtype=np.float64)
    X_validation = work.loc[validation, feature_columns]
    y_validation = work.loc[validation, TARGET].to_numpy(dtype=np.float64)
    candidate_rows: list[dict[str, Any]] = []
    prediction_frames: list[pd.DataFrame] = []
    fitted: dict[str, tuple[Pipeline, dict[str, Any]]] = {}

    for model_name, (estimator, parameters) in make_candidates().items():
        fit_start = time.perf_counter()
        estimator.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - fit_start
        predict_start = time.perf_counter()
        predictions = estimator.predict(X_validation)
        predict_seconds = time.perf_counter() - predict_start
        rmse = float(np.sqrt(mean_squared_error(y_validation, predictions)))
        row = {
            "representation": representation,
            "model": model_name,
            "n_features": len(feature_columns),
            "n_train": int(train.sum()),
            "n_validation": int(validation.sum()),
            "mae": float(mean_absolute_error(y_validation, predictions)),
            "rmse": rmse,
            "r2": float(r2_score(y_validation, predictions)),
            "fraction_predictions_outside_0_1": float(
                np.mean((predictions < 0.0) | (predictions > 1.0))
            ),
            "fit_seconds": fit_seconds,
            "validation_predict_seconds": predict_seconds,
            "parameters": json.dumps(parameters, sort_keys=True),
        }
        candidate_rows.append(row)
        prediction_frames.append(
            pd.DataFrame(
                {
                    "representation": representation,
                    "model": model_name,
                    "id_str": work.loc[validation, "id_str"].to_numpy(),
                    "y_true": y_validation,
                    "y_pred": predictions,
                }
            )
        )
        fitted[model_name] = (estimator, parameters)
        print(
            f"{representation:8s} {model_name:12s} "
            f"MAE={row['mae']:.5f} RMSE={row['rmse']:.5f} "
            f"R2={row['r2']:.5f} fit={fit_seconds:.1f}s",
            flush=True,
        )

    chosen = min(candidate_rows, key=lambda row: row["mae"])
    selected_name = chosen["model"]
    selected_model, selected_parameters = fitted[selected_name]
    model_path = MODELS / f"{representation}_{selected_name}_train_only.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(selected_model, model_path)
    selection = {
        "representation": representation,
        "selection_metric": "validation MAE",
        "selected_model": selected_name,
        "selected_parameters": selected_parameters,
        "trained_on": "train split only",
        "test_split_scored": False,
        "artifact": str(model_path.relative_to(ROOT)),
    }
    return candidate_rows, pd.concat(prediction_frames, ignore_index=True), selection


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    all_metrics: list[dict[str, Any]] = []
    all_predictions: list[pd.DataFrame] = []
    selections: list[dict[str, Any]] = []

    tabular, tabular_features = load_tabular_dataset()
    rows, predictions, selection = evaluate_representation(
        "tabular", tabular, tabular_features
    )
    all_metrics.extend(rows)
    all_predictions.append(predictions)
    selections.append(selection)
    del tabular, predictions
    gc.collect()

    for n_components in (40, 100):
        pca, pca_features = load_pca_dataset(n_components)
        representation = f"pca{n_components}"
        rows, predictions, selection = evaluate_representation(
            representation, pca, pca_features
        )
        all_metrics.extend(rows)
        all_predictions.append(predictions)
        selections.append(selection)
        del pca, predictions
        gc.collect()

    metrics = pd.DataFrame(all_metrics).sort_values(
        ["representation", "mae"], ignore_index=True
    )
    metrics.to_csv(RESULTS / "validation_metrics.csv", index=False)
    pd.concat(all_predictions, ignore_index=True).to_parquet(
        RESULTS / "validation_predictions.parquet", index=False
    )
    selection_payload = {
        "target": TARGET,
        "selection_rule": "lowest validation MAE within each representation",
        "test_split_scored": False,
        "selections": selections,
    }
    (RESULTS / "validation_selections.json").write_text(
        json.dumps(selection_payload, indent=2) + "\n", encoding="utf-8"
    )
    print("\nValidation ranking (lower MAE is better):")
    print(metrics[["representation", "model", "mae", "rmse", "r2", "fit_seconds"]].to_string(index=False))
    print("\nSaved validation metrics, predictions, selections, and selected train-only models.")


if __name__ == "__main__":
    main()
