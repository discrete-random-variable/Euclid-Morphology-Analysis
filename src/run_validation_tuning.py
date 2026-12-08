"""Tune validation candidates and run tabular feature ablations.

Run from the repository root in the euclid-ml environment. Only train and
validation rows are used. Do not interpret the validation metrics as final test
performance; the spatial test split remains reserved for a later frozen run.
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
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from data_loader import (
    OPTIONAL_ASTROPHYSICAL_FEATURES,
    PHOTOMETRIC_FEATURES,
    STRUCTURAL_FEATURES,
    TARGET,
    load_pca_dataset,
    load_tabular_dataset,
)


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
RANDOM_STATE = 42
N_JOBS = 6
RIDGE_ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0)
XGB_GRID = (
    {"n_estimators": 150, "max_depth": 3},
    {"n_estimators": 250, "max_depth": 3},
    {"n_estimators": 150, "max_depth": 5},
    {"n_estimators": 250, "max_depth": 5},
)


def prepare_arrays(
    frame: pd.DataFrame,
    features: list[str],
    *,
    scale: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, SimpleImputer, StandardScaler | None, np.ndarray]:
    """Fit feature cleaning on train only and transform validation rows."""
    train_mask = frame["split"].eq("train").to_numpy()
    validation_mask = frame["split"].eq("validation").to_numpy()
    if not train_mask.any() or not validation_mask.any():
        raise ValueError("Both train and validation rows are required")
    X_train = frame.loc[train_mask, features].to_numpy(dtype=np.float64, copy=True)
    X_validation = frame.loc[validation_mask, features].to_numpy(dtype=np.float64, copy=True)
    X_train[~np.isfinite(X_train)] = np.nan
    X_validation[~np.isfinite(X_validation)] = np.nan
    y_train = frame.loc[train_mask, TARGET].to_numpy(dtype=np.float64)
    y_validation = frame.loc[validation_mask, TARGET].to_numpy(dtype=np.float64)
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    X_train = imputer.fit_transform(X_train)
    X_validation = imputer.transform(X_validation)
    scaler = None
    if scale:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_validation = scaler.transform(X_validation)
    return (
        X_train.astype(np.float32, copy=False),
        y_train,
        X_validation.astype(np.float32, copy=False),
        y_validation,
        imputer,
        scaler,
        validation_mask,
    )


def score_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "fraction_predictions_outside_0_1": float(
            np.mean((y_pred < 0.0) | (y_pred > 1.0))
        ),
    }


def validation_ids(frame: pd.DataFrame) -> np.ndarray:
    return frame.loc[frame["split"].eq("validation"), "id_str"].to_numpy()


def tune_ridge(
    frame: pd.DataFrame,
    features: list[str],
    representation: str,
    metric_rows: list[dict[str, Any]],
    prediction_frames: list[pd.DataFrame],
    selections: list[dict[str, Any]],
) -> None:
    X_train, y_train, X_validation, y_validation, imputer, scaler, val_mask = prepare_arrays(
        frame, features, scale=True
    )
    candidates = []
    fitted_models: dict[float, Ridge] = {}
    for alpha in RIDGE_ALPHAS:
        estimator = Ridge(alpha=alpha)
        start = time.perf_counter()
        estimator.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - start
        pred_start = time.perf_counter()
        prediction = estimator.predict(X_validation)
        predict_seconds = time.perf_counter() - pred_start
        row = {
            "experiment": "hyperparameter_tuning",
            "representation": representation,
            "model": "ridge",
            "featureset": "all_declared_features",
            "n_features": len(features),
            "alpha": alpha,
            "n_estimators": None,
            "max_depth": None,
            "n_train": len(y_train),
            "n_validation": len(y_validation),
            "fit_seconds": fit_seconds,
            "validation_predict_seconds": predict_seconds,
            **score_predictions(y_validation, prediction),
        }
        metric_rows.append(row)
        candidates.append(row)
        fitted_models[alpha] = estimator
        prediction_frames.append(
            pd.DataFrame(
                {
                    "experiment": "hyperparameter_tuning",
                    "representation": representation,
                    "model": "ridge",
                    "featureset": "all_declared_features",
                    "alpha": alpha,
                    "id_str": validation_ids(frame),
                    "y_true": y_validation,
                    "y_pred": prediction,
                }
            )
        )
        print(
            f"{representation:8s} ridge alpha={alpha:g} "
            f"MAE={row['mae']:.6f} fit={fit_seconds:.1f}s",
            flush=True,
        )
    best = min(candidates, key=lambda item: item["mae"])
    alpha = float(best["alpha"])
    artifact_path = MODELS / f"{representation}_ridge_tuned_train_only.joblib"
    joblib.dump(
        {
            "features": features,
            "imputer": imputer,
            "scaler": scaler,
            "model": fitted_models[alpha],
            "alpha": alpha,
        },
        artifact_path,
    )
    selections.append(
        {
            "representation": representation,
            "model": "ridge",
            "selected_alpha": alpha,
            "selection_metric": "validation MAE",
            "validation_mae": best["mae"],
            "trained_on": "train split only",
            "test_split_scored": False,
            "artifact": str(artifact_path.relative_to(ROOT)),
        }
    )


def make_xgb(params: dict[str, int]) -> XGBRegressor:
    return XGBRegressor(
        objective="reg:squarederror",
        eval_metric="rmse",
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        tree_method="hist",
        max_bin=128,
        n_jobs=N_JOBS,
        random_state=RANDOM_STATE,
        verbosity=0,
    )


def tune_tabular_xgb(
    frame: pd.DataFrame,
    features: list[str],
    metric_rows: list[dict[str, Any]],
    prediction_frames: list[pd.DataFrame],
    selections: list[dict[str, Any]],
) -> dict[str, int]:
    X_train, y_train, X_validation, y_validation, imputer, _, _ = prepare_arrays(
        frame, features, scale=False
    )
    candidates = []
    models: dict[tuple[int, int], XGBRegressor] = {}
    for params in XGB_GRID:
        estimator = make_xgb(params)
        start = time.perf_counter()
        estimator.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - start
        pred_start = time.perf_counter()
        prediction = estimator.predict(X_validation)
        predict_seconds = time.perf_counter() - pred_start
        row = {
            "experiment": "hyperparameter_tuning",
            "representation": "tabular",
            "model": "xgboost",
            "featureset": "all_declared_features",
            "n_features": len(features),
            "alpha": None,
            **params,
            "n_train": len(y_train),
            "n_validation": len(y_validation),
            "fit_seconds": fit_seconds,
            "validation_predict_seconds": predict_seconds,
            **score_predictions(y_validation, prediction),
        }
        metric_rows.append(row)
        candidates.append(row)
        models[(params["n_estimators"], params["max_depth"])] = estimator
        prediction_frames.append(
            pd.DataFrame(
                {
                    "experiment": "hyperparameter_tuning",
                    "representation": "tabular",
                    "model": "xgboost",
                    "featureset": "all_declared_features",
                    "alpha": np.nan,
                    "n_estimators": params["n_estimators"],
                    "max_depth": params["max_depth"],
                    "id_str": validation_ids(frame),
                    "y_true": y_validation,
                    "y_pred": prediction,
                }
            )
        )
        print(
            f"tabular xgb trees={params['n_estimators']} depth={params['max_depth']} "
            f"MAE={row['mae']:.6f} fit={fit_seconds:.1f}s",
            flush=True,
        )
    best = min(candidates, key=lambda item: item["mae"])
    best_params = {
        "n_estimators": int(best["n_estimators"]),
        "max_depth": int(best["max_depth"]),
    }
    artifact_path = MODELS / "tabular_xgboost_tuned_train_only.joblib"
    joblib.dump(
        {
            "features": features,
            "imputer": imputer,
            "model": models[(best_params["n_estimators"], best_params["max_depth"])],
            "parameters": best_params,
        },
        artifact_path,
    )
    selections.append(
        {
            "representation": "tabular",
            "model": "xgboost",
            "selected_parameters": best_params,
            "selection_metric": "validation MAE",
            "validation_mae": best["mae"],
            "trained_on": "train split only",
            "test_split_scored": False,
            "artifact": str(artifact_path.relative_to(ROOT)),
        }
    )
    return best_params


def run_feature_ablations(
    frame: pd.DataFrame,
    xgb_params: dict[str, int],
    metric_rows: list[dict[str, Any]],
    prediction_frames: list[pd.DataFrame],
) -> None:
    feature_sets = {
        "photometric_only": PHOTOMETRIC_FEATURES,
        "structural_only": STRUCTURAL_FEATURES,
        "combined_22": PHOTOMETRIC_FEATURES + STRUCTURAL_FEATURES,
        "combined_plus_astrophysical": (
            PHOTOMETRIC_FEATURES + STRUCTURAL_FEATURES + OPTIONAL_ASTROPHYSICAL_FEATURES
        ),
    }
    for name, features in feature_sets.items():
        X_train, y_train, X_validation, y_validation, imputer, _, _ = prepare_arrays(
            frame, features, scale=False
        )
        estimator = make_xgb(xgb_params)
        start = time.perf_counter()
        estimator.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - start
        pred_start = time.perf_counter()
        prediction = estimator.predict(X_validation)
        predict_seconds = time.perf_counter() - pred_start
        row = {
            "experiment": "tabular_feature_ablation",
            "representation": "tabular",
            "model": "xgboost",
            "featureset": name,
            "n_features": len(features),
            "alpha": None,
            **xgb_params,
            "n_train": len(y_train),
            "n_validation": len(y_validation),
            "fit_seconds": fit_seconds,
            "validation_predict_seconds": predict_seconds,
            **score_predictions(y_validation, prediction),
        }
        metric_rows.append(row)
        prediction_frames.append(
            pd.DataFrame(
                {
                    "experiment": "tabular_feature_ablation",
                    "representation": "tabular",
                    "model": "xgboost",
                    "featureset": name,
                    "alpha": np.nan,
                    "n_estimators": xgb_params["n_estimators"],
                    "max_depth": xgb_params["max_depth"],
                    "id_str": validation_ids(frame),
                    "y_true": y_validation,
                    "y_pred": prediction,
                }
            )
        )
        print(
            f"ablation {name:30s} features={len(features):2d} "
            f"MAE={row['mae']:.6f} fit={fit_seconds:.1f}s",
            flush=True,
        )


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    metric_rows: list[dict[str, Any]] = []
    prediction_frames: list[pd.DataFrame] = []
    selections: list[dict[str, Any]] = []

    tabular, tabular_features = load_tabular_dataset()
    tune_ridge(
        tabular,
        tabular_features,
        "tabular",
        metric_rows,
        prediction_frames,
        selections,
    )
    best_xgb = tune_tabular_xgb(
        tabular,
        tabular_features,
        metric_rows,
        prediction_frames,
        selections,
    )
    tabular_with_astro, _ = load_tabular_dataset(include_astrophysical=True)
    run_feature_ablations(
        tabular_with_astro,
        best_xgb,
        metric_rows,
        prediction_frames,
    )
    del tabular, tabular_with_astro
    gc.collect()

    for components in (40, 100):
        frame, features = load_pca_dataset(components)
        tune_ridge(
            frame,
            features,
            f"pca{components}",
            metric_rows,
            prediction_frames,
            selections,
        )
        del frame
        gc.collect()

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(RESULTS / "validation_tuning_and_ablations.csv", index=False)
    pd.concat(prediction_frames, ignore_index=True).to_parquet(
        RESULTS / "validation_tuning_predictions.parquet", index=False
    )
    (RESULTS / "validation_tuning_selections.json").write_text(
        json.dumps(
            {
                "target": TARGET,
                "selection_rule": "lowest validation MAE among listed candidates",
                "test_split_scored": False,
                "ridge_alpha_grid": list(RIDGE_ALPHAS),
                "tabular_xgboost_grid": list(XGB_GRID),
                "ablation_note": (
                    "Feature ablations use the XGBoost configuration selected on the full tabular set. "
                    "Ablation results are exploratory and share the validation set with model selection."
                ),
                "selections": selections,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print("\nValidation tuning and feature ablations:")
    print(
        metrics[
            ["experiment", "representation", "featureset", "model", "alpha", "n_estimators", "max_depth", "mae", "rmse", "r2", "fit_seconds"]
        ].sort_values(["experiment", "representation", "mae"]).to_string(index=False)
    )
    print("\nValidation-only outputs saved. The test split remains unused.")


if __name__ == "__main__":
    main()
