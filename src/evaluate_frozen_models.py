"""One-time final evaluation of frozen model choices on the tile holdout.

Models are refit on train+validation. The test rows are used only for final
prediction and metric calculation; no settings are selected from test scores.
"""

from __future__ import annotations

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
    TABULAR_FEATURES,
    TARGET,
    load_pca_dataset,
    load_tabular_dataset,
)


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
N_JOBS = 6
XGB_FINAL = {"n_estimators": 250, "max_depth": 5}


def train_test_arrays(
    frame: pd.DataFrame, features: list[str], *, scale: bool
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    SimpleImputer,
    StandardScaler | None,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    train_validation = frame["split"].isin(["train", "validation"]).to_numpy()
    test = frame["split"].eq("test").to_numpy()
    if not train_validation.any() or not test.any():
        raise ValueError("Train/validation and test rows are both required")
    X_fit = frame.loc[train_validation, features].to_numpy(dtype=np.float64, copy=True)
    X_test = frame.loc[test, features].to_numpy(dtype=np.float64, copy=True)
    X_fit[~np.isfinite(X_fit)] = np.nan
    X_test[~np.isfinite(X_test)] = np.nan
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    X_fit = imputer.fit_transform(X_fit)
    X_test = imputer.transform(X_test)
    scaler = None
    if scale:
        scaler = StandardScaler()
        X_fit = scaler.fit_transform(X_fit)
        X_test = scaler.transform(X_test)
    return (
        X_fit.astype(np.float32, copy=False),
        frame.loc[train_validation, TARGET].to_numpy(dtype=np.float64),
        X_test.astype(np.float32, copy=False),
        frame.loc[test, TARGET].to_numpy(dtype=np.float64),
        imputer,
        scaler,
        frame.loc[test, "id_str"].to_numpy(),
        test,
        train_validation,
    )


def score(
    representation: str,
    model_name: str,
    features: list[str],
    frame: pd.DataFrame,
    *,
    estimator: Any,
    scale: bool,
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, Any]]:
    (
        X_fit,
        y_fit,
        X_test,
        y_test,
        imputer,
        scaler,
        test_ids,
        test_mask,
        train_validation_mask,
    ) = train_test_arrays(frame, features, scale=scale)
    fit_start = time.perf_counter()
    estimator.fit(X_fit, y_fit)
    fit_seconds = time.perf_counter() - fit_start
    predict_start = time.perf_counter()
    prediction = estimator.predict(X_test)
    predict_seconds = time.perf_counter() - predict_start

    metrics = {
        "representation": representation,
        "featureset": f"{len(features)}_features",
        "model": model_name,
        "n_features": len(features),
        "n_train_plus_validation": int(train_validation_mask.sum()),
        "n_test": int(test_mask.sum()),
        "mae": float(mean_absolute_error(y_test, prediction)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, prediction))),
        "r2": float(r2_score(y_test, prediction)),
        "fraction_predictions_outside_0_1": float(
            np.mean((prediction < 0.0) | (prediction > 1.0))
        ),
        "estimator_fit_seconds": fit_seconds,
        "test_predict_seconds": predict_seconds,
    }
    prediction_frame = pd.DataFrame(
        {
            "representation": representation,
            "featureset": metrics["featureset"],
            "model": model_name,
            "id_str": test_ids,
            "y_true": y_test,
            "y_pred": prediction,
        }
    )
    if "warning_galaxy_fails_training_cuts" in frame.columns:
        prediction_frame["warning_galaxy_fails_training_cuts"] = frame.loc[
            test_mask, "warning_galaxy_fails_training_cuts"
        ].to_numpy()

    artifact_path = MODELS / f"{representation}_{model_name}_trainval_final.joblib"
    joblib.dump(
        {
            "features": features,
            "imputer": imputer,
            "scaler": scaler,
            "model": estimator,
            "fitted_on": "train plus validation",
            "test_split_scored_once": True,
        },
        artifact_path,
    )
    metrics["artifact"] = str(artifact_path.relative_to(ROOT))
    if isinstance(estimator, XGBRegressor):
        parameters = {
            name: estimator.get_params()[name]
            for name in (
                "n_estimators",
                "max_depth",
                "learning_rate",
                "subsample",
                "colsample_bytree",
                "reg_lambda",
                "tree_method",
                "max_bin",
                "n_jobs",
                "random_state",
            )
        }
    else:
        parameters = {"alpha": float(estimator.alpha)}
    print(
        f"{representation:22s} {model_name:8s} "
        f"test MAE={metrics['mae']:.6f} RMSE={metrics['rmse']:.6f} "
        f"R2={metrics['r2']:.6f} estimator_fit={fit_seconds:.1f}s",
        flush=True,
    )
    return metrics, prediction_frame, {
        "representation": representation,
        "model": model_name,
        "parameters": parameters,
        "selected_before_test": True,
    }


def make_xgb() -> XGBRegressor:
    return XGBRegressor(
        objective="reg:squarederror",
        eval_metric="rmse",
        n_estimators=XGB_FINAL["n_estimators"],
        max_depth=XGB_FINAL["max_depth"],
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        tree_method="hist",
        max_bin=128,
        n_jobs=N_JOBS,
        random_state=42,
        verbosity=0,
    )


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    metrics_rows: list[dict[str, Any]] = []
    predictions: list[pd.DataFrame] = []
    model_specs: list[dict[str, Any]] = []

    tabular, _ = load_tabular_dataset()
    for representation, include_astro in (
        ("tabular_primary", False),
        ("tabular_plus_astrophysical", True),
    ):
        frame = tabular if not include_astro else load_tabular_dataset(include_astrophysical=True)[0]
        features = TABULAR_FEATURES.copy()
        if include_astro:
            features += OPTIONAL_ASTROPHYSICAL_FEATURES
        result, pred, spec = score(
            representation,
            "xgboost",
            features,
            frame,
            estimator=make_xgb(),
            scale=False,
        )
        metrics_rows.append(result)
        predictions.append(pred)
        model_specs.append(spec)

    for components in (40, 100):
        frame, features = load_pca_dataset(components)
        result, pred, spec = score(
            f"pca{components}",
            "ridge",
            features,
            frame,
            estimator=Ridge(alpha=100.0),
            scale=True,
        )
        metrics_rows.append(result)
        predictions.append(pred)
        model_specs.append(spec)

    metrics = pd.DataFrame(metrics_rows)
    metrics.to_csv(RESULTS / "final_test_metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_parquet(
        RESULTS / "final_test_predictions.parquet", index=False
    )
    (RESULTS / "final_test_evaluation.json").write_text(
        json.dumps(
            {
                "target": TARGET,
                "fit_policy": "refit frozen selections on train plus validation",
                "test_used_for_selection": False,
                "tabular_xgboost_parameters": {
                    **XGB_FINAL,
                    "learning_rate": 0.05,
                    "subsample": 0.8,
                    "colsample_bytree": 0.8,
                    "reg_lambda": 1.0,
                    "tree_method": "hist",
                    "max_bin": 128,
                    "n_jobs": N_JOBS,
                    "random_state": 42,
                },
                "pca_ridge_alpha": 100.0,
                "models": model_specs,
            },
            indent=2,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )
    print("\nFinal held-out test results:")
    print(
        metrics[
            ["representation", "featureset", "model", "mae", "rmse", "r2", "estimator_fit_seconds"]
        ].to_string(index=False)
    )
    print("\nSaved final test metrics and predictions.")


if __name__ == "__main__":
    main()
