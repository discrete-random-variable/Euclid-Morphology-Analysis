"""Build report figures and compact error-analysis tables for Experiments 1/2."""

from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
MPLCONFIG = REPORTS / ".mplconfig"
MPLCONFIG.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIG))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from data_loader import load_tabular_dataset


FINAL_METRICS = ROOT / "results" / "final_test_metrics.csv"
FINAL_PREDICTIONS = ROOT / "results" / "final_test_predictions.parquet"
ABLATION_METRICS = ROOT / "results" / "validation_tuning_and_ablations.csv"
FINAL_PRIMARY_MODEL = ROOT / "models" / "tabular_primary_xgboost_trainval_final.joblib"

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.0)
COLORS = {
    "tabular": "#d17a22",
    "pca40": "#2878b5",
    "pca100": "#3a9d73",
    "astro": "#9567bd",
    "warning": "#c44e52",
    "clear": "#4c72b0",
}


def save_performance_figure(metrics: pd.DataFrame) -> None:
    labels = {
        "tabular_primary": "Tabular (22 features)",
        "pca40": "PCA-40",
        "pca100": "PCA-100",
        "tabular_plus_astrophysical": "Tabular + astrophysical (25)",
    }
    order = ["tabular_primary", "pca40", "pca100", "tabular_plus_astrophysical"]
    frame = metrics.set_index("representation").loc[order].reset_index()
    y = np.arange(len(frame))
    colors = [COLORS["tabular"], COLORS["pca40"], COLORS["pca100"], COLORS["astro"]]
    fig, ax = plt.subplots(figsize=(8.2, 4.4), constrained_layout=True)
    bars = ax.barh(y, frame["mae"], color=colors, height=0.66)
    ax.set_yticks(y, [labels[name] for name in frame["representation"]])
    ax.invert_yaxis()
    ax.set_xlim(0, max(frame["mae"]) * 1.22)
    ax.set_xlabel("Test mean absolute error (lower is better)")
    ax.set_title("Held-out performance for the frozen model choices")
    for bar, value in zip(bars, frame["mae"]):
        ax.text(value + 0.002, bar.get_y() + bar.get_height() / 2, f"{value:.4f}", va="center")
    fig.savefig(FIGURES / "test_mae_comparison.png", dpi=180)
    plt.close(fig)


def save_prediction_figure(metrics: pd.DataFrame, predictions: pd.DataFrame) -> None:
    reps = ["tabular_primary", "pca40", "pca100"]
    titles = {
        "tabular_primary": "Catalogue measurements",
        "pca40": "Zoobot embedding, PCA-40",
        "pca100": "Zoobot embedding, PCA-100",
    }
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.0), constrained_layout=True)
    vmax = None
    for ax, rep in zip(axes, reps):
        frame = predictions.loc[predictions["representation"].eq(rep)]
        score = metrics.loc[metrics["representation"].eq(rep)].iloc[0]
        hb = ax.hexbin(
            frame["y_true"],
            frame["y_pred"],
            gridsize=52,
            mincnt=1,
            bins="log",
            cmap="viridis",
            linewidths=0,
        )
        vmax = hb.get_clim()[1]
        ax.plot([0, 1], [0, 1], color="#d95f02", linestyle="--", linewidth=1.2)
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Observed target fraction", ylabel="Predicted fraction")
        ax.set_title(titles[rep])
        ax.text(
            0.04,
            0.96,
            f"MAE {score['mae']:.4f}\nR² {score['r2']:.3f}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=9,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
        )
    fig.suptitle("Predictions versus the Zoobot-derived target on the spatial test set", y=1.10)
    colorbar = fig.colorbar(hb, ax=axes, shrink=0.88, pad=0.02)
    colorbar.set_label("Galaxy count per hexagon (log scale)")
    fig.savefig(FIGURES / "test_predicted_vs_observed.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_ablation_figure(ablations: pd.DataFrame) -> None:
    frame = ablations.loc[
        ablations["experiment"].eq("tabular_feature_ablation")
    ].copy()
    order = [
        "photometric_only",
        "structural_only",
        "combined_22",
        "combined_plus_astrophysical",
    ]
    labels = {
        "photometric_only": "Photometric (9)",
        "structural_only": "Structural (13)",
        "combined_22": "Combined (22)",
        "combined_plus_astrophysical": "Combined + astrophysical (25)",
    }
    frame = frame.set_index("featureset").loc[order].reset_index()
    y = np.arange(len(frame))
    fig, ax = plt.subplots(figsize=(8.2, 4.4), constrained_layout=True)
    bars = ax.barh(y, frame["mae"], color=["#84a9c0", "#5b8e7d", COLORS["tabular"], COLORS["astro"]], height=0.66)
    ax.set_yticks(y, [labels[name] for name in frame["featureset"]])
    ax.invert_yaxis()
    ax.set_xlim(0, max(frame["mae"]) * 1.2)
    ax.set_xlabel("Validation mean absolute error (lower is better)")
    ax.set_title("Tabular feature ablation, fixed XGBoost configuration")
    for bar, value in zip(bars, frame["mae"]):
        ax.text(value + 0.0015, bar.get_y() + bar.get_height() / 2, f"{value:.4f}", va="center")
    fig.savefig(FIGURES / "tabular_feature_ablation.png", dpi=180)
    plt.close(fig)


def save_warning_figure(predictions: pd.DataFrame, tabular: pd.DataFrame) -> pd.DataFrame:
    flags = tabular.set_index("id_str")["warning_galaxy_fails_training_cuts"]
    predictions = predictions.copy()
    predictions["warning"] = predictions["id_str"].map(flags)
    if predictions["warning"].isna().any():
        raise ValueError("Could not attach reliability-warning flags to all test predictions")
    predictions["absolute_error"] = (predictions["y_true"] - predictions["y_pred"]).abs()
    summary = (
        predictions.groupby(["representation", "warning"], observed=True)
        .agg(n_galaxies=("absolute_error", "size"), mae=("absolute_error", "mean"))
        .reset_index()
    )
    summary.to_csv(ROOT / "results" / "test_error_by_reliability_flag.csv", index=False)
    reps = ["tabular_primary", "pca40", "pca100"]
    labels = ["Tabular (22)", "PCA-40", "PCA-100"]
    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    positions = np.arange(len(reps))
    width = 0.34
    for j, (flag, color, name) in enumerate(
        ((False, COLORS["clear"], "No reliability warning"), (True, COLORS["warning"], "Warning flag"))
    ):
        values = [
            summary.loc[
                summary["representation"].eq(rep) & summary["warning"].eq(flag), "mae"
            ].iloc[0]
            for rep in reps
        ]
        bars = ax.bar(positions + (j - 0.5) * width, values, width, label=name, color=color)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.002, f"{value:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(positions, labels)
    ax.set_ylabel("Test mean absolute error")
    ax.set_title("Test error by the catalogue reliability-warning flag")
    fig.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=2,
    )
    fig.subplots_adjust(top=0.80)
    fig.savefig(FIGURES / "test_error_by_warning.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return summary


def save_size_brightness_figure(predictions: pd.DataFrame, tabular: pd.DataFrame) -> pd.DataFrame:
    """Compare test errors across quartiles whose cut points come from train."""
    primary = predictions.loc[
        predictions["representation"].isin(["tabular_primary", "pca40", "pca100"])
    ].copy()
    covariates = tabular.set_index("id_str")[["segmentation_area", "mag_segmentation", "split"]]
    primary["segmentation_area"] = primary["id_str"].map(covariates["segmentation_area"])
    primary["mag_segmentation"] = primary["id_str"].map(covariates["mag_segmentation"])
    if primary[["segmentation_area", "mag_segmentation"]].isna().any().any():
        raise ValueError("Could not attach size and magnitude to every test prediction")
    primary["absolute_error"] = (primary["y_true"] - primary["y_pred"]).abs()

    group_frames = []
    display_names = {
        "segmentation_area": "Segmentation area",
        "mag_segmentation": "Segmentation magnitude",
    }
    for column in display_names:
        training_values = tabular.loc[tabular["split"].eq("train"), column]
        _, edges = pd.qcut(training_values, q=4, retbins=True, duplicates="drop")
        edges = edges.astype(float)
        edges[0], edges[-1] = -np.inf, np.inf
        labels = [f"Q{index + 1}" for index in range(len(edges) - 1)]
        primary[f"{column}_quartile"] = pd.cut(
            primary[column].astype(float), bins=edges, labels=labels, include_lowest=True
        )
        grouped = (
            primary.groupby(["representation", f"{column}_quartile"], observed=True)
            .agg(n_galaxies=("absolute_error", "size"), mae=("absolute_error", "mean"))
            .reset_index()
            .rename(columns={f"{column}_quartile": "quartile"})
        )
        grouped["property"] = display_names[column]
        grouped["bin_edges_train"] = json.dumps(edges.tolist())
        group_frames.append(grouped)
    summary = pd.concat(group_frames, ignore_index=True)
    summary.to_csv(ROOT / "results" / "test_error_by_train_quartile.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4), constrained_layout=True)
    reps = ["tabular_primary", "pca40", "pca100"]
    rep_labels = {"tabular_primary": "Tabular", "pca40": "PCA-40", "pca100": "PCA-100"}
    for ax, prop, xcol, subtitle in (
        (axes[0], "Segmentation area", "segmentation_area_quartile", "Q1 smallest → Q4 largest"),
        (axes[1], "Segmentation magnitude", "mag_segmentation_quartile", "Q1 brightest → Q4 faintest"),
    ):
        subset = primary.loc[primary[xcol].notna()]
        for rep, color in zip(reps, (COLORS["tabular"], COLORS["pca40"], COLORS["pca100"])):
            grouped = (
                subset.loc[subset["representation"].eq(rep)]
                .groupby(xcol, observed=True)["absolute_error"]
                .mean()
            )
            ax.plot(
                [str(x) for x in grouped.index],
                grouped.values,
                marker="o",
                linewidth=2,
                label=rep_labels[rep],
                color=color,
            )
        ax.set_title(f"{prop}\n{subtitle} (cut points from training data)")
        ax.set_xlabel("Training-defined quartile")
        ax.set_ylabel("Test MAE")
    axes[0].legend(frameon=False)
    fig.suptitle("Test error across galaxy size and brightness", y=1.04)
    fig.savefig(FIGURES / "test_error_by_size_brightness.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return summary


def save_feature_importance() -> pd.DataFrame:
    artifact = joblib.load(FINAL_PRIMARY_MODEL)
    model = artifact["model"]
    features = artifact["features"]
    importance = pd.DataFrame(
        {"feature": features, "gain_importance": model.feature_importances_}
    ).sort_values("gain_importance", ascending=False)
    importance["relative_gain"] = importance["gain_importance"] / importance["gain_importance"].sum()
    importance.to_csv(ROOT / "results" / "tabular_xgboost_gain_importance.csv", index=False)
    top = importance.head(12).sort_values("relative_gain")
    fig, ax = plt.subplots(figsize=(8.2, 5.4), constrained_layout=True)
    ax.barh(top["feature"], top["relative_gain"], color=COLORS["tabular"])
    ax.set_xlabel("Relative gain importance (normalized)")
    ax.set_title("Tabular XGBoost: top split-gain features")
    fig.savefig(FIGURES / "tabular_feature_importance.png", dpi=180)
    plt.close(fig)
    return importance


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(FINAL_METRICS)
    predictions = pd.read_parquet(FINAL_PREDICTIONS)
    ablations = pd.read_csv(ABLATION_METRICS)
    tabular, _ = load_tabular_dataset()
    save_performance_figure(metrics)
    save_prediction_figure(metrics, predictions)
    save_ablation_figure(ablations)
    warning_summary = save_warning_figure(predictions, tabular)
    size_brightness_summary = save_size_brightness_figure(predictions, tabular)
    importance = save_feature_importance()
    (RESULTS_PATH := ROOT / "results" / "report_asset_summary.json").write_text(
        json.dumps(
            {
                "figures": [
                    "reports/figures/test_mae_comparison.png",
                    "reports/figures/test_predicted_vs_observed.png",
                    "reports/figures/tabular_feature_ablation.png",
                    "reports/figures/test_error_by_warning.png",
                    "reports/figures/test_error_by_size_brightness.png",
                    "reports/figures/tabular_feature_importance.png",
                ],
                "test_error_by_warning": warning_summary.to_dict(orient="records"),
                "test_error_by_train_quartile": size_brightness_summary.to_dict(orient="records"),
                "top_tabular_features_by_normalized_gain": importance.head(10).to_dict(orient="records"),
            },
            indent=2,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved six report figures under {FIGURES}")
    print("Test MAE by reliability warning:")
    print(warning_summary.to_string(index=False))
    print("Top tabular gain features:")
    print(importance.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
