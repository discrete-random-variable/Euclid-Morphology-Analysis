"""Leakage-aware loaders for the shared Euclid Q1 regression dataset.

Feature choices are explicit so joins and predictor definitions stay the same
across experiments. Imputation and scaling belong in train-fitted model
pipelines, not in these loaders.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SPLIT_FILE = ROOT / "data" / "splits" / "tile_split.csv"
TARGET = "smooth-or-featured_featured-or-disk_fraction"

# Catalogue and photometric measurements. Repeated catalogue/physical columns
# are kept once, from the morphology catalogue.
PHOTOMETRIC_FEATURES = [
    "flux_segmentation",
    "flux_detection_total",
    "flux_vis_1fwhm_aper",
    "mumax_minus_mag",
    "mu_max",
    "mag_segmentation",
    "flux_y_1fwhm_aper",
    "flux_j_1fwhm_aper",
    "flux_h_1fwhm_aper",
]

STRUCTURAL_FEATURES = [
    "segmentation_area",
    "ellipticity",
    "kron_radius",
    "log_segmentation_area",
    "log_kron_radius",
    "cutout_width_arcsec",
    "semimajor_axis",
    "concentration",
    "gini",
    "asymmetry",
    "smoothness",
    "moment_20",
    "sersic_sersic_vis_index",
]
TABULAR_FEATURES = PHOTOMETRIC_FEATURES + STRUCTURAL_FEATURES

# Optional astrophysical ablation block. phz_median is documented as the
# preferred photometric redshift; PP mass/SFR are retained as separate options.
OPTIONAL_ASTROPHYSICAL_FEATURES = [
    "phz_median",
    "phz_pp_median_stellarmass",
    "phz_pp_median_sfr",
]

# Ground-based DECam coverage is sparse in this release; assess it as a separate
# missingness-aware ablation rather than letting it shrink the primary sample.
OPTIONAL_DECAM_FEATURES = [
    "flux_g_ext_decam_1fwhm_aper",
    "flux_r_ext_decam_1fwhm_aper",
    "flux_i_ext_decam_1fwhm_aper",
    "flux_z_ext_decam_1fwhm_aper",
]

IDENTIFIER_AND_METADATA_COLUMNS = {
    "object_id",
    "id_str",
    "segmentation_map_id",
    "tile_index",
    "right_ascension",
    "declination",
    "ra",
    "dec",
    "release_name",
    "warning_galaxy_fails_training_cuts",
}


def _read(path: Path, columns: list[str]) -> pd.DataFrame:
    return pq.read_table(path, columns=columns).to_pandas()


def _validate_features(frame: pd.DataFrame, features: list[str]) -> None:
    missing = sorted(set(features) - set(frame.columns))
    if missing:
        raise ValueError(f"Feature columns missing from joined table: {missing}")
    reserved = set(features) & IDENTIFIER_AND_METADATA_COLUMNS
    leakage_like = {
        name
        for name in features
        if name.endswith(("_fraction", "_dirichlet"))
        or "zoobot" in name.lower()
        or "galaxy_zoo" in name.lower()
    }
    if reserved or leakage_like or TARGET in features:
        raise ValueError(
            f"Invalid predictor columns: {sorted(reserved | leakage_like | ({TARGET} & set(features)))}"
        )


def load_tabular_dataset(
    *, include_astrophysical: bool = False, include_decam: bool = False
) -> tuple[pd.DataFrame, list[str]]:
    """Return catalogue rows joined to physical measurements and split labels.

    Missing values are preserved for downstream train-only imputation.
    """
    cat_columns = [
        "object_id",
        "id_str",
        "segmentation_map_id",
        "tile_index",
        TARGET,
        "warning_galaxy_fails_training_cuts",
        *[name for name in TABULAR_FEATURES if name in {
            "segmentation_area", "flux_segmentation", "flux_detection_total",
            "flux_vis_1fwhm_aper", "mumax_minus_mag", "mu_max", "ellipticity",
            "kron_radius", "mag_segmentation", "log_segmentation_area",
            "log_kron_radius", "cutout_width_arcsec",
        }],
    ]
    physical_features = [
        name for name in TABULAR_FEATURES + OPTIONAL_ASTROPHYSICAL_FEATURES + OPTIONAL_DECAM_FEATURES
        if name not in cat_columns
    ]
    features = TABULAR_FEATURES.copy()
    if include_astrophysical:
        features.extend(OPTIONAL_ASTROPHYSICAL_FEATURES)
    if include_decam:
        features.extend(OPTIONAL_DECAM_FEATURES)
    cat = _read(RAW / "morphology_catalogue.parquet", cat_columns)
    physical = _read(
        RAW / "useful_physical_measurements.parquet",
        ["object_id", "tile_index", *physical_features],
    )
    split = pd.read_csv(SPLIT_FILE, dtype={"object_id": "string"})[
        ["object_id", "split"]
    ]

    cat["_object_key"] = cat["object_id"].astype("string")
    physical["_object_key"] = physical["object_id"].astype("string")
    split["_object_key"] = split["object_id"].astype("string")
    if cat["_object_key"].duplicated().any() or physical["_object_key"].duplicated().any():
        raise ValueError("object_id must be unique in catalogue and physical table")
    if split["_object_key"].duplicated().any():
        raise ValueError("Split assignments contain duplicate object_id values")

    physical["tile_index"] = physical["tile_index"].astype("string")
    cat["tile_index"] = cat["tile_index"].astype("string")
    joined = cat.merge(
        physical.drop(columns="object_id"),
        how="left",
        on="_object_key",
        suffixes=("", "_physical"),
        validate="one_to_one",
        indicator="_physical_match",
    )
    if not joined["_physical_match"].eq("both").all():
        raise ValueError("Some catalogue galaxies did not match physical measurements")
    if not joined["tile_index"].eq(joined["tile_index_physical"]).all():
        raise ValueError("Physical tile_index disagrees with catalogue")
    joined = joined.drop(columns=["_physical_match", "tile_index_physical"])
    joined = joined.merge(
        split.drop(columns="object_id"),
        how="left",
        on="_object_key",
        validate="one_to_one",
        indicator="_split_match",
    )
    if not joined["_split_match"].eq("both").all():
        raise ValueError("Some catalogue galaxies have no shared split assignment")
    joined = joined.drop(columns=["_split_match", "_object_key"])
    _validate_features(joined, features)
    return joined, features


def load_pca_dataset(n_components: int = 40) -> tuple[pd.DataFrame, list[str]]:
    """Return a PCA feature table joined to the same targets and split labels."""
    if n_components not in (40, 100):
        raise ValueError("n_components must be 40 or 100")
    feature_columns = [f"feat_pca_{index}" for index in range(n_components)]
    filename = f"representations_pca_{n_components}.parquet"
    cat = _read(RAW / "morphology_catalogue.parquet", ["id_str", TARGET])
    pca = _read(RAW / filename, ["id_str", *feature_columns])
    split = pd.read_csv(SPLIT_FILE, dtype={"id_str": "string"})[["id_str", "split"]]
    for label, frame in (("catalogue", cat), ("PCA", pca), ("split", split)):
        if frame["id_str"].isna().any() or frame["id_str"].duplicated().any():
            raise ValueError(f"{label}.id_str must be non-null and unique")
    joined = cat.merge(pca, on="id_str", how="left", validate="one_to_one", indicator=True)
    if not joined["_merge"].eq("both").all():
        raise ValueError("Some catalogue galaxies did not match the PCA table")
    joined = joined.drop(columns="_merge").merge(
        split, on="id_str", how="left", validate="one_to_one", indicator=True
    )
    if not joined["_merge"].eq("both").all():
        raise ValueError("Some PCA galaxies have no shared split assignment")
    joined = joined.drop(columns="_merge")
    _validate_features(joined, feature_columns)
    return joined, feature_columns
