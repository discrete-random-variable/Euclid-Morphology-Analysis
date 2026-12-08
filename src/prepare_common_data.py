"""Validate the Euclid Q1 join keys and create shared spatial splits.

Run from the repository root with:
    python src/prepare_common_data.py

The split is made from the morphology catalogue, so both catalogue and PCA
experiments use the same galaxy membership. Tiles are assigned as indivisible
groups. The output is saved under data/splits, which is excluded from Git.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from sklearn.model_selection import GroupShuffleSplit


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SPLITS = ROOT / "data" / "splits"
TARGET = "smooth-or-featured_featured-or-disk_fraction"
SEED_TEST = 42
SEED_VALIDATION = 43


def read_columns(filename: str, columns: list[str]) -> pd.DataFrame:
    return pq.read_table(RAW / filename, columns=columns).to_pandas()


def assert_unique_non_null(frame: pd.DataFrame, key: str, label: str) -> None:
    if frame[key].isna().any():
        raise ValueError(f"{label}.{key} contains null values")
    if frame[key].duplicated().any():
        raise ValueError(f"{label}.{key} is not unique")


def main() -> None:
    catalogue_path = RAW / "morphology_catalogue.parquet"
    physical_path = RAW / "useful_physical_measurements.parquet"
    pca40_path = RAW / "representations_pca_40.parquet"
    pca100_path = RAW / "representations_pca_100.parquet"
    for path in (catalogue_path, physical_path, pca40_path, pca100_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    catalogue = read_columns(
        catalogue_path.name,
        ["object_id", "id_str", "segmentation_map_id", "tile_index", "release_name", TARGET],
    )
    physical = read_columns(
        physical_path.name, ["object_id", "segmentation_map_id", "tile_index"]
    )
    pca40 = read_columns(pca40_path.name, ["id_str"])
    pca100 = read_columns(pca100_path.name, ["id_str"])

    keys = {
        "catalogue": (catalogue, ["object_id", "id_str", "segmentation_map_id"]),
        "physical": (physical, ["object_id", "segmentation_map_id"]),
        "pca40": (pca40, ["id_str"]),
        "pca100": (pca100, ["id_str"]),
    }
    for label, (frame, columns) in keys.items():
        for key in columns:
            assert_unique_non_null(frame, key, label)

    # The official physical table stores object_id as int64 while the
    # catalogue stores it as a decimal string. Compare canonical strings.
    catalogue_object_ids = set(catalogue["object_id"].astype("string"))
    physical_object_ids = set(physical["object_id"].astype("string"))
    object_id_overlap = catalogue_object_ids & physical_object_ids
    if object_id_overlap != catalogue_object_ids:
        raise ValueError("Some catalogue object_id values are absent from physical data")

    catalogue_tiles = dict(
        zip(catalogue["object_id"].astype("string"), catalogue["tile_index"].astype("string"))
    )
    physical_tiles = dict(
        zip(physical["object_id"].astype("string"), physical["tile_index"].astype("string"))
    )
    mismatched_tiles = [
        object_id
        for object_id in catalogue_object_ids
        if catalogue_tiles[object_id] != physical_tiles[object_id]
    ]
    if mismatched_tiles:
        raise ValueError(
            f"Physical tile_index disagrees with catalogue for {len(mismatched_tiles)} galaxies"
        )

    # segmentation_map_id is also an exact one-to-one key in the local files.
    physical_segmentation_ids = set(physical["segmentation_map_id"])
    catalogue_segmentation_ids = set(catalogue["segmentation_map_id"])
    if not catalogue_segmentation_ids.issubset(physical_segmentation_ids):
        raise ValueError("Some catalogue segmentation_map_id values are absent from physical data")

    catalogue_ids = set(catalogue["id_str"])
    pca40_ids = set(pca40["id_str"])
    pca100_ids = set(pca100["id_str"])
    if catalogue_ids != pca40_ids or catalogue_ids != pca100_ids:
        raise ValueError("PCA galaxy IDs do not exactly match the morphology catalogue")

    if catalogue[TARGET].isna().any():
        raise ValueError(f"Primary target {TARGET!r} contains null values")
    if catalogue["tile_index"].isna().any():
        raise ValueError("tile_index contains null values")
    if catalogue["release_name"].nunique() != 1:
        raise ValueError("Expected exactly one release_name in the morphology catalogue")

    row_indices = pd.RangeIndex(len(catalogue))
    group_split = GroupShuffleSplit(
        n_splits=1, test_size=0.15, random_state=SEED_TEST
    )
    train_validation_pos, test_pos = next(
        group_split.split(row_indices, groups=catalogue["tile_index"])
    )
    validation_fraction_of_train_validation = 0.15 / 0.85
    validation_split = GroupShuffleSplit(
        n_splits=1,
        test_size=validation_fraction_of_train_validation,
        random_state=SEED_VALIDATION,
    )
    train_pos, validation_pos = next(
        validation_split.split(
            train_validation_pos,
            groups=catalogue.iloc[train_validation_pos]["tile_index"].to_numpy(),
        )
    )
    train_pos = train_validation_pos[train_pos]
    validation_pos = train_validation_pos[validation_pos]

    split = pd.Series(index=row_indices, dtype="string")
    split.iloc[train_pos] = "train"
    split.iloc[validation_pos] = "validation"
    split.iloc[test_pos] = "test"
    if split.isna().any():
        raise RuntimeError("Some catalogue rows were not assigned to a split")

    assignments = catalogue[["object_id", "id_str", "segmentation_map_id", "tile_index"]].copy()
    assignments.insert(0, "split", split.to_numpy())
    if assignments["object_id"].duplicated().any():
        raise RuntimeError("Duplicate galaxies found in split assignments")
    tile_sets = {
        name: set(group["tile_index"])
        for name, group in assignments.groupby("split", sort=False)
    }
    if any(
        tile_sets[left] & tile_sets[right]
        for left, right in (("train", "validation"), ("train", "test"), ("validation", "test"))
    ):
        raise RuntimeError("A tile appears in more than one split")

    SPLITS.mkdir(parents=True, exist_ok=True)
    output_path = SPLITS / "tile_split.csv"
    assignments.sort_values("segmentation_map_id").to_csv(output_path, index=False)

    summary = {
        "source_record": "https://zenodo.org/records/15106473",
        "source_record_version": "v4",
        "dataset_release": catalogue["release_name"].iloc[0],
        "verified_local_md5": {
            "morphology_catalogue.parquet": "79e7880d5989e05ec23205782c30025a",
            "representations_pca_100.parquet": "d007c08ccb52450d542eca13591118bf",
            "representations_pca_40.parquet": "a43e3edfe6df3ef0ad9bd10da67d3dae",
            "useful_physical_measurements.parquet": "2bdaea95a50fdddbccbff2e7b1a05996",
        },
        "target": TARGET,
        "method": "Two-stage GroupShuffleSplit grouped by catalogue tile_index",
        "seed_test": SEED_TEST,
        "seed_validation": SEED_VALIDATION,
        "requested_row_fractions": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "catalogue_rows": len(catalogue),
        "distinct_tiles": int(catalogue["tile_index"].nunique()),
        "physical_rows": len(physical),
        "physical_catalogue_object_id_overlap": len(object_id_overlap),
        "physical_extra_rows": len(physical_object_ids - catalogue_object_ids),
        "pca40_rows": len(pca40),
        "pca100_rows": len(pca100),
        "split_rows": {
            name: int((assignments["split"] == name).sum())
            for name in ("train", "validation", "test")
        },
        "split_row_fractions": {
            name: float((assignments["split"] == name).mean())
            for name in ("train", "validation", "test")
        },
        "split_tile_counts": {
            name: len(tile_sets[name]) for name in ("train", "validation", "test")
        },
        "split_csv": str(output_path.relative_to(ROOT)),
        "note": "Observed row fractions vary because tiles are indivisible groups.",
    }
    (SPLITS / "tile_split_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
