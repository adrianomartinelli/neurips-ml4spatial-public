"""The prepared-dataset contract: its config, identity, table schemas and reader.

ADR 0002, 0003.

`prepare` writes the tables with these schemas; every later command reads them through
`PreparedDataset`, with the same schemas.
"""

from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import pandas as pd
import pandera.pandas as pa
from pandera.typing import Series
from pydantic import Field

from ml4spatialbio.artifact import read_artifact
from ml4spatialbio.identity import Config, Identity, identity_hash
from ml4spatialbio.normalization import Normalization
from ml4spatialbio.paths import Cohort, DatasetPaths
from ml4spatialbio.settings import Settings
from ml4spatialbio.tables import validate


class GroupedKFold(Config):
    """`n_folds` folds of patients; `val_fraction` of each fold's others are val."""

    kind: Literal["grouped_kfold"]
    n_folds: int = Field(ge=2)
    val_fraction: float = Field(gt=0, lt=1)
    seed: int


class Provided(Config):
    """One fold: SPORA's `test` patients; `val_fraction` of its `train` ones are val."""

    kind: Literal["provided"]
    val_fraction: float = Field(gt=0, lt=1)
    seed: int


class DatasetConfig(Config):
    """What `prepare` derives from one SPORA cohort; `configs/datasets/<cohort>.yaml`."""

    cohort: Cohort
    tile_size: int = Field(gt=0)
    exclude_channels: list[str]
    # tissues column -> values whose tissues are dropped, e.g. Cords' control pseudo-patient.
    exclude_tissues: dict[str, list[str]]
    min_foreground_fraction: float = Field(ge=0, le=1)
    # Scales with tile area (findings 38): 16 at 128 px.
    min_cells: int = Field(ge=0)
    # level -> the labels of that level that mean "not annotated" (e.g. Danenberg "None"); their
    # cells count in no class, like a null. Per level: a placeholder in one level can be a class
    # in another.
    annotation_levels: dict[str, list[str]] = Field(min_length=1)
    # Annotated cells whose cell_id is no label of the instance mask, a source defect (Cords:
    # 1371 of 5.9M): refuse the cohort, or drop them from the counts.
    cells_without_instance: Literal["refuse", "drop"]
    clinical_columns: list[str]
    split: Annotated[GroupedKFold | Provided, Field(discriminator="kind")]
    # How a raw tile becomes a model input; `prepare` computes its statistics, the variant's
    # `apply`, called by `TileDataset`, applies them. Always from a file of its own under
    # `configs/datasets/normalization/`, never in a cohort's file, so the order of the two files
    # does not matter; two datasets that differ only here have the same tiles, splits and counts.
    normalization: Normalization


def dataset_files(config: DatasetConfig) -> str:
    """The `--dataset` arguments of `config`'s committed files, for a creator hint."""
    return (
        f"--dataset configs/datasets/{config.cohort}.yaml "
        f"--dataset configs/datasets/normalization/{config.normalization.kind}.yaml"
    )


def dataset_identity(config: DatasetConfig) -> Identity:
    """The identity of the prepared dataset of `config`, which has no parents."""
    return identity_hash(config, {})


def dataset_paths(config: DatasetConfig, settings: Settings) -> DatasetPaths:
    """The paths of the prepared dataset of `config`."""
    return DatasetPaths(outputs_dir=settings.outputs_dir, dataset=config.cohort, identity=dataset_identity(config))


class Panel(pa.DataFrameModel):
    """`panel.parquet`: one row per channel in use, in the model's channel order."""

    channel_index: Series[int] = pa.Field(ge=0, unique=True)  # index into the image's channel axis
    channel_name: Series[str] = pa.Field(unique=True)
    uniprot_id: Series[str] = pa.Field(nullable=True)  # null for DNA channels

    class Config:
        """Strict columns: a column the model does not name is refused."""

        strict = True


class Tissues(pa.DataFrameModel):
    """`tissues.parquet`: one row per tissue, with the config's clinical columns.

    `image_path` is relative to `DATA_DIR`: a (channel, y, x) float32 Zarr array. Its values are
    non-negative and finite: verified on 2026-12-04 over every pixel of all four cohorts' images.
    """

    tissue_id: Series[str] = pa.Field(unique=True)
    patient_id: Series[str]
    image_path: Series[str] = pa.Field(unique=True)
    height: Series[int] = pa.Field(gt=0)
    width: Series[int] = pa.Field(gt=0)

    class Config:
        """Strict columns: a column the model does not name is refused."""

        strict = True


def tissues_schema(clinical_columns: list[str]) -> pa.DataFrameSchema:
    """`Tissues` plus the clinical columns, whose values are not checked."""
    return Tissues.to_schema().add_columns({column: pa.Column(nullable=True) for column in clinical_columns})


class Tiles(pa.DataFrameModel):
    """`tiles.parquet`: one row per tile that passed the filter.

    `tile_id` is `<tissue_id>_y<y>_x<x>`; `y`, `x` are the pixel origin of the tile.
    `num_cells` counts instances of the cell mask whose centroid is in the tile.
    """

    tile_id: Series[str] = pa.Field(unique=True)
    tissue_id: Series[str]
    y: Series[int] = pa.Field(ge=0)
    x: Series[int] = pa.Field(ge=0)
    foreground_fraction: Series[float] = pa.Field(ge=0, le=1)
    num_cells: Series[int] = pa.Field(ge=0)

    class Config:
        """Strict columns: a column the model does not name is refused."""

        strict = True


class TileCells(pa.DataFrameModel):
    """`tile_cells.parquet`: annotated cells per tile, level and class, zeros included."""

    tile_id: Series[str]
    level: Series[str]
    class_name: Series[str]
    count: Series[int] = pa.Field(ge=0)

    class Config:
        """Strict columns; one row per tile, level and class."""

        strict = True
        unique = ["tile_id", "level", "class_name"]


class Splits(pa.DataFrameModel):
    """`splits.parquet`: the split of each patient in each fold."""

    patient_id: Series[str]
    fold: Series[int] = pa.Field(ge=0)
    split: Series[str] = pa.Field(isin=["train", "val", "test"])

    class Config:
        """Strict columns; one row per patient and fold."""

        strict = True
        unique = ["patient_id", "fold"]


def normalization_schema(normalization: Normalization) -> pa.DataFrameSchema:
    """`normalization.parquet`: the statistics that `normalization.apply` uses.

    One row per fold, tissue, channel and statistic: the value for that tissue in that fold, so a
    tissue statistic (`quantile`) repeats in every fold and a fold statistic (`clip`, `mean`,
    `std`) for every tissue. The statistics are exactly `normalization.statistic_names`, and the
    grid is complete.
    """
    names = sorted(normalization.statistic_names)
    return pa.DataFrameSchema(
        {
            "fold": pa.Column(int, pa.Check.ge(0)),
            "tissue_id": pa.Column(str),
            "channel_name": pa.Column(str),
            "statistic": pa.Column(str, pa.Check.isin(names)),
            "value": pa.Column(float, pa.Check(np.isfinite)),
        },
        checks=[
            pa.Check(lambda df: sorted(df.statistic.unique()) == names, error=f"statistics are not {names}"),
            # With the unique keys, the full grid: no tissue, channel or statistic missing in a fold.
            pa.Check(
                lambda df: (
                    len(df) == df.fold.nunique() * df.tissue_id.nunique() * df.channel_name.nunique() * len(names)
                ),
                error="not one row per fold, tissue, channel and statistic",
            ),
        ],
        unique=["fold", "tissue_id", "channel_name", "statistic"],
        strict=True,
    )


class PreparedDataset:
    """The validated tables of the complete prepared dataset of a `DatasetConfig`."""

    def __init__(self, config: DatasetConfig, settings: Settings):
        self.config = config
        self.paths = dataset_paths(config, settings)
        self.data_dir = settings.data_dir
        read_artifact(
            self.paths,
            creator=f"python scripts/prepare.py {dataset_files(config)}",
        )

    def _read(self, schema: pa.DataFrameSchema, path: Path) -> pd.DataFrame:
        """The table at `path`, validated by `schema`."""
        return validate(schema, pd.read_parquet(path), path)

    def panel(self) -> pd.DataFrame:
        """The panel, validated by `Panel`."""
        return self._read(Panel.to_schema(), self.paths.panel_path)

    def tissues(self) -> pd.DataFrame:
        """The tissues with the config's clinical columns, validated by `tissues_schema`."""
        return self._read(tissues_schema(self.config.clinical_columns), self.paths.tissues_path)

    def image_path(self, image_path: str) -> Path:
        """The absolute path of a tissue's image, from its `image_path` in `tissues`."""
        return self.data_dir / image_path

    def tiles(self) -> pd.DataFrame:
        """The tiles, validated by `Tiles`."""
        return self._read(Tiles.to_schema(), self.paths.tiles_path)

    def tile_cells(self) -> pd.DataFrame:
        """The cell counts per tile, level and class, validated by `TileCells`."""
        return self._read(TileCells.to_schema(), self.paths.tile_cells_path)

    def splits(self) -> pd.DataFrame:
        """The splits, validated by `Splits`."""
        return self._read(Splits.to_schema(), self.paths.splits_path)

    def normalization(self) -> pd.DataFrame:
        """The normalization statistics, validated by `normalization_schema`.

        Of exactly the dataset's tissues, the panel's channels and the splits' folds.
        """
        table = self._read(normalization_schema(self.config.normalization), self.paths.normalization_path)
        # The schema checks a complete grid, not whose: a table missing a whole channel or fold
        # passes it and would fail later as an anonymous KeyError.
        tissues, channels = set(self.tissues().tissue_id), set(self.panel().channel_name)
        folds = set(self.splits().fold)
        assert set(table.fold) == folds, (
            f"{self.paths.normalization_path}: folds {sorted(set(table.fold))} differ from "
            f"splits.parquet: {sorted(folds)}"
        )
        assert set(table.tissue_id) == tissues, (
            f"{self.paths.normalization_path}: tissues differ from tissues.parquet: missing "
            f"{sorted(tissues - set(table.tissue_id))[:5]}, extra {sorted(set(table.tissue_id) - tissues)[:5]}"
        )
        assert set(table.channel_name) == channels, (
            f"{self.paths.normalization_path}: channels differ from panel.parquet: missing "
            f"{sorted(channels - set(table.channel_name))[:5]}, extra {sorted(set(table.channel_name) - channels)[:5]}"
        )
        return table
