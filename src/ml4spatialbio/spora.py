"""SPORA adapter: mirror one IMC cohort, and read its tables, images and masks.

ADR 0003.

The only module that knows SPORA's layout and format (https://spora.epfl.ch/docs/io/format.html).
IMC at 1.0 mpp only.
"""

import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pandera.pandas as pa
import pyarrow.parquet as pq
import zarr
from loguru import logger
from pandera.typing import Series

from ml4spatialbio.identity import Config
from ml4spatialbio.paths import SporaPaths
from ml4spatialbio.tables import validate

# Public bucket, no credentials. The empty secret key makes rclone send unsigned requests.
REMOTE = ":s3,endpoint='https://livingobjects.ebi.ac.uk',secret_access_key=:bioimaging-01-pub/spora-submissions"


class DownloadConfig(Config):
    """Which SPORA cohort `download` mirrors."""

    cohort: str


def download(paths: SporaPaths) -> None:
    """Mirror the cohort at `paths` from SPORA's bucket into `paths.root`, without H&E.

    Only adds files: a file already below `paths.root` is never changed (ART-2), so a rerun
    completes a partial mirror.
    """
    remote = f"{REMOTE}/{paths.cohort}"
    # rclone copies nothing and exits 0 for a prefix that does not exist: check the cohort is IMC.
    listed = subprocess.run(["rclone", "lsf", f"{remote}/imc/channels.parquet"], capture_output=True, text=True)
    if listed.returncode != 0:
        raise RuntimeError(f"rclone lsf {remote}/imc/channels.parquet failed:\n{listed.stderr}")
    if listed.stdout.strip() != "channels.parquet":
        raise ValueError(f"{remote} has no imc/channels.parquet: {paths.cohort} is no SPORA IMC cohort")
    command = ["rclone", "copy", remote, str(paths.root), "--exclude", "he/**", "--ignore-existing"]
    command += ["--stats-one-line", "-v"]
    logger.info(" ".join(command))
    subprocess.run(command, check=True)


def _read(path: Path, schema: pa.DataFrameSchema) -> pd.DataFrame:
    """The columns of `schema` from the parquet at `path`, not yet validated.

    No other column is read: that is what makes the schemas strict, other columns never load.
    """
    missing = sorted(set(schema.columns) - set(pq.read_schema(path).names))
    if missing:
        raise ValueError(f"{path} has no column {missing}")
    return pd.read_parquet(path, columns=list(schema.columns))


class Channels(pa.DataFrameModel):
    """`imc/channels.parquet`: one row per channel.

    Rows are in the order of the image's channel axis.
    """

    channel_name: Series[str] = pa.Field(unique=True)
    qc_pass: Series[bool]
    uniprot_id: Series[str] = pa.Field(nullable=True)  # null for DNA channels


class Tissues(pa.DataFrameModel):
    """The IMC rows of `metadata/tissues.parquet`: one row per tissue.

    Clinical columns differ per cohort: a reader names the ones it needs.
    """

    tissue_id: Series[str] = pa.Field(unique=True)
    patient_id: Series[str]
    split: Series[str] = pa.Field(isin=["train", "test"])


class Cells(pa.DataFrameModel):
    """`metadata/cells.parquet`: one row per annotated cell.

    `cell_id` is the cell's label in the tissue's instance mask. Annotation levels differ per
    cohort: a reader names the ones it needs.
    """

    tissue_id: Series[str]
    cell_id: Series[int] = pa.Field(gt=0)

    class Config:
        """One row per cell of a tissue."""

        unique = ["tissue_id", "cell_id"]


def _with_columns(schema: pa.DataFrameSchema, columns: dict[str, pa.Column]) -> pa.DataFrameSchema:
    """`schema` plus the caller's `columns`; a name the schema has already is refused."""
    overlap = sorted(set(columns) & set(schema.columns))
    if overlap:
        raise ValueError(f"{overlap} are columns of {schema.name} already: name only extra columns")
    return schema.add_columns(columns)


class SporaCohort:
    """Validated tables, lazy images and masks of one raw SPORA IMC cohort."""

    def __init__(self, paths: SporaPaths):
        self.paths = paths

    def channels(self) -> pd.DataFrame:
        """The channels table, validated by `Channels`."""
        schema = Channels.to_schema()
        return validate(schema, _read(self.paths.channels_path, schema), self.paths.channels_path)

    def tissues(self, columns: list[str]) -> pd.DataFrame:
        """The IMC rows of the tissues, validated, with the clinical `columns` added.

        A column in `columns` that the file lacks is an error. Clinical values are not checked.
        """
        path = self.paths.tissues_path
        schema = _with_columns(Tissues.to_schema(), {column: pa.Column(nullable=True) for column in columns})
        # One row per tissue and modality: Cords also has H&E rows.
        tissues = _read(path, schema.add_columns({"modality": pa.Column(str)}))
        tissues = tissues[tissues.modality == "imc"].drop(columns="modality").reset_index(drop=True)
        if tissues.empty:
            raise ValueError(f"{path} has no row with modality imc")
        return validate(schema, tissues, path)

    def cells(self, levels: list[str]) -> pd.DataFrame:
        """The cells, validated by `Cells`, with the annotation `levels` as string columns.

        A level the file lacks is an error. Null annotations are kept: Jackson has some, and
        `prepare` decides what they mean.
        """
        schema = _with_columns(Cells.to_schema(), {level: pa.Column(str, nullable=True) for level in levels})
        return validate(schema, _read(self.paths.cells_path, schema), self.paths.cells_path)

    def image(self, tissue_id: str) -> zarr.Array:
        """The (c, y, x) float32 image of one tissue, lazy.

        Channel i is row i of `channels`.

        The OME `omero` channel labels are not read: a pixel check on Danenberg shows the axis
        follows `channels.parquet`, while its OME labels swap the two HER2 clones and call HLA-ABC
        (channel 34) `HLA-DR (V2)`.
        """
        path = self.paths.image_path(tissue_id)
        group = zarr.open_group(path, mode="r")
        if "ome" not in group.attrs:
            raise ValueError(f"{path} has no `ome` attribute: no OME-Zarr image")
        axes = [axis["name"] for axis in group.attrs["ome"]["multiscales"][0]["axes"]]
        image = group["0"]
        if axes != ["c", "y", "x"]:
            raise ValueError(f"{path}: axes {axes}, expected c, y, x")
        if image.dtype != np.float32:
            raise ValueError(f"{path}: dtype {image.dtype}, expected float32")
        num_channels = len(self.channels())
        if image.shape[0] != num_channels:
            raise ValueError(f"{path}: {image.shape[0]} channels, {self.paths.channels_path} has {num_channels}")
        return image

    def _mask(self, path: Path, tissue_id: str) -> np.ndarray:
        """The `mask` array of the `.npz` at `path`.

        Checked to match the (y, x) shape of the tissue's image.
        """
        npz = np.load(path)
        if "mask" not in npz.files:
            raise ValueError(f"{path} has no array `mask`, only {npz.files}")
        mask = npz["mask"]
        shape = self.image(tissue_id).shape[1:]
        if mask.shape != shape:
            raise ValueError(f"{path}: mask shape {mask.shape}, image (y, x) is {shape}")
        return mask

    def tissue_mask(self, tissue_id: str) -> np.ndarray:
        """The boolean (y, x) foreground mask of one tissue."""
        path = self.paths.tissue_mask_path(tissue_id)
        mask = self._mask(path, tissue_id)
        if mask.dtype != np.bool_:
            raise ValueError(f"{path}: dtype {mask.dtype}, expected bool")
        return mask

    def cell_instances(self, tissue_id: str) -> np.ndarray:
        """The (y, x) cell instance mask of one tissue.

        0 is background; any other value is a cell's label.

        In Danenberg every `cell_id` of `cells` is a label here, but not every label has a row in
        `cells` (unannotated cells); `prepare` checks the direction it relies on.
        """
        path = self.paths.cell_instances_path(tissue_id)
        mask = self._mask(path, tissue_id)
        # Danenberg stores uint16, Meyer and Jackson int64.
        if mask.dtype.kind not in "iu" or mask.min() < 0:
            raise ValueError(f"{path}: dtype {mask.dtype}, minimum {mask.min()}; expected integer labels >= 0")
        return mask
