"""`prepare`: one SPORA cohort in, one prepared dataset (tables only) out.

ADR 0003, 0007.

Tissues are processed one at a time: the cohort's pixels are never in memory at once.
"""

from typing import NamedTuple

import numpy as np
import pandas as pd
from loguru import logger

from ml4spatialbio import dataset
from ml4spatialbio.artifact import refuse_occupied, write_artifact
from ml4spatialbio.dataset import DatasetConfig, GroupedKFold, Provided, dataset_paths
from ml4spatialbio.normalization import ArcsinhSample, Log1pMoments
from ml4spatialbio.paths import DatasetPaths, SporaPaths
from ml4spatialbio.settings import Settings
from ml4spatialbio.spora import SporaCohort
from ml4spatialbio.tables import validate


def cell_tiles(instances: np.ndarray, tile_size: int) -> pd.DataFrame:
    """The grid tile (`row`, `col`) that holds the centroid of each instance label.

    Pixel (i, j) covers [i, i + 1) x [j, j + 1), so a centroid is the mean pixel index plus 0.5.
    A centroid in the margin below or right of the last full tile gets a row or col outside the grid.
    """
    labels, inverse, sizes = np.unique(instances, return_inverse=True, return_counts=True)
    ys, xs = np.indices(instances.shape)
    centroid_y = np.bincount(inverse.ravel(), weights=ys.ravel()) / sizes + 0.5
    centroid_x = np.bincount(inverse.ravel(), weights=xs.ravel()) / sizes + 0.5
    cells = pd.DataFrame({"cell_id": labels, "row": centroid_y // tile_size, "col": centroid_x // tile_size}).astype(
        {"row": int, "col": int}
    )
    return cells[cells.cell_id != 0].reset_index(drop=True)


class TissueResult(NamedTuple):
    """What one tissue contributes to the prepared dataset."""

    height: int
    width: int
    tiles: pd.DataFrame
    tile_cells: pd.DataFrame
    normalization: np.ndarray | ArcsinhSample | Log1pMoments  # `config.normalization.contribution`
    # grid tiles: total, below `min_foreground_fraction`, below `min_cells`, both
    counts: tuple[int, int, int, int]
    # cells whose cell_id is no instance label, dropped under `cells_without_instance: drop`
    dropped_cells: int


def prepare_tissue(
    cohort: SporaCohort,
    config: DatasetConfig,
    channel_index: list[int],
    classes: dict[str, list[str]],
    tissue_id: str,
    cells: pd.DataFrame,
) -> TissueResult:
    """Grid, filter and count one tissue's cells; its normalization contribution.

    `cells` are the tissue's annotated cells, placeholder labels already null; `classes` gives
    each level's classes, so that every kept tile has a count for each (zero included).
    """
    size = config.tile_size
    foreground = cohort.tissue_mask(tissue_id)
    instances = cohort.cell_instances(tissue_id)
    height, width = foreground.shape
    rows, cols = height // size, width // size

    fraction = foreground[: rows * size, : cols * size].reshape(rows, size, cols, size).mean(axis=(1, 3))
    centroids = cell_tiles(instances, size)
    in_grid = centroids[(centroids.row < rows) & (centroids.col < cols)]
    num_cells = np.zeros((rows, cols), dtype=int)
    np.add.at(num_cells, (in_grid.row.to_numpy(), in_grid.col.to_numpy()), 1)

    grid_row, grid_col = np.indices((rows, cols))
    tiles = pd.DataFrame(
        {
            "tile_id": [f"{tissue_id}_y{r * size}_x{c * size}" for r, c in zip(grid_row.ravel(), grid_col.ravel())],
            "tissue_id": tissue_id,
            "y": grid_row.ravel() * size,
            "x": grid_col.ravel() * size,
            "foreground_fraction": fraction.ravel(),
            "num_cells": num_cells.ravel(),
        }
    )
    low_foreground = tiles.foreground_fraction < config.min_foreground_fraction
    few_cells = tiles.num_cells < config.min_cells
    counts = (len(tiles), int(low_foreground.sum()), int(few_cells.sum()), int((low_foreground & few_cells).sum()))
    tiles = tiles[~low_foreground & ~few_cells].reset_index(drop=True)

    unknown = sorted(set(cells.cell_id) - set(centroids.cell_id))
    if unknown and config.cells_without_instance == "refuse":
        raise ValueError(
            f"{cohort.paths.cells_path}: {len(unknown)} cell_id of {tissue_id} are no label of "
            f"{cohort.paths.cell_instances_path(tissue_id)}, e.g. {unknown[:5]}"
        )
    located = cells.merge(centroids, on="cell_id")  # inner: drops the unknown cells
    cell_tile = pd.Series([f"{tissue_id}_y{r * size}_x{c * size}" for r, c in zip(located.row, located.col)])
    tile_ids = pd.Categorical(cell_tile, categories=tiles.tile_id)  # cells outside kept tiles become NaN
    tile_cells = pd.concat(
        [
            pd.DataFrame({"tile_id": tile_ids, "class_name": pd.Categorical(located[level], categories=names)})
            .groupby(["tile_id", "class_name"], observed=False)
            .size()
            .rename("count")
            .reset_index()
            .assign(level=level)
            for level, names in classes.items()
        ]
    ).astype({"tile_id": str, "class_name": str})

    image = cohort.image(tissue_id).oindex[channel_index, :, :]  # one copy, panel channels only
    # The tissues contract (`dataset.Tissues`): normalization has no lower clip, and VirTues' NaN
    # marks a dropped channel, so a negative or non-finite count would pass unseen.
    if (bad := ~np.isfinite(image) | (image < 0)).any():
        c, y, x = np.argwhere(bad)[0]
        channel = cohort.channels().channel_name[channel_index[c]]
        raise ValueError(
            f"{cohort.paths.image_path(tissue_id)}: channel {channel} is {image[c, y, x]} at (y {y}, x {x}), "
            f"one of {int(bad.sum())} negative or non-finite values; the tissues contract needs counts >= 0"
        )
    return TissueResult(
        height,
        width,
        tiles,
        tile_cells[["tile_id", "level", "class_name", "count"]],
        config.normalization.contribution(image, foreground, tissue_id),
        counts,
        len(unknown),
    )


def split_patients(tissues: pd.DataFrame, split: GroupedKFold | Provided) -> pd.DataFrame:
    """The split of each patient of `tissues` (`patient_id`, SPORA's `split`) per fold.

    `grouped_kfold` deals the sorted, then shuffled patients into `n_folds` test sets. `provided`
    has one fold whose test set is SPORA's `test` patients. In either, `val_fraction` (rounded) of
    a fold's other patients are validation. Sorting first makes the result independent of row
    order (findings 7).
    """
    patients = np.sort(tissues.patient_id.unique())
    rng = np.random.default_rng(split.seed)
    if isinstance(split, Provided):
        per_patient = tissues.groupby("patient_id").split
        conflicting = per_patient.nunique()[lambda n: n > 1]
        if not conflicting.empty:
            raise ValueError(f"split provided: patients with tissues in train and test: {conflicting.index.tolist()}")
        test_sets = [per_patient.first().index[per_patient.first() == "test"].to_numpy()]
    else:
        test_sets = np.array_split(rng.permutation(patients), split.n_folds)
    folds = []
    for fold, test in enumerate(test_sets):
        rest = np.setdiff1d(patients, test)
        num_val = round(split.val_fraction * len(rest))
        if not 0 < num_val < len(rest):
            raise ValueError(f"fold {fold}: val_fraction {split.val_fraction} of {len(rest)} patients is {num_val}")
        val = rng.permutation(rest)[:num_val]
        assignment = pd.Series("train", index=patients)
        assignment[test], assignment[val] = "test", "val"
        folds.append(pd.DataFrame({"patient_id": patients, "fold": fold, "split": assignment.to_numpy()}))
    return pd.concat(folds, ignore_index=True)


def prepare(config: DatasetConfig, settings: Settings) -> DatasetPaths:
    """Write the prepared dataset of `config` and return its paths.

    Every table is computed and validated before the artifact root is created, so a cohort that
    breaks a rule leaves nothing behind.
    """
    paths = dataset_paths(config, settings)
    refuse_occupied(paths, config, {})
    spora = SporaPaths(data_dir=settings.data_dir, cohort=config.cohort)
    cohort = SporaCohort(spora)

    channels = cohort.channels()
    unknown = sorted(set(config.exclude_channels) - set(channels.channel_name))
    if unknown:
        raise ValueError(f"exclude_channels {unknown} are not in {spora.channels_path}")
    in_use = channels.qc_pass & ~channels.channel_name.isin(config.exclude_channels)
    panel = pd.DataFrame(
        {
            "channel_index": np.flatnonzero(in_use),
            "channel_name": channels.channel_name[in_use].to_numpy(),
            "uniprot_id": channels.uniprot_id[in_use].to_numpy(),
        }
    )

    raw = cohort.tissues(sorted(set(config.clinical_columns) | set(config.exclude_tissues)))
    all_tissues = set(raw.tissue_id)
    excluded = pd.Series(False, index=raw.index)
    for column, values in config.exclude_tissues.items():
        for value in values:
            matches = raw[column] == value
            if not matches.any():
                raise ValueError(f"exclude_tissues: no IMC tissue of {spora.tissues_path} has {column} == {value!r}")
            excluded |= matches
    raw = raw[~excluded].sort_values("tissue_id").reset_index(drop=True)
    logger.info(f"{len(raw)} tissues of {raw.patient_id.nunique()} patients, {int(excluded.sum())} excluded")

    levels = list(config.annotation_levels)
    cells = cohort.cells(levels)
    stray = sorted(set(cells.tissue_id) - all_tissues)
    if stray:
        raise ValueError(f"{spora.cells_path} has cells of tissues that are no IMC tissue: {stray[:5]}")
    # Classes and placeholders are judged on the included tissues only: a class seen only in
    # excluded tissues would otherwise become a target that is zero everywhere.
    cells = cells[cells.tissue_id.isin(raw.tissue_id)].reset_index(drop=True)
    classes = {}
    for level, placeholders in config.annotation_levels.items():
        absent = sorted(set(placeholders) - set(cells[level].dropna()))
        if absent:
            raise ValueError(f"annotation_levels: {absent} occur in no included cell of {spora.cells_path} {level}")
        cells[level] = cells[level].mask(cells[level].isin(placeholders))
        logger.info(
            f"{level}: {cells[level].isna().sum()} of {len(cells)} included cells have no class (null or placeholder)"
        )
        classes[level] = sorted(cells[level].dropna().unique())
        if not classes[level]:
            raise ValueError(f"annotation_levels: {level} has no annotated cell in the included tissues")
    cells_of = dict(tuple(cells.groupby("tissue_id")))
    without_cells = sorted(set(raw.tissue_id) - set(cells_of))
    if without_cells:
        raise ValueError(f"{spora.cells_path} has no cell of tissues {without_cells[:5]}")

    splits = split_patients(raw, config.split)
    channel_index = panel.channel_index.tolist()
    results = {t: prepare_tissue(cohort, config, channel_index, classes, t, cells_of[t]) for t in raw.tissue_id}

    total, low_foreground, few_cells, both = np.sum([r.counts for r in results.values()], axis=0)
    tiles = pd.concat([r.tiles for r in results.values()], ignore_index=True)
    dropped = [r.dropped_cells for r in results.values()]
    if config.cells_without_instance == "drop":
        logger.info(
            f"cells_without_instance drop: {sum(dropped)} cells of {sum(d > 0 for d in dropped)} tissues "
            f"have no instance label and are not counted"
        )
    logger.info(
        f"{len(tiles)} of {total} tiles kept; below min_foreground_fraction {low_foreground}, "
        f"below min_cells {few_cells}, both {both}"
    )
    tissues = raw[["tissue_id", "patient_id", *config.clinical_columns]].assign(
        image_path=[str(spora.image_array_path(t).relative_to(settings.data_dir)) for t in raw.tissue_id],
        height=[results[t].height for t in raw.tissue_id],
        width=[results[t].width for t in raw.tissue_id],
    )
    contributions = {t: r.normalization for t, r in results.items()}
    channels = panel.channel_name.tolist()
    frames = []
    for fold, fold_splits in splits.groupby("fold"):
        # Logged first, so that a variant's refusal (a channel without signal) names its fold.
        logger.info(f"fold {fold}: {config.normalization.kind} statistics")
        train_patients = fold_splits.patient_id[fold_splits.split == "train"]
        train = raw.tissue_id[raw.patient_id.isin(train_patients)].tolist()
        for statistic, values in config.normalization.statistics(contributions, train, channels).items():
            wide = pd.DataFrame(values, columns=channels).assign(tissue_id=list(contributions))
            long = wide.melt(id_vars="tissue_id", var_name="channel_name", value_name="value")
            frames.append(long.assign(fold=fold, statistic=statistic))
    statistics = pd.concat(frames, ignore_index=True)[["fold", "tissue_id", "channel_name", "statistic", "value"]]
    tables = [
        (dataset.Panel.to_schema(), panel, paths.panel_path),
        (dataset.tissues_schema(config.clinical_columns), tissues, paths.tissues_path),
        (dataset.Tiles.to_schema(), tiles, paths.tiles_path),
        (
            dataset.TileCells.to_schema(),
            pd.concat([r.tile_cells for r in results.values()], ignore_index=True),
            paths.tile_cells_path,
        ),
        (dataset.Splits.to_schema(), splits, paths.splits_path),
        (
            dataset.normalization_schema(config.normalization),
            statistics,
            paths.normalization_path,
        ),
    ]
    tables = [(validate(schema, table, path), path) for schema, table, path in tables]
    with write_artifact(paths, config, parents={}):
        for table, path in tables:
            table.to_parquet(path, index=False)
    return paths
