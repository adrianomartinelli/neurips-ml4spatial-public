"""Turn every tile of a prepared dataset into a feature table (ADR 0006).

    python scripts/embed.py --dataset configs/datasets/<cohort>.yaml \\
        --dataset configs/datasets/normalization/arcsinh_clip.yaml --embed configs/embed/<name>.yaml --fold 0

`embed` is the only place that turns tiles into features. Evals read the table through
`read_features` with the same schema that `embed` wrote it with (ADR 0002).
"""

from collections.abc import Callable
from typing import Annotated, ClassVar, Literal

import numpy as np
import pandas as pd
import pandera.pandas as pa
import torch
from loguru import logger
from pydantic import Field, model_validator
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from ml4spatialbio.artifact import read_artifact, refuse_occupied, write_artifact
from ml4spatialbio.dataset import DatasetConfig, PreparedDataset, dataset_files, dataset_identity
from ml4spatialbio.identity import Config, Identity, identity_hash
from ml4spatialbio.mae import MAE
from ml4spatialbio.paths import EmbeddingPaths
from ml4spatialbio.settings import Settings
from ml4spatialbio.tables import validate
from ml4spatialbio.tiles import TileDataset
from ml4spatialbio.train import TrainConfig, run_identity, run_paths


class MAEFeaturizer(Config):
    """`MAE.embed` of the run of `train` on the fold, at checkpoint `step`."""

    kind: Literal["mae"]
    train: TrainConfig
    # 0 is the untrained encoder; "final" is `train.model.max_steps`, which has this one name so
    # that one checkpoint has one identity.
    step: int | Literal["final"]

    @model_validator(mode="after")
    def _step_is_saved(self) -> "MAEFeaturizer":
        """Refuse an unsaved step, and the final step by its number."""
        if self.step == self.train.model.max_steps:
            raise ValueError(f"step {self.step} is the final step (max_steps): write step: final")
        saved = [0, *self.train.checkpoint_steps]
        if self.step != "final" and self.step not in saved:
            raise ValueError(
                f"step {self.step} has no checkpoint: a run saves steps {saved} and final. Add it to "
                "checkpoint_steps of the train config and train that run: python scripts/train.py"
            )
        return self


def checkpoint_step(step: int | Literal["final"], max_steps: int) -> int:
    """The number of the checkpoint `step` names: `max_steps` for "final"."""
    return max_steps if step == "final" else step


class ChannelMeans(Config):
    """Per channel, the mean of the normalized tile: C features."""

    kind: Literal["channel_means"]


class ChannelStds(Config):
    """Per channel, the unbiased std of the normalized tile: C features."""

    kind: Literal["channel_stds"]


class ChannelCorrelations(Config):
    """The channels' Pearson correlations, upper triangle: C(C-1)/2 features.

    Row by row, above the diagonal. The statistic that L_corr supervises (findings 5). A channel
    constant in a tile has no correlation: the feature schema refuses the non-finite value.
    """

    kind: Literal["channel_correlations"]


class ChannelStats(Config):
    """Means, stds and correlations, in this order: 2C + C(C-1)/2 features.

    This baseline holds what the correlation head is trained on, and each single statistic is a
    featurizer of its own, so their shares of a score can be told apart.
    """

    kind: Literal["channel_stats"]


# A commit or revision hash, full length.
Sha = Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]


class VirtuesFeaturizer(Config):
    """VirTues' patch summary tokens, averaged over the tile's patches: 512 features.

    The published `checkpoint` on the tile's channels that have a UniProt id, of a prepared dataset
    whose normalization is `log1p_standardize`, blurred as spora-bench feeds VirTues
    (`ml4spatialbio.virtues_featurizer`). Every external input is a field, so a new pin is a new
    identity. Runs in the `virtues` pixi environment (job class `virtues`) on a GPU of sm_80 or
    newer.
    """

    kind: Literal["virtues"]
    code_commit: Sha  # github.com/bunnelab/virtues
    weights_revision: Sha  # huggingface.co/bunnelab/virtues
    # The only checkpoint run so far (CC BY-NC 4.0, the README's choice for academic use).
    checkpoint: Literal["virtues-sp32"]
    # The ESM-2 model of the marker embeddings; the published weights were trained with it.
    esm_model: Literal["esm2_t30_150M_UR50D"]


Featurizer = Annotated[
    MAEFeaturizer | ChannelMeans | ChannelStds | ChannelCorrelations | ChannelStats | VirtuesFeaturizer,
    Field(discriminator="kind"),
]


class EmbedConfig(Config):
    """The featurizer of `embed`, and how fast it runs; `configs/embed/`."""

    featurizer: Featurizer
    batch_size: int = Field(gt=0)
    num_workers: int = Field(ge=0)

    _identity_exclude: ClassVar[frozenset[str]] = frozenset(
        {
            # Every tile is featurized alone: no augmentation, eval mode, no statistic across a batch.
            "batch_size",
            # Data loading parallelism; tiles are read without randomness and kept in their order.
            "num_workers",
        }
    )


class EmbeddingRun(Config):
    """The hashed config of an embedding: the embed section and the fold."""

    embed: EmbedConfig
    fold: int = Field(ge=0)


def _hashed(dataset: DatasetConfig, embed: EmbedConfig, fold: int) -> tuple[EmbeddingRun, dict[str, Identity]]:
    """The config and parents that the features' identity hashes; its one definition.

    The parents are the dataset and, for `mae`, the run the features come from.
    """
    parents = {"dataset": dataset_identity(dataset)}
    if isinstance(embed.featurizer, MAEFeaturizer):
        parents["run"] = run_identity(dataset, embed.featurizer.train, fold)
    return EmbeddingRun(embed=embed, fold=fold), parents


def embedding_identity(dataset: DatasetConfig, embed: EmbedConfig, fold: int) -> Identity:
    """The identity of the features of `embed` on `fold` of `dataset`."""
    return identity_hash(*_hashed(dataset, embed, fold))


def embedding_paths(dataset: DatasetConfig, embed: EmbedConfig, fold: int, settings: Settings) -> EmbeddingPaths:
    """The paths of the features of `embed` on `fold` of `dataset`."""
    return EmbeddingPaths(outputs_dir=settings.outputs_dir, identity=embedding_identity(dataset, embed, fold))


FEATURE_COLUMN = "feature_{}"


def features_schema(tile_ids: pd.Series) -> pa.DataFrameSchema:
    """The schema of `features.parquet`: `tile_id` and float32 feature columns.

    The feature columns are `feature_0` .. `feature_<D-1>`, finite. `tile_ids` are the tiles of
    the prepared dataset (all splits); the table has each exactly once.
    """
    expected = set(tile_ids)

    def covers_every_tile(df: pd.DataFrame) -> bool:
        return len(df) == len(expected) and set(df.tile_id) == expected

    def numbered_in_order(df: pd.DataFrame) -> bool:
        return list(df.columns[1:]) == [FEATURE_COLUMN.format(i) for i in range(df.shape[1] - 1)]

    return pa.DataFrameSchema(
        {
            "tile_id": pa.Column(str, unique=True),
            r"^feature_\d+$": pa.Column(np.float32, pa.Check(np.isfinite), regex=True),
        },
        checks=[pa.Check(covers_every_tile), pa.Check(numbered_in_order)],
        strict=True,
    )


def read_features(dataset: DatasetConfig, embed: EmbedConfig, fold: int, settings: Settings) -> pd.DataFrame:
    """The validated feature table of `embed` on `fold` of `dataset`.

    The only way an eval gets features (ADR 0006). A missing or incomplete embedding is an error
    that names the command to create it.
    """
    paths = embedding_paths(dataset, embed, fold, settings)
    read_artifact(
        paths,
        creator=f"python scripts/embed.py {dataset_files(dataset)} "
        f"--embed <the embed file of this config> --fold {fold}, then for a loss-variant run "
        "each train overlay of the run as --embed.featurizer.train <overlay file>",
    )
    tiles = PreparedDataset(dataset, settings).tiles()
    return validate(features_schema(tiles.tile_id), pd.read_parquet(paths.features_path), paths.features_path)


def channel_means(tiles: Tensor) -> Tensor:
    """`(B, C, H, W)` -> `(B, C)`: each channel's mean over the tile."""
    return tiles.flatten(2).mean(dim=2)


def channel_stds(tiles: Tensor) -> Tensor:
    """`(B, C, H, W)` -> `(B, C)`: each channel's unbiased std over the tile."""
    return tiles.flatten(2).std(dim=2)


def channel_correlations(tiles: Tensor) -> Tensor:
    """`(B, C, H, W)` -> `(B, C(C-1)/2)`: the upper triangle of the correlation matrix."""
    pixels = tiles.flatten(2)
    centred = pixels - pixels.mean(dim=2, keepdim=True)
    scale = centred.pow(2).sum(dim=2).sqrt()
    corr = torch.einsum("bcn,bdn->bcd", centred, centred) / (scale[:, :, None] * scale[:, None, :])
    upper = torch.triu_indices(tiles.shape[1], tiles.shape[1], offset=1)
    return corr[:, upper[0], upper[1]]


def channel_stats(tiles: Tensor) -> Tensor:
    """`(B, C, H, W)` -> `(B, 2C + C(C-1)/2)`: the statistics of `ChannelStats`."""
    return torch.cat([channel_means(tiles), channel_stds(tiles), channel_correlations(tiles)], dim=1)


# The featurizers that are a function of the normalized tile alone; they run on the CPU.
CHANNEL_FUNCTIONS: dict[type[Config], Callable[[Tensor], Tensor]] = {
    ChannelMeans: channel_means,
    ChannelStds: channel_stds,
    ChannelCorrelations: channel_correlations,
    ChannelStats: channel_stats,
}


def _featurizer(
    prepared: PreparedDataset, embed: EmbedConfig, fold: int, settings: Settings, device: torch.device
) -> tuple[Dataset, Callable[[Tensor], Tensor]]:
    """The featurizer's input tiles (every tile, in table order) and its function.

    An item of the tiles is `(tile, tile_id)`; the function maps a batch of tiles to features.
    """
    dataset = prepared.config
    featurizer = embed.featurizer
    if isinstance(featurizer, VirtuesFeaturizer):
        # Imported here: it imports this module, and what it runs (flash-attn, fair-esm, VirTues'
        # code) exists only in the `virtues` pixi environment; the other featurizers need none of it.
        from ml4spatialbio.virtues_featurizer import virtues_featurizer

        return virtues_featurizer(prepared, fold, featurizer, settings, device)
    tiles = TileDataset(prepared, fold, ("train", "val", "test"))
    if type(featurizer) in CHANNEL_FUNCTIONS:
        return tiles, CHANNEL_FUNCTIONS[type(featurizer)]
    run = run_paths(dataset, featurizer.train, fold, settings)
    read_artifact(
        run,
        creator=f"python scripts/train.py {dataset_files(dataset)} "
        f"--train configs/train/base.yaml [--train <overlay file> for a loss variant] --fold {fold}",
    )
    step = checkpoint_step(featurizer.step, featurizer.train.model.max_steps)
    # Built from the train config that the run's identity pins, so only the weights come from the
    # checkpoint; strict loading refuses weights of another architecture or loss switch.
    model = MAE(featurizer.train.model, in_chans=len(prepared.panel()), tile_size=dataset.tile_size)
    model.load_state_dict(torch.load(run.checkpoint_path(step), map_location="cpu", weights_only=True)["state_dict"])
    return tiles, model.to(device).eval().embed


def device_for(featurizer: Featurizer) -> torch.device:
    """The device `featurizer` runs on: the CPU for the channel featurizers, else CUDA.

    No fallback to the CPU: no artifact records its device, so a model job sent to a node without
    a GPU is refused here, not run there.
    """
    if type(featurizer) in CHANNEL_FUNCTIONS:
        return torch.device("cpu")
    if not torch.cuda.is_available():
        job_class = "virtues" if isinstance(featurizer, VirtuesFeaturizer) else "embed_gpu"
        raise RuntimeError(f"kind: {featurizer.kind} needs a GPU: submit with job class {job_class}")
    return torch.device("cuda")


def embed(dataset: DatasetConfig, config: EmbedConfig, fold: int, settings: Settings) -> EmbeddingPaths:
    """Write the features of every tile of `dataset`; return their paths.

    Unaugmented tiles in the tiles table's order, normalized by the dataset's normalization with
    `fold`'s statistics, featurized on the featurizer's device (`device_for`). Everything is
    computed before the embedding root is created.
    """
    hashed = _hashed(dataset, config, fold)
    paths = EmbeddingPaths(outputs_dir=settings.outputs_dir, identity=identity_hash(*hashed))
    refuse_occupied(paths, *hashed)
    device = device_for(config.featurizer)
    prepared = PreparedDataset(dataset, settings)
    tiles, featurize = _featurizer(prepared, config, fold, settings, device)
    loader = DataLoader(tiles, config.batch_size, num_workers=config.num_workers)
    features, tile_ids = [], []
    with torch.inference_mode():
        for batch, ids in loader:
            features.append(featurize(batch.to(device)).cpu().numpy())
            tile_ids.extend(ids)
    values = np.concatenate(features)
    table = pd.DataFrame(values, columns=[FEATURE_COLUMN.format(i) for i in range(values.shape[1])])
    table.insert(0, "tile_id", tile_ids)
    table = validate(features_schema(prepared.tiles().tile_id), table, paths.features_path)
    logger.info(f"{len(table)} tiles x {values.shape[1]} features")

    with write_artifact(paths, *hashed):
        table.to_parquet(paths.features_path, index=False)
    return paths
