"""Pretrain the MAE on one fold of a prepared dataset; the run's identity, paths.

python scripts/train.py --dataset configs/datasets/<cohort>.yaml \\
    --dataset configs/datasets/normalization/arcsinh_clip.yaml --train configs/train/base.yaml --fold 0
"""

import time
from typing import ClassVar, Literal

import lightning.pytorch as pl
import torch
from lightning.pytorch.callbacks import LearningRateMonitor
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.profilers import SimpleProfiler
from loguru import logger
from pydantic import Field, model_validator

from ml4spatialbio.artifact import refuse_occupied, write_artifact
from ml4spatialbio.dataset import DatasetConfig, PreparedDataset, dataset_identity
from ml4spatialbio.identity import Config, Identity, identity_hash
from ml4spatialbio.mae import MAE, MAEConfig, PatchWeightingOn
from ml4spatialbio.paths import RunPaths
from ml4spatialbio.settings import Settings
from ml4spatialbio.tiles import Augmentation, TileDataModule


class TrainConfig(Config):
    """What `train` runs on a fold: model, augmentation and loop (`configs/train/`)."""

    model: MAEConfig
    augmentation: Augmentation
    batch_size: int = Field(gt=0)
    seed: int
    # Steps whose checkpoint is kept besides step 0 and the final step (findings 15: a curve over
    # steps, not a selected checkpoint).
    checkpoint_steps: list[int]
    val_check_interval: int = Field(gt=0)  # steps between validation passes
    preload_processes: int = Field(gt=0)
    # Lightning's; identity, since bf16 autocast changes the numerics of every step.
    precision: Literal["32-true", "bf16-mixed"]

    _identity_exclude: ClassVar[frozenset[str]] = frozenset(
        {
            # Preload parallelism: each process writes the same pixels whichever tissues it gets,
            # and augmentation runs after the preload, so the count changes only the speed.
            "preload_processes",
            # Validation draws its masks and loader seeds from generators of its own, so the
            # training stream is the same at any interval.
            "val_check_interval",
        }
    )

    @model_validator(mode="after")
    def _steps_inside_the_run(self) -> "TrainConfig":
        """Refuse checkpoint steps that repeat, are unsorted or lie outside the run."""
        steps = self.checkpoint_steps
        assert steps == sorted(set(steps)), f"checkpoint_steps must be increasing and unique: {steps}"
        assert all(0 < step < self.model.max_steps for step in steps), (
            f"checkpoint_steps {steps} must lie strictly between 0 and max_steps={self.model.max_steps}: "
            "step 0 and the final step are always saved"
        )
        return self


class TrainRun(Config):
    """The hashed config of a run: the train section and the fold it trains on."""

    train: TrainConfig
    fold: int = Field(ge=0)


def _hashed(dataset: DatasetConfig, train: TrainConfig, fold: int) -> tuple[TrainRun, dict[str, Identity]]:
    """The config and parents that the run's identity hashes; its one definition."""
    return TrainRun(train=train, fold=fold), {"dataset": dataset_identity(dataset)}


def run_identity(dataset: DatasetConfig, train: TrainConfig, fold: int) -> Identity:
    """The identity of the run of `train` on `fold` of `dataset`."""
    return identity_hash(*_hashed(dataset, train, fold))


def run_paths(dataset: DatasetConfig, train: TrainConfig, fold: int, settings: Settings) -> RunPaths:
    """The paths of the run of `train` on `fold` of the prepared dataset of `dataset`."""
    return RunPaths(outputs_dir=settings.outputs_dir, identity=run_identity(dataset, train, fold))


class _StepCheckpoints(pl.Callback):
    """Save weights-only checkpoints at step 0, at each of `steps`, and at the end."""

    def __init__(self, paths: RunPaths, steps: list[int]):
        self.paths = paths
        self.steps = set(steps)

    def on_train_start(self, trainer: pl.Trainer, module: pl.LightningModule) -> None:
        """Save the untrained model as step 0."""
        trainer.save_checkpoint(self.paths.checkpoint_path(0), weights_only=True)

    def on_train_batch_end(self, trainer: pl.Trainer, module: pl.LightningModule, *args) -> None:
        """Save the model after a listed step or the final step."""
        # global_step counts optimizer steps and is already incremented for this batch.
        step = trainer.global_step
        if step in self.steps or step == trainer.max_steps:
            trainer.save_checkpoint(self.paths.checkpoint_path(step), weights_only=True)


def _model_and_data(
    dataset: DatasetConfig, config: TrainConfig, fold: int, settings: Settings
) -> tuple[MAE, TileDataModule]:
    """Seed, build the fold's data and model, and fit the patch weighting if it is on."""
    pl.seed_everything(config.seed)
    prepared = PreparedDataset(dataset, settings)
    data = TileDataModule(prepared, fold, config.augmentation, config.batch_size, config.preload_processes, config.seed)
    model = MAE(config.model, in_chans=len(prepared.panel()), tile_size=dataset.tile_size)
    if isinstance(config.model.patch_weighting, PatchWeightingOn):
        # Unaugmented and in a seeded random order: the statistics describe the fold's training
        # tiles as they are, and the first `num_reference_tiles` are a random sample of them.
        order = torch.randperm(len(data.train), generator=torch.Generator().manual_seed(config.seed))
        model.fit_patch_weighting(data.train[index] for index in order.split(config.batch_size))
    return model, data


def fast_dev_run(dataset: DatasetConfig, config: TrainConfig, fold: int, settings: Settings) -> None:
    """One training and one validation batch through the whole setup; writes nothing.

    The pre-flight check before a run: it builds the real data, model and patch weighting, but
    creates no run root, so it never occupies the root of the run it checks.
    """
    model, data = _model_and_data(dataset, config, fold, settings)
    trainer = pl.Trainer(fast_dev_run=True, precision=config.precision, logger=False, enable_checkpointing=False)
    pl.seed_everything(config.seed)  # as in `train`
    trainer.fit(model, data)


def train(dataset: DatasetConfig, config: TrainConfig, fold: int, settings: Settings) -> RunPaths:
    """Train the MAE of `config` on `fold` of `dataset`; return the run's paths.

    Writes the checkpoints of step 0, of `checkpoint_steps` and of the final step, the W&B files
    and the profile into the run root, then the manifest. No resume: a failed run is deleted
    and run again.
    """
    hashed = _hashed(dataset, config, fold)
    paths = RunPaths(outputs_dir=settings.outputs_dir, identity=identity_hash(*hashed))
    # Everything that can refuse (the data, the patch-weighting statistics) runs before the root exists.
    refuse_occupied(paths, *hashed)
    model, data = _model_and_data(dataset, config, fold, settings)
    with write_artifact(paths, *hashed):
        paths.logs_dir.mkdir()
        wandb = WandbLogger(
            project="ml4spatialbio", name=paths.identity, save_dir=paths.logs_dir, mode=settings.wandb_mode
        )
        profiler = SimpleProfiler()
        trainer = pl.Trainer(
            # Exactly the schedule's horizon: past it the cosine LR rises again.
            max_steps=config.model.max_steps,
            precision=config.precision,
            val_check_interval=config.val_check_interval,
            check_val_every_n_epoch=None,
            logger=wandb,
            callbacks=[_StepCheckpoints(paths, config.checkpoint_steps), LearningRateMonitor("step")],
            enable_checkpointing=False,
            profiler=profiler,
            default_root_dir=paths.root,
        )
        start = time.monotonic()
        # Seeded again: building the model drew from the global CPU generator, the correlation
        # head only in its loss variants, and the training masks come from the global generator of
        # the device. Every loss variant then starts training from one generator state, on any device.
        # Batch order and augmentation have generators of their own (`TileDataModule`).
        pl.seed_everything(config.seed)
        trainer.fit(model, data)
        seconds = time.monotonic() - start
        wandb.experiment.finish()
        paths.profile_path.write_text(profiler.summary())
        logger.info(f"{trainer.global_step} steps in {seconds:.0f} s ({trainer.global_step / seconds:.2f} steps/s)")
        if torch.cuda.is_available():
            logger.info(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    return paths
