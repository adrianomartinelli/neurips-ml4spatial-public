"""Fetch the pinned inputs of a `virtues` embed config into `DATA_DIR/virtues/`.

    pixi run -e virtues python scripts/download_virtues.py \
        --dataset configs/datasets/danenberg2022breast.yaml \
        --dataset configs/datasets/normalization/log1p_standardize.yaml --embed configs/embed/virtues_sp32.yaml

The same two files as `embed`, so the pins have one definition. Needs the network and runs for
minutes (mostly the checkpoint and ESM-2): submit it as a Slurm job, a plain `sbatch` job from the
worktree (`docs/reference/virtues.md`).
"""

from jsonargparse import ArgumentParser

from ml4spatialbio.cli import parse
from ml4spatialbio.dataset import DatasetConfig
from ml4spatialbio.embed import EmbedConfig, VirtuesFeaturizer
from ml4spatialbio.paths import SporaPaths
from ml4spatialbio.settings import Settings
from ml4spatialbio.virtues_featurizer import download

parser = ArgumentParser(parser_mode="omegaconf")
# Brings `--print_config`, to check the resolved sections before a submission (docs/reference/cli.md).
parser.add_argument("--config", action="config")
parser.add_class_arguments(DatasetConfig, "dataset")
parser.add_class_arguments(EmbedConfig, "embed")


def main() -> None:
    """Parse the dataset and the virtues embed config; fetch what the featurizer reads."""
    init = parse(parser)
    if not isinstance(init.embed.featurizer, VirtuesFeaturizer):
        parser.error(f"--embed has featurizer kind {init.embed.featurizer.kind}, not virtues")
    settings = Settings()
    download(SporaPaths(data_dir=settings.data_dir, cohort=init.dataset.cohort), init.embed.featurizer, settings)


if __name__ == "__main__":
    main()
