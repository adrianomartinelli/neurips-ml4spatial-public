"""Prepare one SPORA cohort: panel, tile grid, cell counts, splits, normalization.

ADR 0003.

    python scripts/prepare.py --dataset configs/datasets/danenberg2022breast.yaml \
        --dataset configs/datasets/normalization/arcsinh_clip.yaml

Reads the whole cohort tissue by tissue, serially: submit it with `scripts/submit.sh prepare prepare ...`.
"""

from jsonargparse import ArgumentParser

from ml4spatialbio.cli import parse
from ml4spatialbio.dataset import DatasetConfig
from ml4spatialbio.prepare import prepare
from ml4spatialbio.settings import Settings

parser = ArgumentParser(parser_mode="omegaconf")
# Brings `--print_config`, to check the resolved sections before a submission (docs/reference/cli.md).
parser.add_argument("--config", action="config")
parser.add_class_arguments(DatasetConfig, "dataset")


def main() -> None:
    """Parse the dataset config and write its prepared dataset."""
    init = parse(parser)
    prepare(init.dataset, Settings())


if __name__ == "__main__":
    main()
