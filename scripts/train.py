"""Pretrain the MAE on one fold of one prepared dataset.

    python scripts/train.py --dataset configs/datasets/danenberg2022breast.yaml \
        --dataset configs/datasets/normalization/arcsinh_clip.yaml \
        --train configs/train/base.yaml [--train configs/train/corr_on.yaml] \
        [--train configs/train/patch_weighting_on.yaml] --fold 0 [--fast_dev_run true]

`--fast_dev_run true` runs one training and one validation batch and writes nothing: run it
before the real run. Submit it with `scripts/submit.sh train train ...`.
"""

from jsonargparse import ArgumentParser
from jsonargparse.typing import NonNegativeInt

from ml4spatialbio.cli import parse
from ml4spatialbio.dataset import DatasetConfig
from ml4spatialbio.settings import Settings
from ml4spatialbio.train import TrainConfig, fast_dev_run, train

parser = ArgumentParser(parser_mode="omegaconf")
# Brings `--print_config`, to check the resolved sections before a submission (docs/reference/cli.md).
parser.add_argument("--config", action="config")
parser.add_class_arguments(DatasetConfig, "dataset")
parser.add_class_arguments(TrainConfig, "train")
parser.add_argument("--fold", type=NonNegativeInt, required=True)
parser.add_argument("--fast_dev_run", type=bool, default=False)


def main() -> None:
    """Parse the dataset and train sections and the fold; train, or check the setup."""
    init = parse(parser)
    if init.fast_dev_run:
        fast_dev_run(init.dataset, init.train, init.fold, Settings())
    else:
        train(init.dataset, init.train, init.fold, Settings())


if __name__ == "__main__":
    main()
