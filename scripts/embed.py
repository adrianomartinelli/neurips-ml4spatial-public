"""Turn every tile of a prepared dataset into a feature table.

    python scripts/embed.py --dataset configs/datasets/danenberg2022breast.yaml \
        --dataset configs/datasets/normalization/arcsinh_clip.yaml \
        --embed configs/embed/channel_means.yaml --fold 0

The `mae` featurizer needs its training run; submit it with `scripts/submit.sh embed_gpu embed ...`,
the channel featurizers with `scripts/submit.sh embed embed ...`.
"""

from jsonargparse import ArgumentParser
from jsonargparse.typing import NonNegativeInt

from ml4spatialbio.cli import parse
from ml4spatialbio.dataset import DatasetConfig
from ml4spatialbio.embed import EmbedConfig, embed
from ml4spatialbio.settings import Settings

parser = ArgumentParser(parser_mode="omegaconf")
# Brings `--print_config`, to check the resolved sections before a submission (docs/reference/cli.md).
parser.add_argument("--config", action="config")
parser.add_class_arguments(DatasetConfig, "dataset")
parser.add_class_arguments(EmbedConfig, "embed")
parser.add_argument("--fold", type=NonNegativeInt, required=True)


def main() -> None:
    """Parse the dataset and embed sections and the fold; write the features."""
    init = parse(parser)
    embed(init.dataset, init.embed, init.fold, Settings())


if __name__ == "__main__":
    main()
