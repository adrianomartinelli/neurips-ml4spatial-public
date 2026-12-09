"""Mirror one SPORA IMC cohort into `DATA_DIR/spora/<cohort>/`, its only writer.

    python scripts/download.py --download.cohort danenberg2022breast

Runs for hours on a large cohort: submit it as a Slurm job.
"""

from jsonargparse import ArgumentParser

from ml4spatialbio.cli import parse
from ml4spatialbio.paths import SporaPaths
from ml4spatialbio.settings import Settings
from ml4spatialbio.spora import DownloadConfig, download

parser = ArgumentParser(parser_mode="omegaconf")
# Brings `--print_config`, to check the resolved sections before a submission (docs/reference/cli.md).
parser.add_argument("--config", action="config")
parser.add_class_arguments(DownloadConfig, "download")


def main() -> None:
    """Parse the cohort and mirror it."""
    init = parse(parser)
    download(SporaPaths(data_dir=Settings().data_dir, cohort=init.download.cohort))


if __name__ == "__main__":
    main()
