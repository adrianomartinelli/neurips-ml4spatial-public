"""Rewrite `OUTPUTS_DIR/index.parquet` from every manifest below `OUTPUTS_DIR`.

    python scripts/collect.py

Reads only manifests, so it runs in seconds on the login node. Read the index with
`ml4spatialbio.collect.read_index`, and every eval's results with `read_metrics_view`.
"""

from jsonargparse import ArgumentParser

from ml4spatialbio.collect import collect
from ml4spatialbio.settings import Settings

# No config: the index depends on the output tree alone. The parser still gives `--help` and
# refuses stray arguments.
parser = ArgumentParser()


def main() -> None:
    """Collect the output tree of `Settings().outputs_dir`."""
    parser.parse_args()
    collect(Settings())


if __name__ == "__main__":
    main()
