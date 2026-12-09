"""Score closed-form least squares on a cell-type target of one feature table.

    python scripts/eval_ols.py --dataset configs/datasets/danenberg2022breast.yaml \
        --dataset configs/datasets/normalization/arcsinh_clip.yaml \
        --embed configs/embed/channel_stats.yaml --eval configs/eval/targets/cell_type_atlas.yaml --fold 0

The section `eval` is merged from its files in order: the readout file (none for `ols`), then a
target file. Submit with `scripts/submit.sh eval eval_ols ...`.
"""

from ml4spatialbio.evals import OlsConfig, run_eval
from ml4spatialbio.readouts import ols

if __name__ == "__main__":
    run_eval(OlsConfig, ols)
