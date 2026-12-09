"""Score gated-attention MIL, a bag per patient, on a clinical target.

    python scripts/eval_mil.py --dataset configs/datasets/danenberg2022breast.yaml \
        --dataset configs/datasets/normalization/arcsinh_clip.yaml \
        --embed configs/embed/channel_stats.yaml --eval configs/eval/mil.yaml \
        --eval configs/eval/targets/danenberg2022breast_ERStatus.yaml --fold 0

The section `eval` is merged from its files in order: the readout file, then a target file.
Submit with `scripts/submit.sh eval eval_mil ...`.
"""

from ml4spatialbio.evals import MILConfig, run_eval
from ml4spatialbio.mil import mil

if __name__ == "__main__":
    run_eval(MILConfig, mil)
