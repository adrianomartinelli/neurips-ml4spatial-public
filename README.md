# Cross-marker correlation for masked autoencoding of multiplexed images

Code for the preprint *Cross-Marker Correlation Improves Masked Autoencoding of Multiplexed Images*.
It pretrains masked autoencoders (MAE) on imaging mass cytometry (IMC) tiles, optionally with a
cross-marker correlation loss and signal-conditional patch weighting, and evaluates the frozen
encoder on cell-type abundance regression and patient-level clinical classification.

Cohorts (from [SPORA](https://spora.bioimagearchive.org/projects/spora)):
`cords2024cancer` (lung) and `danenberg2022breast` (breast).

## Installation

Requires Linux with CUDA 12 and [pixi](https://pixi.sh).

```bash
git clone https://github.com/adrianomartinelli/neurips-ml4spatial-public.git
cd neurips-ml4spatial-public
pixi install                # default environment
pixi install -e virtues     # only for the VirTues comparison
```

On a machine without a GPU, prefix `pixi` commands with `CONDA_OVERRIDE_CUDA=12`.

## Configuration

Machine-local settings are read from `.env.shared`, then `.env`:

```bash
cp .env.example .env
```

| key | meaning |
|---|---|
| `DATA_DIR` | absolute path for raw downloads |
| `OUTPUTS_DIR` | absolute path for everything the pipeline writes |
| `WANDB_MODE` | `offline` or `online` |
| `SLURM_ACCOUNT` | any non-empty value |

Every command takes a cohort file and a normalization file:

```bash
D="--dataset configs/datasets/cords2024cancer.yaml --dataset configs/datasets/normalization/arcsinh_clip.yaml"
```

Add `--print_config` to any command to see its resolved configuration.

## Usage

The steps below run one cohort on fold 0 (folds 0-4 are available).

```bash
# 1. download the cohort into DATA_DIR
pixi run python scripts/download.py --download.cohort cords2024cancer

# 2. tile, filter, split and normalize
pixi run python scripts/prepare.py $D

# 3. pretrain the MAE (GPU)
pixi run python scripts/train.py $D --train configs/train/base.yaml --fold 0

# 4. embed every tile with the frozen encoder (GPU)
pixi run python scripts/embed.py $D --embed configs/embed/mae_base.yaml --fold 0

# 5a. cell-type abundance regression (test R^2)
pixi run python scripts/eval_ols.py $D --embed configs/embed/mae_base.yaml \
  --eval configs/eval/targets/cell_type.yaml --fold 0

# 5b. clinical classification with gated-attention MIL (macro-F1)
pixi run python scripts/eval_mil.py $D --embed configs/embed/mae_base.yaml \
  --eval configs/eval/mil.yaml --eval configs/eval/targets/cords2024cancer_cancer_type.yaml --fold 0

# 6. index all results
pixi run python scripts/collect.py
```

Read the results in Python:

```python
from ml4spatialbio.collect import read_metrics_view
from ml4spatialbio.settings import Settings

metrics = read_metrics_view(Settings())
```

### Model variants

Training overlays are added with further `--train` flags. Pass the same files to `embed` and to
each eval with `--embed.featurizer.train`, so they find the matching run.

| variant | `train.py` | `embed.py`, `eval_*.py` |
|---|---|---|
| correlation loss | `--train configs/train/corr_on.yaml` | `--embed.featurizer.train configs/train/corr_on.yaml` |
| patch weighting | `--train configs/train/patch_weighting_on.yaml` | `--embed.featurizer.train configs/train/patch_weighting_on.yaml` |
| ViT-S encoder | `--train configs/train/size/vit_small.yaml` | `--embed.featurizer.train configs/train/size/vit_small.yaml` |

For example, the correlation-loss MAE:

```bash
pixi run python scripts/train.py $D --train configs/train/base.yaml --train configs/train/corr_on.yaml --fold 0
pixi run python scripts/embed.py $D --embed configs/embed/mae_base.yaml \
  --embed.featurizer.train configs/train/corr_on.yaml --fold 0
```

### Baselines

Use these in place of `configs/embed/mae_base.yaml` in steps 4 and 5:

| baseline | `--embed` |
|---|---|
| untrained encoder | `configs/embed/mae_base_step0.yaml` |
| channel means | `configs/embed/channel_means.yaml` |
| channel correlations | `configs/embed/channel_correlations.yaml` |

### VirTues

VirTues reads a second prepared dataset of the cohort with its own normalization, and runs in the
`virtues` environment. Its weights are licensed CC BY-NC 4.0.

```bash
V="--dataset configs/datasets/cords2024cancer.yaml --dataset configs/datasets/normalization/log1p_standardize.yaml"
pixi run -e virtues python scripts/download_virtues.py $V --embed configs/embed/virtues_sp32.yaml
pixi run python scripts/prepare.py $V
pixi run -e virtues python scripts/embed.py $V --embed configs/embed/virtues_sp32.yaml --fold 0
pixi run python scripts/eval_ols.py $V --embed configs/embed/virtues_sp32.yaml \
  --eval configs/eval/targets/cell_type.yaml --fold 0
```

### Evaluation targets

| cohort | cell-type abundance | clinical (MIL) |
|---|---|---|
| `cords2024cancer` | `cell_category`, `cell_type`, `cell_type_atlas` | `cords2024cancer_cancer_type` |
| `danenberg2022breast` | `cellPhenotype` | `danenberg2022breast_Grade_merged`, `danenberg2022breast_PAM50`, `danenberg2022breast_ERStatus` |

All target files are under `configs/eval/targets/`.

## License

MIT, see [LICENSE](LICENSE).
