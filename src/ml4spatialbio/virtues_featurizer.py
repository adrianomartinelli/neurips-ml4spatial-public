"""The `virtues` featurizer and the download of its inputs.

VirTues (Wenckstern et al., Nature 2026; github.com/bunnelab/virtues) embeds each marker channel of
a tile with its ESM-2 protein embedding. The tile feature is the mean, over the tile's 16 x 16
patches, of the encoder's marker-agnostic patch summary tokens (512-d): spora-bench's `embed_tile`
output, pooled (findings 45: per-marker tokens never go into the feature table).

What only the `virtues` pixi environment has (fair-esm, flash-attn via VirTues' code) is imported
inside the functions that run it, so the rest of the module (the input tiles, the checkout check)
is importable and tested in the default environment.
"""

import importlib.util
import subprocess
import sys
import urllib.request
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from loguru import logger
from safetensors.torch import load_file
from torch import Tensor
from torch.utils.data import Dataset
from torchvision.transforms import v2

from ml4spatialbio.dataset import PreparedDataset
from ml4spatialbio.embed import VirtuesFeaturizer
from ml4spatialbio.normalization import Log1pStandardize
from ml4spatialbio.paths import SporaPaths, VirtuesPaths
from ml4spatialbio.settings import Settings
from ml4spatialbio.spora import SporaCohort
from ml4spatialbio.tiles import TileDataset


def verify_checkout(code_dir: Path, commit: str) -> None:
    """Refuse a checkout whose HEAD is not `commit` or that has modified files."""
    git = ["git", "-C", str(code_dir)]
    head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    status = [*git, "status", "--porcelain", "--untracked-files=no"]
    modified = subprocess.run(status, capture_output=True, text=True, check=True).stdout.strip()
    if head != commit or modified:
        raise ValueError(
            f"{code_dir} is not VirTues at {commit}: HEAD {head}, modified tracked files {modified!r}. "
            "Move it away and run scripts/download_virtues.py again."
        )


def download(spora: SporaPaths, featurizer: VirtuesFeaturizer, settings: Settings) -> None:
    """Fetch VirTues' pinned code, checkpoint, ESM-2 weights and marker sequences.

    Needs the network and runs for minutes: submit it as a Slurm job (a plain `sbatch` job from
    the worktree, no job class). Only adds: a file already there is not fetched again.
    """
    import esm
    from huggingface_hub import hf_hub_download

    paths = VirtuesPaths(data_dir=settings.data_dir)
    code_dir = paths.code_dir(featurizer.code_commit)
    if not code_dir.exists():
        # Checked out and verified beside its place, then renamed: a failed checkout never sits at
        # `code_dir`, where the next download would take it for a finished one.
        partial = paths.partial_code_dir(featurizer.code_commit)
        if partial.exists():
            raise FileExistsError(f"{partial} is left from a failed download: move it away and run again")
        subprocess.run(["git", "clone", "--quiet", "https://github.com/bunnelab/virtues.git", str(partial)], check=True)
        subprocess.run(["git", "-C", str(partial), "checkout", "--quiet", featurizer.code_commit], check=True)
        verify_checkout(partial, featurizer.code_commit)
        partial.rename(code_dir)
    verify_checkout(code_dir, featurizer.code_commit)

    weights_dir = paths.weights_dir(featurizer.weights_revision)
    for filename in ("model.safetensors", "LICENCE.md"):
        file = f"{featurizer.checkpoint}/{filename}"
        hf_hub_download("bunnelab/virtues", file, revision=featurizer.weights_revision, local_dir=weights_dir)
    torch.hub.set_dir(paths.torch_hub_dir)
    esm.pretrained.load_model_and_alphabet_hub(featurizer.esm_model)
    assert paths.esm_weights_path(featurizer.esm_model).exists(), "torch.hub stored ESM-2 elsewhere"

    for uniprot_id in SporaCohort(spora).channels().uniprot_id.dropna().unique():
        path = paths.fasta_path(uniprot_id)
        if path.exists():
            continue
        # The canonical (or isoform) sequence, from the URL VirTues' `download_fastas` uses.
        with urllib.request.urlopen(f"https://rest.uniprot.org/uniprotkb/{uniprot_id}.fasta") as response:
            fasta = response.read().decode()
        assert fasta.startswith(f">sp|{uniprot_id}|") or fasta.startswith(f">tr|{uniprot_id}|"), fasta[:200]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(fasta)


class VirtuesTiles(Dataset):
    """The tiles as VirTues' inference sees them; an item is `(tile, tile_id)`.

    spora-bench's VirTues config for SPORA cohorts loads tiles through spora_io's
    `MultiplexImagingDataset` with `quantile_clipping_log1p/uq_0.99_image`, `use_mean_std=True`,
    `filter_list=["gaussian_blur"]` and `disable_quantile_mask=False`: the `log1p_standardize`
    tile of `tiles`, then torchvision's `GaussianBlur(3, sigma=1.0)`; a channel whose quantile is 0
    in the tile's tissue is dropped for that tissue. A dropped channel is NaN here, so that tiles
    keep one shape in a batch; the featurizer leaves NaN channels out.
    """

    def __init__(self, tiles: TileDataset, channels: np.ndarray):
        self.tiles = tiles
        self.channels = channels  # positions in panel order
        self.dropped = tiles.statistics["quantile"][:, channels] == 0  # (tiles, channels)
        self.blur = v2.GaussianBlur(kernel_size=3, sigma=1.0)

    def __len__(self) -> int:
        return len(self.tiles)

    def __getitem__(self, index: int) -> tuple[Tensor, str]:
        tile, tile_id = self.tiles[index]
        x = self.blur(tile[self.channels])
        x[torch.from_numpy(self.dropped[index])] = torch.nan
        return x, tile_id


def virtues_featurizer(
    prepared: PreparedDataset, fold: int, featurizer: VirtuesFeaturizer, settings: Settings, device: torch.device
) -> tuple[VirtuesTiles, Callable[[Tensor], Tensor]]:
    """VirTues' input tiles of every tile of `prepared`, and their featurizer."""
    cohort = prepared.config.cohort
    normalization = prepared.config.normalization
    if not isinstance(normalization, Log1pStandardize):
        raise ValueError(
            f"kind: virtues takes tiles normalized as VirTues' inference does, normalization "
            f"log1p_standardize; this dataset's is {normalization.kind}: prepare and pass --dataset "
            f"configs/datasets/{cohort}.yaml --dataset configs/datasets/normalization/log1p_standardize.yaml"
        )
    missing = [module for module in ("flash_attn", "esm") if importlib.util.find_spec(module) is None]
    if missing:
        raise RuntimeError(
            f"kind: virtues needs {missing}, which only the virtues pixi environment has: submit with "
            "job class virtues (scripts/submit.sh virtues embed ...)"
        )

    panel = prepared.panel()
    with_id = panel.uniprot_id.notna().to_numpy()
    names = panel.channel_name[with_id].tolist()
    uniprot_ids = panel.uniprot_id[with_id].tolist()
    logger.info(f"channels without a UniProt id, not fed to VirTues: {panel.channel_name[~with_id].tolist()}")
    paths = VirtuesPaths(data_dir=settings.data_dir)
    code_dir = paths.code_dir(featurizer.code_commit)
    weights = paths.checkpoint_path(featurizer.weights_revision, featurizer.checkpoint)
    esm_weights = paths.esm_weights_path(featurizer.esm_model)
    inputs = [code_dir, weights, esm_weights, *(paths.fasta_path(p) for p in set(uniprot_ids))]
    absent = [str(path) for path in inputs if not path.exists()]
    if absent:
        raise FileNotFoundError(
            f"{absent} missing: submit as a plain sbatch job from the worktree: CONDA_OVERRIDE_CUDA=12 pixi run "
            f"-e virtues python scripts/download_virtues.py --dataset configs/datasets/{cohort}.yaml --dataset "
            "configs/datasets/normalization/log1p_standardize.yaml "
            "--embed <this embed file>"
        )
    verify_checkout(code_dir, featurizer.code_commit)
    # VirTues was pretrained on 128 px tiles (`data.tile_size`, enforced by its dataset); no resize.
    size = prepared.config.tile_size
    assert size == 128, f"VirTues takes 128 px tiles, the prepared dataset has {size}: prepare one at 128"

    tiles = TileDataset(prepared, fold, ("train", "val", "test"))
    dataset = VirtuesTiles(tiles, np.flatnonzero(with_id))
    tile_index, channel = np.nonzero(dataset.dropped)
    dropped = sorted(set(zip(tiles.tissue_ids[tile_index], np.array(names)[channel])))
    logger.info(f"(tissue, channel) with quantile 0, left out for that tissue as spora-bench does: {dropped}")

    import esm

    # Upstream's wheel holds no module (no `__init__.py` in `virtues/`, find rule `include =
    # ["virtues"]`); its documented install is `pip install -e .`, which puts the checkout on the
    # import path. Appended, so that it cannot shadow an installed package.
    sys.path.append(str(code_dir))
    # The checkout is source data (ART-2): no `__pycache__` written into it, which
    # `verify_checkout` would not see (untracked). VirTues' modules all load at this import.
    writes_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    from virtues.modules.multiplex_virtues import MultiplexVirtues

    sys.dont_write_bytecode = writes_bytecode

    # One embedding per distinct protein: the two HER2 clones of Danenberg share one. VirTues'
    # recipe (`virtues.utils.compute_esm_embeddings.ESMWrapper.embed`): the last layer's residue
    # representations without the BOS and EOS tokens, averaged. Without its `return_contacts=True`,
    # which only adds the contact head and stacks every attention map: 18 GiB for Ki-67's 3256
    # residues, more than an RTX 4090 has (job 35499370).
    proteins = sorted(set(uniprot_ids))
    # fair-esm's `load_model_and_alphabet_local` calls `torch.load` with torch's default
    # `weights_only=True`, which refuses the pickled argparse config in Meta's file (job 35500617).
    # The file is the one fair-esm itself fetched from Meta's URL in `download`. No contact-head
    # weights: the head is not used (fair-esm warns).
    model_data = torch.load(esm_weights, map_location="cpu", weights_only=False)
    esm_model, alphabet = esm.pretrained.load_model_and_alphabet_core(featurizer.esm_model, model_data)
    esm_model = esm_model.to(device).eval()
    convert = alphabet.get_batch_converter()
    markers = []
    for protein in proteins:
        sequence = "".join(paths.fasta_path(protein).read_text().splitlines()[1:])
        _, _, tokens = convert([(protein, sequence)])
        with torch.no_grad():
            output = esm_model(tokens.to(device), repr_layers=[esm_model.num_layers])
        markers.append(output["representations"][esm_model.num_layers][0, 1:-1].mean(0).cpu())
    del esm_model
    marker_index = torch.tensor([proteins.index(p) for p in uniprot_ids], device=device)

    # Defaults of `MultiplexVirtues` are the published architecture (`configs/base_config.yaml`).
    model = MultiplexVirtues(prior_bias_embeddings=torch.stack(markers))
    model.load_state_dict(load_file(weights))
    model = model.to(device).eval()

    def featurize(batch: Tensor) -> Tensor:
        """`(B, C, 128, 128)` tiles, NaN channels dropped -> `(B, 512)` mean patch summary."""
        keep = ~batch[:, :, 0, 0].isnan()
        # No mask, fp16 autocast: spora-bench's `SporaVirTuesWrapper.embed_tile`.
        with torch.autocast("cuda", dtype=torch.float16):
            output = model.encoder.forward_list([t[k] for t, k in zip(batch, keep)], [marker_index[k] for k in keep])
        return torch.stack(output.patch_summary_tokens).float().mean(dim=(1, 2))

    return dataset, featurize
