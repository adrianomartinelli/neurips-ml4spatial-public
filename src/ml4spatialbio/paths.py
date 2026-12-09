"""The layout below `DATA_DIR` and `OUTPUTS_DIR`, one model per shape.

PTH-1 to PTH-3.
"""

import re
from pathlib import Path
from typing import Annotated, ClassVar

from pydantic import BaseModel, ConfigDict, Field, computed_field

from ml4spatialbio.identity import Identity
from ml4spatialbio.manifest import Kind

# A SPORA cohort key, e.g. `danenberg2022breast`. The pattern also keeps a path built from it
# below its root: `../x` cannot match.
Cohort = Annotated[str, Field(pattern=r"^[a-z]+\d{4}[a-z]+$")]


class SporaPaths(BaseModel):
    """One raw SPORA cohort, `data_dir/spora/<cohort>/`; only `download` writes there.

    The layout is SPORA's (https://spora.epfl.ch/docs/io/format.html), IMC at 1.0 mpp only.
    """

    model_config = ConfigDict(extra="forbid")

    data_dir: Path
    cohort: Cohort

    @computed_field
    @property
    def root(self) -> Path:
        """The cohort's directory, `data_dir/spora/<cohort>/`."""
        return self.data_dir / "spora" / self.cohort

    @computed_field
    @property
    def channels_path(self) -> Path:
        """The channels table: one row per channel of the images."""
        return self.root / "imc" / "channels.parquet"

    @computed_field
    @property
    def tissues_path(self) -> Path:
        """The tissues table: one row per tissue and modality."""
        return self.root / "metadata" / "tissues.parquet"

    @computed_field
    @property
    def cells_path(self) -> Path:
        """The table of annotated cells."""
        return self.root / "metadata" / "cells.parquet"

    def image_path(self, tissue_id: str) -> Path:
        """The OME-Zarr group of one tissue's image."""
        return self.root / "imc" / "1_0mpp" / "images" / f"{tissue_id}.ome.zarr"

    def image_array_path(self, tissue_id: str) -> Path:
        """The full-resolution array `0` of one tissue's image group, axes (c, y, x)."""
        return self.image_path(tissue_id) / "0"

    def tissue_mask_path(self, tissue_id: str) -> Path:
        """The `.npz` of one tissue's foreground mask."""
        return self.root / "segmentations" / "1_0mpp" / "tissue_masks" / f"{tissue_id}.npz"

    def cell_instances_path(self, tissue_id: str) -> Path:
        """The `.npz` of one tissue's cell instance mask."""
        return self.root / "segmentations" / "1_0mpp" / "cell_masks" / "instances" / f"{tissue_id}.npz"


class VirtuesPaths(BaseModel):
    """VirTues' code, weights and marker inputs, `data_dir/virtues/`.

    Inputs we did not create (ADR 0005): the upstream code at a commit, the published checkpoints
    at a revision, ESM-2's weights and the UniProt sequences of the markers.
    """

    model_config = ConfigDict(extra="forbid")

    data_dir: Path

    @computed_field
    @property
    def root(self) -> Path:
        """VirTues' directory, `data_dir/virtues/`."""
        return self.data_dir / "virtues"

    def code_dir(self, commit: str) -> Path:
        """A checkout of github.com/bunnelab/virtues at `commit`."""
        assert re.fullmatch(r"[0-9a-f]{40}", commit), f"no commit hash: {commit!r}"
        return self.root / f"code-{commit}"

    def partial_code_dir(self, commit: str) -> Path:
        """Where `download` checks out `code_dir(commit)` before renaming it into place."""
        return self.code_dir(commit).with_name(f"code-{commit}.partial")

    def weights_dir(self, revision: str) -> Path:
        """Hugging Face `bunnelab/virtues` at `revision`, in the repository's own layout.

        Each checkpoint has its directory here, `model.safetensors` and `LICENCE.md` in it.
        """
        assert re.fullmatch(r"[0-9a-f]{40}", revision), f"no revision hash: {revision!r}"
        return self.root / f"weights-{revision}"

    def checkpoint_path(self, revision: str, checkpoint: str) -> Path:
        """One published checkpoint (e.g. `virtues-sp32`) of `bunnelab/virtues`."""
        return self.weights_dir(revision) / checkpoint / "model.safetensors"

    @computed_field
    @property
    def torch_hub_dir(self) -> Path:
        """torch.hub's directory, where `download` lets `fair-esm` fetch ESM-2's weights."""
        return self.root / "torch_hub"

    def esm_weights_path(self, model: str) -> Path:
        """ESM-2's weights, in torch.hub's layout (`checkpoints/<file name of the URL>`)."""
        return self.torch_hub_dir / "checkpoints" / f"{model}.pt"

    def fasta_path(self, uniprot_id: str) -> Path:
        """One marker's UniProt sequence; the id's pattern keeps the path below `root`."""
        # SPORA's UniProt accession pattern (spora_io), isoform suffix allowed.
        assert re.fullmatch(r"[OPQ][0-9][A-Z0-9]{3}[0-9](-[0-9]+)?", uniprot_id), f"no UniProt id: {uniprot_id!r}"
        return self.root / "fasta" / f"{uniprot_id}.fasta"


class OutputsPaths(BaseModel):
    """The top of `outputs_dir`: a directory per artifact kind, and the index."""

    model_config = ConfigDict(extra="forbid")

    outputs_dir: Path

    def kind_dir(self, kind: Kind) -> Path:
        """The directory of every artifact of `kind`, e.g. `outputs_dir/runs/`."""
        return self.outputs_dir / f"{kind}s"

    @computed_field
    @property
    def index_path(self) -> Path:
        """One row per complete artifact (`collect.index_schema`), rewritten by `collect`."""
        return self.outputs_dir / "index.parquet"


class ArtifactPaths(BaseModel):
    """One write-once artifact below `outputs_dir`, named by its identity.

    ADR 0004, 0005.
    """

    model_config = ConfigDict(extra="forbid")

    kind: ClassVar[Kind]

    outputs_dir: Path
    identity: Identity

    @computed_field
    @property
    def root(self) -> Path:
        """The artifact's directory, `outputs_dir/<kind>s/<identity>/`."""
        return OutputsPaths(outputs_dir=self.outputs_dir).kind_dir(self.kind) / self.identity

    @computed_field
    @property
    def manifest_path(self) -> Path:
        """The manifest; written last, so present only in a complete artifact."""
        return self.root / "manifest.json"

    @computed_field
    @property
    def partial_manifest_path(self) -> Path:
        """Where the manifest is written before it is renamed to `manifest_path`."""
        return self.root / "manifest.json.tmp"


class DatasetPaths(ArtifactPaths):
    """A prepared dataset: `outputs_dir/datasets/<dataset>/<identity>/`."""

    kind = "dataset"

    dataset: Cohort

    @computed_field
    @property
    def root(self) -> Path:
        """The dataset's directory, `outputs_dir/datasets/<dataset>/<identity>/`."""
        return OutputsPaths(outputs_dir=self.outputs_dir).kind_dir(self.kind) / self.dataset / self.identity

    @computed_field
    @property
    def panel_path(self) -> Path:
        """The channels in use (`dataset.Panel`)."""
        return self.root / "panel.parquet"

    @computed_field
    @property
    def tissues_path(self) -> Path:
        """The tissues and their image paths (`dataset.tissues_schema`)."""
        return self.root / "tissues.parquet"

    @computed_field
    @property
    def tiles_path(self) -> Path:
        """The kept tiles (`dataset.Tiles`)."""
        return self.root / "tiles.parquet"

    @computed_field
    @property
    def tile_cells_path(self) -> Path:
        """The cell counts per tile, level and class (`dataset.TileCells`)."""
        return self.root / "tile_cells.parquet"

    @computed_field
    @property
    def splits_path(self) -> Path:
        """The split of each patient in each fold (`dataset.Splits`)."""
        return self.root / "splits.parquet"

    @computed_field
    @property
    def normalization_path(self) -> Path:
        """The normalization statistics (`dataset.normalization_schema`)."""
        return self.root / "normalization.parquet"


class RunPaths(ArtifactPaths):
    """A training run: `outputs_dir/runs/<identity>/`."""

    kind = "run"

    @computed_field
    @property
    def logs_dir(self) -> Path:
        """Weights & Biases files (`logs/wandb/`)."""
        return self.root / "logs"

    @computed_field
    @property
    def profile_path(self) -> Path:
        """Lightning's simple profiler: time per training hook, data loading included."""
        return self.root / "profile.txt"

    def checkpoint_path(self, step: int) -> Path:
        """The weights-only checkpoint after `step` optimizer steps (0: untrained)."""
        return self.root / "checkpoints" / f"step_{step}.ckpt"


class EmbeddingPaths(ArtifactPaths):
    """A feature table: `outputs_dir/embeddings/<identity>/`."""

    kind = "embedding"

    @computed_field
    @property
    def features_path(self) -> Path:
        """The feature table: `tile_id` and the feature columns (`embed.features_schema`)."""
        return self.root / "features.parquet"


class EvalPaths(ArtifactPaths):
    """An eval: `outputs_dir/evals/<identity>/`."""

    kind = "eval"

    @computed_field
    @property
    def metrics_path(self) -> Path:
        """The scores of the readout and the trivial predictors (`evals.Metrics`)."""
        return self.root / "metrics.parquet"

    @computed_field
    @property
    def summary_path(self) -> Path:
        """Patients and tiles per split and excluded, the selected epoch (`evals.Summary`)."""
        return self.root / "summary.json"
