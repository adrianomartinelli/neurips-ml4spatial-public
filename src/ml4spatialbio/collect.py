"""The index of every complete artifact, and the results view.

    python scripts/collect.py

`collect` reads every `manifest.json` below `OUTPUTS_DIR` and rewrites `index.parquet`, one row
per complete artifact (`index_schema`). It is the one rewritten file (ADR 0005); the manifests
stay the source of truth. Incomplete roots and orphans (a parent is gone) are logged.

- `created_at` and `git_sha` are kept: they show which code wrote an artifact, so results that
  predate a code fix can be found.
- The config is kept as stored in the manifest, as JSON text: readers decode it. Each config is
  hashed again with the current config class of its kind and its parents; an artifact whose
  config does not fit that class, or hashes to another identity, is refused (LEG-2; no reader for
  older shapes, LEG-1): an output root holds artifacts of one config shape.
"""

import json
import os
import tempfile
from pathlib import Path

import pandas as pd
import pandera.pandas as pa
from loguru import logger
from pydantic import TypeAdapter, ValidationError

from ml4spatialbio.artifact import read_artifact
from ml4spatialbio.dataset import DatasetConfig
from ml4spatialbio.embed import EmbeddingRun, checkpoint_step
from ml4spatialbio.evals import EvalRun, Metrics, read_metrics
from ml4spatialbio.identity import Config, Identity, identity_hash
from ml4spatialbio.manifest import Kind
from ml4spatialbio.paths import Cohort, DatasetPaths, EmbeddingPaths, EvalPaths, OutputsPaths, RunPaths
from ml4spatialbio.settings import Settings
from ml4spatialbio.tables import validate
from ml4spatialbio.train import TrainRun

# The class of the `config` in each kind's manifest.
CONFIGS: dict[Kind, type[Config]] = {
    "dataset": DatasetConfig,
    "run": TrainRun,
    "embedding": EmbeddingRun,
    "eval": EvalRun,
}
PARENTS = ["dataset", "embedding", "run"]

index_schema = pa.DataFrameSchema(
    {
        "kind": pa.Column(str, pa.Check.isin(Kind.__args__)),
        # Unique across kinds, so a parent is found by its identity alone.
        "identity": pa.Column(str, pa.Check.str_matches(r"^[0-9a-f]{16}$"), unique=True),
        "path": pa.Column(str),
        "created_at": pa.Column(pd.DatetimeTZDtype(tz="UTC")),
        "git_sha": pa.Column(str),
        "config": pa.Column(str),  # the manifest's config, JSON text
        # The parent's identity; null: the artifact has no such parent.
        **{f"parent.{name}": pa.Column(str, nullable=True) for name in PARENTS},
    },
    strict=True,
)


def _entries(directory: Path, name_type: object, name: str) -> list[Path]:
    """The subdirectories of `directory`, each named by a valid `name_type`."""
    if not directory.exists():  # nothing of this kind is written yet
        return []
    entries = sorted(directory.iterdir())
    for entry in entries:
        try:
            TypeAdapter(name_type).validate_python(entry.name)
            valid = entry.is_dir()
        except ValidationError:
            valid = False
        if not valid:
            raise ValueError(f"stray entry {entry.name} in {directory}/: only <{name}>/ belongs here")
    return entries


def _index(outputs: OutputsPaths) -> pd.DataFrame:
    """One row per complete artifact; each incomplete root is logged and left out."""
    outputs_dir = outputs.outputs_dir
    candidates = [
        DatasetPaths(outputs_dir=outputs_dir, dataset=cohort.name, identity=root.name)
        for cohort in _entries(outputs.kind_dir("dataset"), Cohort, "cohort")
        for root in _entries(cohort, Identity, "identity")
    ]
    for paths_class in (RunPaths, EmbeddingPaths, EvalPaths):
        roots = _entries(outputs.kind_dir(paths_class.kind), Identity, "identity")
        candidates += [paths_class(outputs_dir=outputs_dir, identity=root.name) for root in roots]
    rows = []
    for paths in candidates:
        if not paths.manifest_path.exists():
            # A job still running, or one that died: not an artifact yet (ADR 0005).
            logger.warning(f"incomplete {paths.kind} {paths.root}: no manifest.json, not indexed")
            continue
        manifest = read_artifact(paths, creator=f"the {paths.kind} command with the config in its manifest")
        # The owner's rule: the hash identifies a run. No reader for an older config shape (LEG-1):
        # an artifact whose config no longer parses, or parses but hashes elsewhere, is refused
        # (LEG-2), not skipped, so a corrupted manifest of the current shape cannot hide either.
        remedy = (
            "Re-create the artifact with the current code, or point OUTPUTS_DIR at a root that holds "
            "only current artifacts."
        )
        config_class = CONFIGS[manifest.kind]
        try:
            config = config_class.model_validate(manifest.config)
        except ValidationError as error:
            first = error.errors()[0]
            raise ValueError(
                f"{paths.manifest_path}: its config does not fit the current {config_class.__name__} "
                f"({error.error_count()} errors; first: {'.'.join(map(str, first['loc'])) or 'config'}: "
                f"{first['msg']}). {remedy}"
            ) from None
        if (current := identity_hash(config, manifest.parents)) != manifest.identity:
            raise ValueError(
                f"{paths.manifest_path}: its config is valid but hashes to {current}, not to its stored "
                f"identity {manifest.identity}: written by code with another identity definition, or "
                f"edited. {remedy}"
            )
        assert manifest.parents.keys() <= set(PARENTS), f"{paths.manifest_path}: parents {sorted(manifest.parents)}"
        rows.append(
            {
                "kind": manifest.kind,
                "identity": manifest.identity,
                "path": str(paths.root),
                "created_at": manifest.created_at,
                "git_sha": manifest.git_sha,
                "config": json.dumps(manifest.config, sort_keys=True),
                **{f"parent.{name}": manifest.parents.get(name) for name in PARENTS},
            }
        )
    index = pd.DataFrame(rows, columns=list(index_schema.columns))
    return index.astype({"created_at": "datetime64[ns, UTC]", **{f"parent.{name}": object for name in PARENTS}})


def _report_orphans(index: pd.DataFrame) -> None:
    """Log each artifact whose parent is not in the index: deleted, or being rewritten."""
    present = set(index.identity)
    for row in index.to_dict("records"):
        for name in PARENTS:
            parent = row[f"parent.{name}"]
            if pd.notna(parent) and parent not in present:
                logger.warning(
                    f"{row['kind']}s/{row['identity']}: its {name} {parent} is gone; "
                    f"delete the {row['kind']} or re-create the {name}"
                )


def collect(settings: Settings) -> Path:
    """Rewrite `index.parquet` from every manifest below `outputs_dir`."""
    outputs = OutputsPaths(outputs_dir=settings.outputs_dir)
    index = validate(index_schema, _index(outputs), outputs.index_path)
    _report_orphans(index)
    # A name of its own per process: concurrent collects must not share a temporary file.
    descriptor, partial = tempfile.mkstemp(dir=outputs.outputs_dir, prefix="index.", suffix=".parquet.tmp")
    os.close(descriptor)
    index.to_parquet(partial, index=False)
    # A reader sees the old index or the new one, never half of one.
    os.replace(partial, outputs.index_path)
    logger.info(f"{outputs.index_path}: {index.kind.value_counts().to_dict()}")
    return outputs.index_path


def read_index(settings: Settings) -> pd.DataFrame:
    """The index of every complete artifact, as of the last `collect`."""
    path = OutputsPaths(outputs_dir=settings.outputs_dir).index_path
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist. Create it with: python scripts/collect.py")
    return validate(index_schema, pd.read_parquet(path), path)


# The view's first columns: the identities of an eval and its ancestors, then values resolved from
# their configs (`corr`, `patch_weighting`, `step`: null without a run).
IDENTITIES = ["eval", "embedding", "dataset", "run"]
RESOLVED = [
    "cohort",
    "normalization",
    "fold",
    "readout",
    "featurizer",
    "corr",
    "patch_weighting",
    "target_kind",
    "target",
    "step",
]
LINEAGE = [*IDENTITIES, *RESOLVED]


def read_metrics_view(settings: Settings) -> pd.DataFrame:
    """Every eval's metrics rows, with its config and its ancestors' configs.

    Built from the index on each call. Columns: `LINEAGE` (`normalization`: the dataset's kind,
    which keeps two datasets of one cohort apart; `corr`, `patch_weighting`: the kind of the run's
    loss switches; `step`: the checkpoint), the `Metrics` columns, then the decoded configs, one
    column per leaf: `eval.config.*`, `embedding.config.*` (with the full train config for `mae`)
    and `dataset.config.*`. An eval whose embedding or dataset is gone is left out (`collect`
    logs it).
    """
    index = read_index(settings)

    def configs(kind: Kind, parents: list[str]) -> pd.DataFrame:
        rows = index[index.kind == kind].reset_index(drop=True)
        # One column per leaf (`eval.config.eval.target.kind`), so a user filters on any field.
        table = pd.json_normalize([json.loads(config) for config in rows.config]).add_prefix(f"{kind}.config.")
        table[kind] = rows.identity
        for parent in parents:
            table[parent] = rows[f"parent.{parent}"]
        return table

    # Inner merges leave out the evals whose embedding or dataset is gone.
    view = configs("eval", ["dataset", "embedding"]).merge(configs("embedding", ["run"]), on="embedding")
    view = view.merge(configs("dataset", []), on="dataset")

    model = "embedding.config.embed.featurizer.train.model"
    resolved = []
    for row in view.to_dict("records"):
        mae = row["embedding.config.embed.featurizer.kind"] == "mae"
        cell_type = row["eval.config.eval.target.kind"] == "cell_type"
        resolved.append(
            {
                "cohort": row["dataset.config.cohort"],
                "normalization": row["dataset.config.normalization.kind"],
                "fold": row["eval.config.fold"],
                "readout": row["eval.config.eval.kind"],
                "featurizer": row["embedding.config.embed.featurizer.kind"],
                # The loss variant: the four `mae` loss variants share `featurizer`.
                "corr": row[f"{model}.corr.kind"] if mae else None,
                "patch_weighting": row[f"{model}.patch_weighting.kind"] if mae else None,
                "target_kind": row["eval.config.eval.target.kind"],
                "target": row["eval.config.eval.target.level" if cell_type else "eval.config.eval.target.column"],
                "step": (
                    checkpoint_step(row["embedding.config.embed.featurizer.step"], row[f"{model}.max_steps"])
                    if mae
                    else None
                ),
            }
        )
    resolved = pd.DataFrame(resolved, index=view.index, columns=RESOLVED).astype({"step": "Int64"})
    lineage = pd.concat([view, resolved], axis=1)
    metrics = [
        read_metrics(EvalPaths(outputs_dir=settings.outputs_dir, identity=identity)).assign(eval=identity)
        for identity in lineage["eval"]
    ]
    metric_columns = list(Metrics.to_schema().columns)
    table = pd.concat(metrics, ignore_index=True) if metrics else pd.DataFrame(columns=[*metric_columns, "eval"])
    table = table.merge(lineage, on="eval", validate="many_to_one")
    first = [*LINEAGE, *metric_columns]
    return table[first + [column for column in table.columns if column not in first]]
