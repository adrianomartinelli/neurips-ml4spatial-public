"""What every eval shares: target, data per split, metrics, trivial predictors.

Every readout (`eval_ols`, `eval_linear`, `eval_knn`, `eval_mil`) gets its features through
`read_features` (ADR 0006) and turns them into one of two kinds of data:

- `cell_type`: tile-level regression on `arcsinh` of the tile's cell counts per class of one
  annotation level (`CellTypeData`).
- `clinical`: patient-level classification of one clinical column (`ClinicalData`): per patient
  the matrix of its tile features (a bag), and the index of its class in `Clinical.classes`.

The readout fits on train, selects on val where it has something to select, and returns its
predictions for all three splits. `evaluate` adds the trivial predictors, scores everything with
the same metric functions and writes the eval artifact (`metrics.parquet`, `summary.json`).
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Annotated, Literal

import numpy as np
import pandas as pd
import pandera.pandas as pa
from jsonargparse import ArgumentParser
from jsonargparse.typing import NonNegativeInt
from loguru import logger
from pandera.typing import Series
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sklearn.metrics import balanced_accuracy_score, f1_score, mean_squared_error, r2_score, roc_auc_score

from ml4spatialbio.artifact import read_artifact, refuse_occupied, write_artifact
from ml4spatialbio.cli import parse
from ml4spatialbio.dataset import DatasetConfig, PreparedDataset, dataset_identity
from ml4spatialbio.embed import EmbedConfig, embedding_identity, read_features
from ml4spatialbio.identity import Config, Identity, identity_hash
from ml4spatialbio.paths import EvalPaths
from ml4spatialbio.settings import Settings
from ml4spatialbio.tables import validate

Split = Literal["train", "val", "test"]
SPLITS: tuple[Split, ...] = ("train", "val", "test")


class CellType(Config):
    """Regress `arcsinh` of each tile's cell count per class of the level `level`."""

    kind: Literal["cell_type"]
    level: str


class Clinical(Config):
    """Classify each patient's value of the tissues column `column` into `classes`.

    Patients whose value is null or not in `classes` are excluded and counted. The order of
    `classes` is the class index of every prediction.
    """

    kind: Literal["clinical"]
    column: str
    # bool for columns such as Danenberg's `ERBB2_pos` (True, False), int for Jackson's
    # `tumor_grade` (1, 2, 3); int before bool, so that pydantic keeps 1 an int and not True.
    classes: list[str | int | bool] = Field(min_length=2)

    @model_validator(mode="after")
    def _classes_unique(self) -> "Clinical":
        """Refuse a class listed twice."""
        if len(set(self.classes)) != len(self.classes):
            raise ValueError(f"classes {self.classes} repeat a value")
        return self


Target = Annotated[CellType | Clinical, Field(discriminator="kind")]


# The readout sections, one per `scripts/eval_<kind>.py`. They live here, not beside their fits in
# `readouts.py` and `mil.py`: `EvalRun` holds their union, and those modules import this one.
# `kind` is fixed by the entrypoint: its parser takes one member, so the files under
# `configs/eval/` need not name it, and a file of another readout is refused for its fields.


class OlsConfig(Config):
    """Closed-form least squares; its target is a cell type only, never clinical."""

    kind: Literal["ols"] = "ols"
    target: CellType


class LinearConfig(Config):
    """The MAE linear probe: BatchNorm without affine, a linear layer, SGD, cosine LR."""

    kind: Literal["linear"] = "linear"
    target: Target
    epochs: int = Field(gt=0)  # the full budget always runs; the epoch is selected on val
    batch_size: int = Field(gt=1)
    lr: float = Field(gt=0)
    momentum: float = Field(ge=0, lt=1)
    # Never the val loss (findings 35); r2 for a cell-type target, a classification metric else.
    selection_metric: Literal["r2", "balanced_accuracy", "macro_f1", "auroc"]
    seed: int  # initialization and batch order

    @model_validator(mode="after")
    def _metric_fits_target(self) -> "LinearConfig":
        """Refuse a selection metric that does not fit the target's kind."""
        if (self.selection_metric == "r2") != isinstance(self.target, CellType):
            raise ValueError(f"selection_metric {self.selection_metric} does not fit a {self.target.kind} target")
        return self


class KnnConfig(Config):
    """Weighted kNN on cosine similarity to the training samples (DINO's protocol)."""

    kind: Literal["knn"] = "knn"
    target: Target
    k: int = Field(gt=0)
    temperature: float = Field(gt=0)  # a neighbour's weight is exp(cosine similarity / temperature)


class MILConfig(Config):
    """Gated-attention MIL (`mil.mil`) on a clinical target (`configs/eval/mil.yaml`)."""

    kind: Literal["mil"] = "mil"
    target: Clinical
    hidden_dim: int = Field(gt=0)
    dropout: float = Field(ge=0, lt=1)
    lr: float = Field(gt=0)
    weight_decay: float = Field(ge=0)  # AdamW's
    epochs: int = Field(gt=0)  # the full budget always runs; the epoch is selected on val
    selection_metric: Literal["balanced_accuracy", "macro_f1", "auroc"]
    seed: int  # initialization, dropout and bag order


ReadoutConfig = Annotated[OlsConfig | LinearConfig | KnnConfig | MILConfig, Field(discriminator="kind")]


class Count(BaseModel):
    """Patients and tiles of one group."""

    model_config = ConfigDict(extra="forbid")

    patients: int = Field(ge=0)
    tiles: int = Field(ge=0)


class Counts(BaseModel):
    """What each split scored, and what the target excluded (null or other class)."""

    model_config = ConfigDict(extra="forbid")

    train: Count
    val: Count
    test: Count
    excluded: Count


class Summary(BaseModel):
    """`summary.json`: the counts, and the val-selected epoch (null if none is)."""

    model_config = ConfigDict(extra="forbid")

    counts: Counts
    selected_epoch: int | None = Field(ge=0)


@dataclass(frozen=True)
class CellTypeData:
    """Per split: tile features `x` (tiles, D) and targets `y` (tiles, K).

    `y` is arcsinh of the counts; its columns are `classes`, the level's class names sorted.
    """

    classes: list[str]
    x: dict[Split, np.ndarray]
    y: dict[Split, np.ndarray]
    counts: Counts


@dataclass(frozen=True)
class ClinicalData:
    """Per split: one bag (tiles, D) per patient, its class index `y`, and `x`.

    `y` indexes `classes`. `x` (patients, D) is the mean of each bag's tile features, the input
    of linear and kNN.
    """

    classes: list[str | int | bool]
    bags: dict[Split, list[np.ndarray]]
    x: dict[Split, np.ndarray]
    y: dict[Split, np.ndarray]
    counts: Counts


def _tile_splits(prepared: PreparedDataset, features: pd.DataFrame, fold: int) -> pd.DataFrame:
    """`features` with each tile's `patient_id` and `split` in `fold`, by tile_id."""
    tiles = prepared.tiles()[["tile_id", "tissue_id"]]
    patients = prepared.tissues()[["tissue_id", "patient_id"]]
    splits = prepared.splits()
    splits = splits[splits.fold == fold][["patient_id", "split"]]
    if splits.empty:
        raise ValueError(f"{prepared.paths.splits_path} has no fold {fold}")
    # validate=: the reader's schemas make these keys unique; an inner merge would drop a tile
    # whose patient has no split, so the count is checked after.
    table = (
        features.merge(tiles, on="tile_id", validate="one_to_one")
        .merge(patients, on="tissue_id", validate="many_to_one")
        .merge(splits, on="patient_id", validate="many_to_one")
    )
    if len(table) != len(features):
        raise ValueError(f"{len(features) - len(table)} tiles have no patient or no split in fold {fold}")
    return table.sort_values("tile_id").reset_index(drop=True)


def _refuse_empty(counts: Counts, what: str) -> None:
    """Refuse a split without patients: readouts select on val and report every split."""
    empty = [split for split in SPLITS if getattr(counts, split).patients == 0]
    if empty:
        raise ValueError(f"{what}: splits {empty} have no patient")


def cell_type_data(prepared: PreparedDataset, features: pd.DataFrame, fold: int, target: CellType) -> CellTypeData:
    """The features and arcsinh cell counts of every tile, per split of `fold`."""
    table = _tile_splits(prepared, features, fold)
    tile_cells = prepared.tile_cells()
    level = tile_cells[tile_cells.level == target.level]
    if level.empty:
        levels = sorted(tile_cells.level.unique())
        raise ValueError(f"{prepared.paths.tile_cells_path} has no level {target.level!r}; it has {levels}")
    wide = level.pivot(index="tile_id", columns="class_name", values="count")
    # `prepare` writes a count for every class of a level for every kept tile, zeros included.
    if wide.isna().any().any() or set(wide.index) != set(table.tile_id):
        raise ValueError(f"{prepared.paths.tile_cells_path}: level {target.level} has no count for some tiles")
    classes = sorted(wide.columns)
    wide = wide.loc[table.tile_id, classes]
    columns = features.columns.drop("tile_id")
    x, y, counts = {}, {}, {}
    for split in SPLITS:
        rows = (table.split == split).to_numpy()
        x[split] = table.loc[rows, columns].to_numpy()
        y[split] = np.arcsinh(wide.to_numpy()[rows].astype(np.float64))
        counts[split] = Count(patients=table.patient_id[rows].nunique(), tiles=int(rows.sum()))
    counts = Counts(**counts, excluded=Count(patients=0, tiles=0))
    _refuse_empty(counts, f"fold {fold}")
    return CellTypeData(classes=classes, x=x, y=y, counts=counts)


def clinical_data(prepared: PreparedDataset, features: pd.DataFrame, fold: int, target: Clinical) -> ClinicalData:
    """Per split of `fold`, each labelled patient's bag of tile features and class.

    A patient whose tissues disagree on the column (a null against a value included), a class
    that no patient has and a class that no training patient of the fold has are errors.
    """
    tissues = prepared.tissues()
    if target.column not in tissues.columns:
        raise ValueError(f"{prepared.paths.tissues_path} has no clinical column {target.column!r}")
    per_patient = tissues.groupby("patient_id")[target.column]
    disagree = per_patient.nunique(dropna=False)[lambda n: n > 1]
    if not disagree.empty:
        patients = disagree.index[:5].tolist()
        raise ValueError(f"{prepared.paths.tissues_path}: tissues of patients {patients} disagree on {target.column}")
    label = per_patient.first()
    absent = [c for c in target.classes if not (label == c).any()]
    if absent:
        raise ValueError(f"{target.column}: no patient has classes {absent}; values: {label.value_counts().to_dict()}")
    labelled = label[label.isin(target.classes)]

    table = _tile_splits(prepared, features, fold)
    kept = table.patient_id.isin(labelled.index).to_numpy()
    excluded = Count(patients=table.patient_id[~kept].nunique(), tiles=int((~kept).sum()))
    table = table[kept]
    index = {value: i for i, value in enumerate(target.classes)}
    columns = features.columns.drop("tile_id")
    bags, y, counts = {}, {}, {}
    for split in SPLITS:
        groups = table[table.split == split].groupby("patient_id")
        bags[split] = [group[columns].to_numpy() for _, group in groups]
        y[split] = np.array([index[labelled[patient]] for patient, _ in groups], dtype=np.int64)
        counts[split] = Count(patients=len(bags[split]), tiles=sum(len(bag) for bag in bags[split]))
    counts = Counts(**counts, excluded=excluded)
    _refuse_empty(counts, f"{target.column} in fold {fold}")
    x = {split: np.stack([bag.mean(axis=0) for bag in bags[split]]) for split in SPLITS}
    untrained = [c for i, c in enumerate(target.classes) if not (y["train"] == i).any()]
    if untrained:
        raise ValueError(f"{target.column}: no training patient of fold {fold} has classes {untrained}")
    logger.info(f"{target.column}: {counts.model_dump()}")
    return ClinicalData(classes=list(target.classes), bags=bags, x=x, y=y, counts=counts)


Metric = Literal["r2", "pearson", "mse", "balanced_accuracy", "macro_f1", "auroc"]
MACRO = "macro"


class Metrics(pa.DataFrameModel):
    """`metrics.parquet`: one row per predictor, split, class (or `macro`) and metric.

    Regression has a row per class and a `macro` row; classification has `macro` rows only.
    `value` is NaN where the metric is undefined: R2 of a class constant in the split's targets,
    Pearson r of a constant prediction or target, AUROC on a split with one class. A regression
    `macro` is the mean over the classes where the metric is defined.
    """

    predictor: Series[str]
    split: Series[str] = pa.Field(isin=list(SPLITS))
    class_name: Series[str]
    metric: Series[str] = pa.Field(isin=list(Metric.__args__))
    value: Series[float] = pa.Field(nullable=True)

    class Config:
        """Strict columns; one row per predictor, split, class and metric."""

        strict = True
        unique = ["predictor", "split", "class_name", "metric"]


def _constant(y: np.ndarray) -> np.ndarray:
    """(K,) whether each column of `y` is constant."""
    # Equality, not a zero standard deviation: the centred values of a constant column are
    # rounding noise (1e-16), which would give a meaningless r or R2.
    return (y == y[0]).all(axis=0)


def pearson(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """(K,) Pearson r per column; NaN where either column is constant."""
    constant = _constant(y_true) | _constant(y_pred)
    true, pred = y_true - y_true.mean(axis=0), y_pred - y_pred.mean(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (true * pred).sum(axis=0) / np.sqrt((true**2).sum(axis=0) * (pred**2).sum(axis=0))
    return np.where(constant, np.nan, r)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> pd.DataFrame:
    """R2, Pearson r and MSE per class, and their mean over classes as `macro`.

    One rule for both (findings 24): R2 and Pearson r are NaN for a class where they are
    undefined (`Metrics`), and the macro averages the classes where they are defined.
    """
    per_class = {
        "r2": np.where(_constant(y_true), np.nan, r2_score(y_true, y_pred, multioutput="raw_values")),
        "pearson": pearson(y_true, y_pred),
        "mse": mean_squared_error(y_true, y_pred, multioutput="raw_values"),
    }
    rows = []
    for metric, values in per_class.items():
        rows += [(name, metric, float(v)) for name, v in zip(classes, values)]
        defined = values[~np.isnan(values)]
        rows.append((MACRO, metric, float(defined.mean()) if len(defined) else np.nan))
    return pd.DataFrame(rows, columns=["class_name", "metric", "value"])


def classification_metrics(y: np.ndarray, probabilities: np.ndarray) -> pd.DataFrame:
    """Balanced accuracy, macro F1 and macro AUROC of class probabilities (n, K).

    The prediction is the argmax. All three average over the classes present in `y` (findings
    24), so a split that lacks a class is scored on the others. AUROC is the mean of each present
    class's one-vs-rest AUROC of its own probability column; NaN with fewer than two present.
    """
    prediction = probabilities.argmax(axis=1)
    present = np.unique(y)
    auroc = np.mean([roc_auc_score(y == c, probabilities[:, c]) for c in present]) if len(present) > 1 else np.nan
    values = {
        "balanced_accuracy": balanced_accuracy_score(y, prediction),
        "macro_f1": f1_score(y, prediction, labels=present, average="macro", zero_division=0),
        "auroc": auroc,
    }
    return pd.DataFrame(
        [(MACRO, metric, float(v)) for metric, v in values.items()], columns=["class_name", "metric", "value"]
    )


def selection_score(data: CellTypeData | ClinicalData, split: Split, predictions: np.ndarray, metric: Metric) -> float:
    """The macro `metric` of `predictions` on `split`; higher is better."""
    if isinstance(data, CellTypeData):
        table = regression_metrics(data.y[split], predictions, data.classes)
    else:
        table = classification_metrics(data.y[split], predictions)
    return float(table.value[(table.class_name == MACRO) & (table.metric == metric)].item())


def class_weights(y: np.ndarray, num_classes: int) -> np.ndarray:
    """`n / (K * count)` per class: loss weights under which each class counts as much."""
    counts = np.bincount(y, minlength=num_classes)
    assert counts.all(), f"every class needs a training sample; counts {counts}"
    return len(y) / (num_classes * counts)


def train_mean(data: CellTypeData) -> dict[Split, np.ndarray]:
    """Every tile predicted as the training mean of each class."""
    mean = data.y["train"].mean(axis=0)
    return {split: np.broadcast_to(mean, data.y[split].shape) for split in SPLITS}


def majority(data: ClinicalData) -> dict[Split, np.ndarray]:
    """Probability 1 for the most frequent training class (a tie: the lowest index)."""
    top = np.bincount(data.y["train"], minlength=len(data.classes)).argmax()
    return {split: np.eye(len(data.classes))[np.full(len(data.y[split]), top)] for split in SPLITS}


# The class_prior draws are part of the definition of the predictor, not of any run's config.
CLASS_PRIOR_DRAWS = 1000
CLASS_PRIOR_SEED = 0


def class_prior(data: ClinicalData) -> pd.DataFrame:
    """The metrics of drawing each patient's class from the training class frequencies.

    Balanced accuracy and macro F1 are the mean over `CLASS_PRIOR_DRAWS` draws. AUROC is that of
    the prior itself as every patient's probabilities: constant scores rank no patient above
    another, so 0.5, the value of a predictor without information (NaN with one class present).
    """
    rng = np.random.default_rng(CLASS_PRIOR_SEED)
    num_classes = len(data.classes)
    prior = np.bincount(data.y["train"], minlength=num_classes) / len(data.y["train"])
    eye = np.eye(num_classes)
    tables = []
    for split in SPLITS:
        y = data.y[split]
        draws = [
            classification_metrics(y, eye[rng.choice(num_classes, size=len(y), p=prior)])
            for _ in range(CLASS_PRIOR_DRAWS)
        ]
        table = pd.concat(draws).groupby(["class_name", "metric"], sort=False, as_index=False).value.mean()
        auroc = classification_metrics(y, np.tile(prior, (len(y), 1))).set_index("metric").value["auroc"]
        table.loc[table.metric == "auroc", "value"] = auroc
        tables.append(table.assign(predictor="class_prior", split=split))
    return pd.concat(tables, ignore_index=True)


def score(data: CellTypeData | ClinicalData, predictions: dict[str, dict[Split, np.ndarray]]) -> pd.DataFrame:
    """The metrics rows of each predictor's regression values or class probabilities."""
    tables = []
    for predictor, by_split in predictions.items():
        for split in SPLITS:
            if isinstance(data, CellTypeData):
                table = regression_metrics(data.y[split], by_split[split], data.classes)
            else:
                table = classification_metrics(data.y[split], by_split[split])
            tables.append(table.assign(predictor=predictor, split=split))
    return pd.concat(tables, ignore_index=True)


class EvalRun(Config):
    """The hashed config of an eval: its readout section, with the target, and fold."""

    eval: ReadoutConfig
    fold: int = Field(ge=0)


def _parents(dataset: DatasetConfig, embed: EmbedConfig, fold: int) -> dict[str, Identity]:
    """The prepared dataset and the feature table an eval reads."""
    return {"dataset": dataset_identity(dataset), "embedding": embedding_identity(dataset, embed, fold)}


def eval_paths(dataset: DatasetConfig, embed: EmbedConfig, run: EvalRun, settings: Settings) -> EvalPaths:
    """The paths of the eval `run` on the features of `embed` on `dataset`."""
    identity = identity_hash(run, _parents(dataset, embed, run.fold))
    return EvalPaths(outputs_dir=settings.outputs_dir, identity=identity)


@dataclass(frozen=True)
class Fit:
    """A readout's predictions for every split.

    A readout that selects an epoch on val also returns the final epoch's predictions and the
    selected epoch; both are reported (findings 15, 35). Others leave both None.
    """

    predictions: dict[Split, np.ndarray]
    final: dict[Split, np.ndarray] | None
    selected_epoch: int | None

    def __post_init__(self):
        assert (self.final is None) == (self.selected_epoch is None), "final and selected_epoch go together"


Predict = Callable[[CellTypeData | ClinicalData], Fit]


def evaluate(
    dataset: DatasetConfig, embed: EmbedConfig, run: EvalRun, settings: Settings, predict: Predict
) -> EvalPaths:
    """Score `predict` and the trivial predictors on `run.eval.target`; write the eval.

    `predict` fits on train (and selects on val) and returns its predictions for every split:
    (tiles, K) values for `cell_type`, (patients, K) class probabilities for `clinical`. A
    selecting readout's final epoch is scored as `<readout>_final`. Everything is computed before
    the eval root is created.
    """
    parents = _parents(dataset, embed, run.fold)
    paths = EvalPaths(outputs_dir=settings.outputs_dir, identity=identity_hash(run, parents))
    refuse_occupied(paths, run, parents)
    prepared = PreparedDataset(dataset, settings)
    features = read_features(dataset, embed, run.fold, settings)
    target = run.eval.target
    if isinstance(target, CellType):
        data = cell_type_data(prepared, features, run.fold, target)
        trivial = {"train_mean": train_mean(data)}
    else:
        data = clinical_data(prepared, features, run.fold, target)
        trivial = {"majority": majority(data)}
    fit = predict(data)
    readout = run.eval.kind
    predictions = {readout: fit.predictions} | ({} if fit.final is None else {f"{readout}_final": fit.final})
    tables = [score(data, predictions | trivial)] + ([class_prior(data)] if isinstance(data, ClinicalData) else [])
    metrics = pd.concat(tables, ignore_index=True)[["predictor", "split", "class_name", "metric", "value"]]
    metrics = validate(Metrics.to_schema(), metrics, paths.metrics_path)
    summary = Summary(counts=data.counts, selected_epoch=fit.selected_epoch)
    macro = metrics[(metrics.class_name == MACRO) & (metrics.split == "test")]
    logger.info(f"test, macro:\n{macro.pivot(index='predictor', columns='metric', values='value').to_string()}")

    with write_artifact(paths, run, parents):
        metrics.to_parquet(paths.metrics_path, index=False)
        paths.summary_path.write_text(summary.model_dump_json(indent=2))
    return paths


def eval_parser(section: type[Config]) -> ArgumentParser:
    """The parser of an eval entrypoint whose `eval` section is `section`."""
    parser = ArgumentParser(parser_mode="omegaconf")
    # Brings `--print_config`, to check the resolved sections before a submission (docs/reference/cli.md).
    parser.add_argument("--config", action="config")
    parser.add_class_arguments(DatasetConfig, "dataset")
    parser.add_class_arguments(EmbedConfig, "embed")
    parser.add_class_arguments(section, "eval")
    parser.add_argument("--fold", type=NonNegativeInt, required=True)
    return parser


def run_eval(section: type[Config], fit: Callable[..., Fit]) -> EvalPaths:
    """Parse the command line of `scripts/eval_<kind>.py`; write the eval of `fit`.

    `fit(data, config=<the eval section>)` is the readout.
    """
    init = parse(eval_parser(section))
    run = EvalRun(eval=init.eval, fold=init.fold)
    return evaluate(init.dataset, init.embed, run, Settings(), partial(fit, config=init.eval))


def read_metrics(paths: EvalPaths) -> pd.DataFrame:
    """The validated metrics table of the complete eval at `paths`."""
    read_artifact(paths, creator="python scripts/eval_<kind>.py with the config in the manifest")
    return validate(Metrics.to_schema(), pd.read_parquet(paths.metrics_path), paths.metrics_path)
