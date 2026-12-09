"""The fits of `eval_ols`, `eval_linear` and `eval_knn` (their configs: `evals`).

Each fit takes the data of one target (`evals.CellTypeData` or `evals.ClinicalData`), fits on
train, selects on val where it has something to select, and returns an `evals.Fit`: (tiles, K)
values for `cell_type`, (patients, K) class probabilities for `clinical`, whose features `x` are
the mean of each patient's tile features. `evals.evaluate` scores and writes them. The recipes
are the published ones (MAE's linear probe, DINO's kNN), so scores compare with the literature.
"""

import copy

import numpy as np
import torch
from loguru import logger
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import NearestNeighbors
from torch import nn

from ml4spatialbio.evals import (
    SPLITS,
    CellTypeData,
    ClinicalData,
    Fit,
    KnnConfig,
    LinearConfig,
    OlsConfig,
    class_weights,
    selection_score,
)


def ols(data: CellTypeData, config: OlsConfig) -> Fit:
    """Least squares with intercept on the raw features of the training tiles.

    `config` holds the target only: least squares has no hyperparameter.

    No PCA (findings 19) and no scaling: least squares is invariant to invertible linear maps of
    the features. Minimum-norm where the features are collinear (e.g. constant correlations).
    """
    # Float64: the feature tables are float32, and a float32 fit moves the scores by up to 1e-5.
    x = {split: data.x[split].astype(np.float64) for split in SPLITS}
    model = LinearRegression().fit(x["train"], data.y["train"])
    return Fit({split: model.predict(x[split]) for split in SPLITS}, None, None)


def linear(data: CellTypeData | ClinicalData, config: LinearConfig) -> Fit:
    """Train the probe for `config.epochs` epochs; predict at the best val epoch, last.

    Regression trains MSE on the arcsinh counts; classification trains cross-entropy on the class
    index, weighted by `class_weights` as MIL is, so the minority class is not ignored. Torch's
    `weight=` normalizes a batch's loss by the batch's sum of weights.
    """
    regression = isinstance(data, CellTypeData)
    x = {split: torch.from_numpy(data.x[split]).float() for split in SPLITS}
    num_train, dim = x["train"].shape
    # Drop_last as MAE's main_linprobe.py: a last batch of one row makes BatchNorm1d raise.
    if num_train < config.batch_size:
        raise ValueError(f"{num_train} training samples are fewer than batch_size {config.batch_size}")
    if regression:
        num_outputs = data.y["train"].shape[1]
        y_train = torch.from_numpy(data.y["train"]).float()
        loss_fn = nn.MSELoss()
    else:
        num_outputs = len(data.classes)
        y_train = torch.from_numpy(data.y["train"])
        weight = torch.from_numpy(class_weights(data.y["train"], num_outputs)).float()
        loss_fn = nn.CrossEntropyLoss(weight=weight)

    torch.manual_seed(config.seed)
    model = nn.Sequential(nn.BatchNorm1d(dim, affine=False), nn.Linear(dim, num_outputs))
    # No weight decay, as in the paper: a regularized probe would also measure its tuning.
    optimizer = torch.optim.SGD(model.parameters(), lr=config.lr, momentum=config.momentum, weight_decay=0.0)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    batches = torch.Generator().manual_seed(config.seed)

    def predict(features: torch.Tensor) -> np.ndarray:
        model.eval()
        with torch.no_grad():
            output = model(features)
        return (output if regression else output.softmax(dim=1)).numpy()

    best, best_epoch, best_state = -np.inf, 0, None
    for epoch in range(config.epochs):
        model.train()
        order = torch.randperm(num_train, generator=batches)
        for start in range(0, num_train - config.batch_size + 1, config.batch_size):
            rows = order[start : start + config.batch_size]
            loss = loss_fn(model(x["train"][rows]), y_train[rows])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        schedule.step()
        val = predict(x["val"])
        if not np.isfinite(val).all():
            raise ValueError(f"the linear probe diverged in epoch {epoch} (non-finite val predictions): lower lr")
        criterion = selection_score(data, "val", val, config.selection_metric)
        if not np.isfinite(criterion):
            raise ValueError(f"epoch {epoch}: the selection metric {config.selection_metric} on val is {criterion}")
        if criterion > best:
            best, best_epoch, best_state = criterion, epoch, copy.deepcopy(model.state_dict())
    final = {split: predict(x[split]) for split in SPLITS}
    logger.info(
        f"linear probe: epoch {best_epoch} of {config.epochs} selected, val {config.selection_metric} {best:.4f}"
    )
    model.load_state_dict(best_state)
    return Fit({split: predict(x[split]) for split in SPLITS}, final, best_epoch)


def knn(data: CellTypeData | ClinicalData, config: KnnConfig) -> Fit:
    """The weighted mean of the `k` nearest training samples' values or one-hot class.

    The class probabilities are the normalized weighted vote; their argmax is DINO's prediction.
    Nothing is selected. A training sample is not its own neighbour, so train scores compare with
    those of the other readouts.
    """
    regression = isinstance(data, CellTypeData)
    x = data.x
    if config.k >= len(x["train"]):
        raise ValueError(f"k {config.k} needs more than {len(x['train'])} training samples")
    targets = data.y["train"] if regression else np.eye(len(data.classes))[data.y["train"]]
    index = NearestNeighbors(metric="cosine", algorithm="brute").fit(x["train"])
    predictions = {}
    for split in SPLITS:
        if split == "train":
            distance, neighbours = index.kneighbors(x[split], n_neighbors=config.k + 1)
            # Drop each sample itself; where a duplicate tied it out of the k + 1, drop the last.
            own = neighbours == np.arange(len(neighbours))[:, None]
            own[~own.any(axis=1), -1] = True
            distance = distance[~own].reshape(-1, config.k)
            neighbours = neighbours[~own].reshape(-1, config.k)
        else:
            distance, neighbours = index.kneighbors(x[split], n_neighbors=config.k)
        weights = np.exp((1 - distance) / config.temperature)
        weights /= weights.sum(axis=1, keepdims=True)
        predictions[split] = np.einsum("nk,nkc->nc", weights, targets[neighbours])
    return Fit(predictions, None, None)
