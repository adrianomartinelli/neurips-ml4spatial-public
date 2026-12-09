"""Gated-attention multiple-instance learning on bags of tiles (Ilse et al. 2018).

A bag is a `(n_tiles, D)` tensor of one patient's tile features; bags differ in size, so the model
reads one bag at a time and nothing is padded. Plain torch: the loop is one optimizer step per bag
plus a validation pass per epoch, and keeping the best epoch's weights in memory is two lines, so a
Lightning module and a checkpoint callback would add a file on disk per eval and nothing else.
"""

import copy

import numpy as np
import torch
from loguru import logger
from torch import Tensor, nn

from ml4spatialbio.evals import SPLITS, ClinicalData, Fit, MILConfig, Split, class_weights, selection_score


class GatedAttentionMIL(nn.Module):
    """One bag `(n, D)`, standardized with the training statistics -> class logits.

    The gate (Ilse et al., eq. 9) multiplies the `tanh` branch elementwise, so the model can
    suppress a tile and not only rank it. The softmax over tiles keeps the bag vector a convex
    combination of its tiles.
    """

    def __init__(self, mean: Tensor, std: Tensor, num_classes: int, hidden_dim: int, dropout: float):
        super().__init__()
        # Buffers: the standardization is part of the fitted model, so a bag of any split goes
        # through the train statistics and nothing else.
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        # A projection before attention, so featurizers of different widths are compared through
        # the same capacity.
        self.project = nn.Sequential(nn.Linear(len(mean), hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        self.attention_v = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.Tanh())
        self.attention_u = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.Sigmoid())
        self.attention_w = nn.Linear(hidden_dim, 1)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, bag: Tensor) -> Tensor:
        """`(n, D)` tile features of one bag -> `(num_classes,)` logits."""
        h = self.project((bag - self.mean) / self.std)
        attention = torch.softmax(self.attention_w(self.attention_v(h) * self.attention_u(h)).squeeze(-1), dim=0)
        return self.classifier(attention @ h)


def bag_loss(model: GatedAttentionMIL, bag: Tensor, label: int, weight: Tensor) -> Tensor:
    """The cross-entropy of one bag, times the class weight of its label.

    Not `cross_entropy(..., weight=)`: its mean over a batch of one bag divides the weight out again.
    """
    return weight[label] * nn.functional.cross_entropy(model(bag)[None], torch.tensor([label]))


@torch.no_grad()
def predict_proba(model: GatedAttentionMIL, bags: list[Tensor]) -> np.ndarray:
    """`(n_bags, n_classes)` class probabilities, in eval mode (dropout off)."""
    model.eval()
    return torch.softmax(torch.stack([model(bag) for bag in bags]), dim=1).numpy()


def _bags(data: ClinicalData, split: Split) -> list[Tensor]:
    """The bags of `split` as float32 tensors."""
    return [torch.from_numpy(bag).float() for bag in data.bags[split]]


def train_mil(data: ClinicalData, config: MILConfig) -> tuple[GatedAttentionMIL, GatedAttentionMIL, int]:
    """Fit on the training bags for all `config.epochs`.

    Returns the model at the best val epoch by `config.selection_metric`, the final model, and that
    epoch; a tie keeps the earlier epoch. No early stopping: the budget always runs to its end
    (findings 35). One bag per step and a constant learning rate, as in the reference
    implementation; a schedule would make the budget a horizon (findings 27).
    """
    bags, y, val_bags = _bags(data, "train"), data.y["train"], _bags(data, "val")
    weight = torch.tensor(class_weights(y, len(data.classes)), dtype=torch.float32)
    torch.manual_seed(config.seed)
    instances = torch.cat(bags)
    std = instances.std(dim=0)
    if constant := (std == 0).nonzero().flatten().tolist():
        raise ValueError(f"features {[f'feature_{i}' for i in constant]} are constant over the training tiles")
    model = GatedAttentionMIL(instances.mean(dim=0), std, len(data.classes), config.hidden_dim, config.dropout)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    order = torch.Generator().manual_seed(config.seed)
    best_score, best_epoch, best_state = -np.inf, -1, None
    for epoch in range(config.epochs):
        model.train()
        for i in torch.randperm(len(bags), generator=order).tolist():
            loss = bag_loss(model, bags[i], int(y[i]), weight)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        score = selection_score(data, "val", predict_proba(model, val_bags), config.selection_metric)
        if not np.isfinite(score):
            raise ValueError(f"epoch {epoch}: the selection metric {config.selection_metric} on val is {score}")
        if score > best_score:
            best_score, best_epoch, best_state = score, epoch, copy.deepcopy(model.state_dict())
    logger.info(f"selected epoch {best_epoch} of {config.epochs}: val {best_score:.4f}")
    final = copy.deepcopy(model).eval()
    model.load_state_dict(best_state)
    return model.eval(), final, best_epoch


def mil(data: ClinicalData, config: MILConfig) -> Fit:
    """Train MIL; the selected and the final epoch's class probabilities per split.

    The training loss is weighted by `class_weights`: an unweighted model on imbalanced labels
    scores well by ignoring the minority.
    """
    selected, final, epoch = train_mil(data, config)
    return Fit(
        {split: predict_proba(selected, _bags(data, split)) for split in SPLITS},
        {split: predict_proba(final, _bags(data, split)) for split in SPLITS},
        epoch,
    )
