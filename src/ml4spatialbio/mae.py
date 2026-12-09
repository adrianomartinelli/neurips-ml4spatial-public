"""ViT MAE on IMC tiles; correlation loss and patch weighting are switches.

The encoder is a timm `VisionTransformer`; masking, decoder and initialization follow the MAE
recipe that `lightly`'s `MaskedVisionTransformerTIMM` and `MAEDecoderTIMM` implemented (fixed
2D sine-cosine position embeddings, xavier-uniform linear layers), written out here.

Patches are flattened in (pixel, channel) order: `(B, N, patch_size**2 * C)`.
"""

from collections.abc import Iterable
from functools import partial
from typing import Annotated, Literal

import lightning.pytorch as pl
import numpy as np
import timm
import torch
from pydantic import Field, model_validator
from timm.models.vision_transformer import Block
from timm.optim import param_groups_weight_decay
from torch import Tensor, nn
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from ml4spatialbio.identity import Config

# The quantile levels the reference statistics are taken at: an equal-probability sample of
# each channel's patch-signal distribution, so a mean over them is a dataset-level expectation.
_LEVELS = np.round(np.arange(0.0, 1.0001, 0.01), 4)


class CorrOff(Config):
    """No correlation loss."""

    kind: Literal["off"]


class CorrOn(Config):
    """Add `alpha * L_corr`: a head predicts the tile's channel correlations."""

    kind: Literal["on"]
    # Unbounded: L_corr is 50-500x smaller than the MSE, so alpha is a scale, not a share
    # (docs/findings.md 11).
    alpha: float = Field(gt=0)


class PatchWeightingOff(Config):
    """Unweighted reconstruction loss."""

    kind: Literal["off"]


class PatchWeightingOn(Config):
    """Weight each (patch, channel) error by that signal (`patch_weights`)."""

    kind: Literal["on"]
    reference_level: float = Field(ge=0, le=1)
    w_min: float = Field(ge=0)
    gamma: float = Field(gt=0)
    w_max: float = Field(gt=0)
    num_reference_tiles: int = Field(gt=0)


class MAEConfig(Config):
    """Architecture, objective and optimization of the MAE."""

    model_name: Literal["vit_tiny", "vit_small", "vit_base"]
    patch_size: int = Field(gt=0)
    decoder_dim: int = Field(gt=0)
    decoder_depth: int = Field(gt=0)
    decoder_num_heads: int = Field(gt=0)
    mask_ratio: float = Field(gt=0, lt=1)
    lr: float = Field(gt=0)
    # AdamW's, on every trainable parameter of two or more dimensions: linear and conv weights,
    # the class and mask tokens (timm's grouping, as MAE pretraining; `MAE.configure_optimizers`).
    weight_decay: float = Field(ge=0)
    # AdamW's (beta1, beta2); MAE pretraining sets beta2 to 0.95, not torch's 0.999.
    betas: tuple[Annotated[float, Field(gt=0, lt=1)], Annotated[float, Field(gt=0, lt=1)]]
    warmup_steps: int = Field(gt=0)
    # Also the cosine horizon: runs with different max_steps are not comparable step for step
    # (docs/findings.md 27).
    max_steps: int = Field(gt=0)
    corr: Annotated[CorrOff | CorrOn, Field(discriminator="kind")]
    patch_weighting: Annotated[PatchWeightingOff | PatchWeightingOn, Field(discriminator="kind")]

    @model_validator(mode="after")
    def _warmup_before_end(self) -> "MAEConfig":
        """Refuse a warmup that does not end before `max_steps`."""
        assert self.warmup_steps < self.max_steps, f"warmup_steps={self.warmup_steps} >= max_steps={self.max_steps}"
        return self


def correlation_loss(pred: Tensor, tiles: Tensor) -> Tensor:
    """Confidence-weighted MSE of `pred` against each tile's channel correlations.

    `pred` is `(B, C*(C-1)/2)`, the upper triangle; `tiles` is `(B, C, H, W)`. A pair's
    confidence is the product of its channels' pixel standard deviations, each divided by the
    tile's largest: a correlation between two near-empty channels is noise and gets little
    weight.
    """
    # Float32 even under autocast: in bf16 the target alone moves the loss by ~0.2%.
    with torch.autocast(device_type=tiles.device.type, enabled=False):
        flat = tiles.float().flatten(start_dim=2)
        standardized = (flat - flat.mean(dim=-1, keepdim=True)) / flat.std(dim=-1, keepdim=True).clamp(min=1e-6)
        target = torch.bmm(standardized, standardized.transpose(1, 2)) / flat.shape[-1]

        activity = flat.std(dim=-1)
        activity = activity / activity.amax(dim=-1, keepdim=True).clamp(min=1e-6)
        # A broadcast outer product, not a bmm with inner size 1: torch 2.13 routes that bmm on
        # CUDA to a Triton kernel, which needs a C compiler and CUDA headers the jobs lack.
        confidence = activity.unsqueeze(2) * activity.unsqueeze(1)

        row, col = torch.triu_indices(tiles.shape[1], tiles.shape[1], offset=1, device=tiles.device)
        target, confidence = target[:, row, col], confidence[:, row, col]
        return ((pred.float() - target) ** 2 * confidence).sum() / confidence.sum().clamp(min=1e-6)


def reference_statistics(
    signal: np.ndarray, *, reference_level: float, w_min: float, gamma: float, w_max: float
) -> tuple[Tensor, Tensor, Tensor]:
    """The weighting statistics, each `(C,)`, from patch signal `(n, C)`.

    They are `(reference, expectation, renormalizer)`. `reference` is each channel's quantile
    nearest `reference_level`. `expectation` (E_c) and `renormalizer` (R_c) are means over the
    quantile table, in the order `patch_weights` applies them, so that a channel's weight
    averages to 1 over the data. A positive reference keeps both positive.
    """
    # A negative signal (a standardized tile) gives negative weights, which the loss would take
    # without complaint: refuse it.
    if (negative := signal.min(axis=0) < 0).any():
        raise ValueError(
            f"{negative.sum()} of {len(negative)} channels have negative patch signal (min {signal.min():.3g}): "
            "patch weighting needs a non-negative normalization (arcsinh_clip, arcsinh_fold_clip); "
            "a log1p_standardize tile is negative below the fold mean"
        )
    table = np.quantile(signal, _LEVELS, axis=0).T  # (C, n_levels)
    reference = table[:, int(np.argmin(np.abs(_LEVELS - reference_level)))]
    if (empty := np.flatnonzero(reference <= 0)).size:
        raise ValueError(
            f"channels {empty.tolist()} have zero patch signal at reference_level={reference_level}: "
            "too sparse in these reference tiles for that level; raise reference_level or num_reference_tiles"
        )
    raw = w_min + (table / reference[:, None]) ** gamma
    expectation = raw.mean(axis=1)
    renormalizer = np.minimum(raw / expectation[:, None], w_max).mean(axis=1)
    return tuple(torch.as_tensor(x, dtype=torch.float32) for x in (reference, expectation, renormalizer))


def patch_weights(
    signal: Tensor,
    reference: Tensor,
    expectation: Tensor,
    renormalizer: Tensor,
    *,
    w_min: float,
    gamma: float,
    w_max: float,
) -> Tensor:
    """Weights `clamp((w_min + (v / ref_c) ** gamma) / E_c, max=w_max) / R_c`.

    `signal` is the `(..., C)` patch signal `v`, non-negative like the normalized tiles.
    IMC channels are sparse conditionally: a rare marker is noise in most patches and signal in
    a few, so an unweighted MSE spends its gradient on background (docs/findings.md 6, 8).

    - Elementwise, never renormalized per batch: E_c and R_c are dataset constants, so a
      channel that is quiet in this batch contributes less. Batch renormalization would give a
      channel full weight in tiles that hold only its noise floor.
    - Budget-neutral per channel: the mean weight is 1 over the data, so this moves gradient
      within a channel and leaves the balance between channels alone (that is a separate
      correction, docs/findings.md 10).
    - The clamp acts after dividing by E_c, on a quantity comparable across channels; clamping
      the raw ratio gave an effective cap of w_max / E_c, loosest where the tail is heaviest.
      R_c restores mean 1 after the clamp, so the realized maximum is w_max / R_c.
    - `gamma >= 1` and a small `w_min` matter; the reference level barely does, because E_c
      absorbs its scale before the clamp.
    """
    raw = w_min + (signal / reference) ** gamma
    return (raw / expectation).clamp(max=w_max) / renormalizer


def _sincos_pos_embed(dim: int, grid_size: int) -> Tensor:
    """Fixed 2D sine-cosine position embedding `(1, 1 + grid_size**2, dim)`.

    The MAE reference layout: the class token's row is 0, the first half of `dim` encodes the
    column, the second the row.
    """
    assert dim % 4 == 0, f"position embedding dim {dim} is not divisible by 4"
    omega = 1.0 / 10000 ** (torch.arange(dim // 4, dtype=torch.float32) / (dim / 4))
    position = torch.arange(grid_size, dtype=torch.float32)
    row, col = torch.meshgrid(position, position, indexing="ij")

    def axis(pos: Tensor) -> Tensor:
        angle = pos.reshape(-1, 1) * omega
        return torch.cat([angle.sin(), angle.cos()], dim=1)

    return torch.cat([torch.zeros(1, dim), torch.cat([axis(col), axis(row)], dim=1)])[None]


def _init_mae(module: nn.Module) -> None:
    """MAE initialization of linear and norm layers."""
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.constant_(module.bias, 0)
    elif isinstance(module, nn.LayerNorm):
        nn.init.constant_(module.bias, 0)
        nn.init.constant_(module.weight, 1.0)


def _gather(tokens: Tensor, index: Tensor) -> Tensor:
    """`tokens[b, index[b]]` for `(B, N, D)` tokens and `(B, K)` indices."""
    return tokens.gather(1, index.unsqueeze(-1).expand(-1, -1, tokens.shape[-1]))


class MAE(pl.LightningModule):
    """Masked autoencoder; the loss is `reconstruction + alpha * L_corr`.

    With both switches off the loss is the plain MSE over masked patches.
    """

    def __init__(self, config: MAEConfig, in_chans: int, tile_size: int):
        super().__init__()
        # Plain data: a custom class in the hyperparameters fails torch's `weights_only` load of
        # the checkpoint (docs/findings.md 25).
        self.save_hyperparameters(
            {"config": config.model_dump(mode="json"), "in_chans": in_chans, "tile_size": tile_size}
        )
        assert tile_size % config.patch_size == 0, (
            f"tile_size={tile_size} not divisible by patch_size={config.patch_size}"
        )
        self.config = config
        self.in_chans = in_chans
        self.patch_size = config.patch_size
        grid = tile_size // config.patch_size
        self.num_patches = grid * grid
        self.num_keep = int(self.num_patches * (1 - config.mask_ratio))
        assert self.num_keep >= 1, f"mask_ratio={config.mask_ratio} keeps no patch of {self.num_patches}"

        # timm names its ViT widths with a 16 px patch at 224 px; patch_size and img_size override both.
        self.encoder = timm.create_model(
            f"{config.model_name}_patch16_224",
            in_chans=in_chans,
            img_size=tile_size,
            patch_size=config.patch_size,
            num_classes=0,
        )
        embed_dim = self.encoder.embed_dim
        self.decoder_embed = nn.Linear(embed_dim, config.decoder_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, config.decoder_dim))
        self.register_buffer("decoder_pos_embed", _sincos_pos_embed(config.decoder_dim, grid))
        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        self.decoder_blocks = nn.Sequential(
            *[
                Block(config.decoder_dim, config.decoder_num_heads, mlp_ratio=4.0, qkv_bias=True, norm_layer=norm_layer)
                for _ in range(config.decoder_depth)
            ]
        )
        self.decoder_norm = norm_layer(config.decoder_dim)
        self.decoder_pred = nn.Linear(config.decoder_dim, config.patch_size**2 * in_chans)

        self.apply(_init_mae)
        # The patch projection is initialized as the linear layer it is, not as a conv.
        weight = self.encoder.patch_embed.proj.weight.data
        nn.init.xavier_uniform_(weight.view(weight.shape[0], -1))
        nn.init.normal_(self.encoder.cls_token, std=0.02)
        nn.init.normal_(self.mask_token, std=0.02)
        self.encoder.pos_embed.data.copy_(_sincos_pos_embed(embed_dim, grid))
        self.encoder.pos_embed.requires_grad = False

        # Built after the MAE initialization: the head keeps torch's default init, as the runs of
        # the earlier study did.
        self.corr_head = None
        if isinstance(config.corr, CorrOn):
            assert in_chans >= 2, f"a correlation loss needs at least 2 channels, got in_chans={in_chans}"
            self.corr_head = nn.Sequential(
                nn.Linear(embed_dim, embed_dim // 2),
                nn.GELU(),
                nn.Linear(embed_dim // 2, in_chans * (in_chans - 1) // 2),
            )

        # Persistent buffers: the statistics are part of the run and travel in every checkpoint.
        # NaN until `fit_patch_weighting` sets them; `losses` refuses to train on NaN.
        if isinstance(config.patch_weighting, PatchWeightingOn):
            for name in ("reference", "expectation", "renormalizer"):
                self.register_buffer(name, torch.full((in_chans,), float("nan")))

    def _patchify(self, tiles: Tensor) -> Tensor:
        """`(B, C, H, W)` -> `(B, N, p*p*C)`, (pixel, channel) interleaved."""
        b, c, h, w = tiles.shape
        p, g = self.patch_size, h // self.patch_size
        assert (c, h, w) == (self.in_chans, g * p, g * p) and g * g == self.num_patches, (
            f"expected tiles (B, {self.in_chans}, H, W) with {self.num_patches} patches, got {tuple(tiles.shape)}"
        )
        patches = torch.einsum("nchpwq->nhwpqc", tiles.reshape(b, c, g, p, g, p))
        return patches.reshape(b, self.num_patches, p * p * c)

    def _patch_signal(self, patches: Tensor) -> Tensor:
        """`(..., p*p*C)` -> `(..., C)`: the mean over all pixels, zeros included.

        This measures intensity times extent; a mean over non-zero pixels would score a patch
        with one bright pixel like a covered one.
        """
        return patches.unflatten(-1, (self.patch_size**2, self.in_chans)).mean(dim=-2)

    def _mask(self, batch_size: int, device: torch.device, generator: torch.Generator | None) -> tuple[Tensor, Tensor]:
        """Random `(keep, masked)` patch indices, `(B, num_keep)` and `(B, N - num_keep)`.

        Drawn from `generator`, or from torch's global generator if it is None.
        """
        order = torch.rand(batch_size, self.num_patches, device=device, generator=generator).argsort(dim=1)
        return order[:, : self.num_keep], order[:, self.num_keep :]

    def _encode(self, tiles: Tensor, keep: Tensor | None = None) -> Tensor:
        """Encoder tokens `(B, 1 + K, D)`, class token first; all patches if no `keep`."""
        vit = self.encoder
        tokens = vit.patch_embed(tiles) + vit.pos_embed[:, 1:]
        if keep is not None:
            tokens = _gather(tokens, keep)
        cls = (vit.cls_token + vit.pos_embed[:, :1]).expand(len(tiles), -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)
        return vit.norm(vit.blocks(vit.norm_pre(tokens)))

    def _pool(self, tokens: Tensor) -> Tensor:
        """The tile vector: the mean of the patch tokens, without the class token.

        Not the class token: L_corr would train it as a private readout that the probe then
        reads. The mean has no free parameter of its own, so an L_corr gradient must flow into
        the shared representation (docs/findings.md 13).
        """
        return tokens[:, 1:].mean(dim=1)

    def _decode(self, encoded: Tensor, keep: Tensor, masked: Tensor) -> Tensor:
        """Pixel predictions `(B, M, p*p*C)` for the masked patches."""
        visible = self.decoder_embed(encoded)
        # Scatter needs one dtype, and under autocast the linear output is half precision.
        visible = visible.type_as(self.mask_token)
        patches = self.mask_token.expand(len(encoded), self.num_patches, -1)
        patches = patches.scatter(1, keep.unsqueeze(-1).expand(-1, -1, visible.shape[-1]), visible[:, 1:])
        tokens = torch.cat([visible[:, :1], patches], dim=1) + self.decoder_pos_embed
        tokens = self.decoder_norm(self.decoder_blocks(tokens))[:, 1:]
        return self.decoder_pred(_gather(tokens, masked))

    def _reconstruct(self, tiles: Tensor, generator: torch.Generator | None) -> tuple[Tensor, Tensor, Tensor]:
        """One masked pass: `(encoded tokens, masked-patch predictions, targets)`."""
        keep, masked = self._mask(len(tiles), tiles.device, generator)
        encoded = self._encode(tiles, keep)
        return encoded, self._decode(encoded, keep, masked), _gather(self._patchify(tiles), masked)

    def losses(self, tiles: Tensor, generator: torch.Generator | None) -> dict[str, Tensor]:
        """The loss and its terms for a batch of normalized tiles `(B, C, H, W)`.

        The masks are drawn from `generator`, or from torch's global generator if it is None.

        `mse_loss` is the unweighted MSE in every configuration, so it compares across loss variants;
        `weighted_mse_loss` is a different quantity and does not (docs/findings.md 14).
        """
        encoded, pred, target = self._reconstruct(tiles, generator)
        squared_error = self._patch_signal((pred - target).pow(2))  # (B, M, C)
        terms = {"mse_loss": squared_error.mean()}
        reconstruction = terms["mse_loss"]

        weighting = self.config.patch_weighting
        if isinstance(weighting, PatchWeightingOn):
            stats = torch.stack([self.reference, self.expectation, self.renormalizer])
            assert torch.isfinite(stats).all(), "patch-weighting statistics are unset: call fit_patch_weighting"
            # Weighted by the target, a fixed property of the data, not by the residual: that
            # would be hard-example mining, which on noisy targets chases noise.
            weights = patch_weights(
                self._patch_signal(target),
                self.reference,
                self.expectation,
                self.renormalizer,
                w_min=weighting.w_min,
                gamma=weighting.gamma,
                w_max=weighting.w_max,
            )
            reconstruction = terms["weighted_mse_loss"] = (squared_error * weights).mean()

        terms["loss"] = reconstruction
        if isinstance(self.config.corr, CorrOn):
            terms["corr_loss"] = correlation_loss(self.corr_head(self._pool(encoded)), tiles)
            weighted_corr = self.config.corr.alpha * terms["corr_loss"]
            terms["loss"] = reconstruction + weighted_corr
            # The realized share is what tells whether alpha matters; it cannot be read off alpha.
            terms["corr_weighted_share"] = weighted_corr / terms["loss"]
        return terms

    def training_step(self, tiles: Tensor, batch_idx: int) -> Tensor:
        """Log every loss term under `train/` and return the loss.

        `tiles` is a batch `(B, C, H, W)` of `TileDataModule`'s, augmented.
        """
        terms = self.losses(tiles, None)
        for name, value in terms.items():
            self.log(f"train/{name}", value, prog_bar=name == "loss", batch_size=len(tiles))
        return terms["loss"]

    def on_before_optimizer_step(self, optimizer: torch.optim.Optimizer) -> None:
        """Log the total L2 norm of the gradients as `train/grad_norm`."""
        grads = [p.grad for p in self.parameters() if p.grad is not None]
        self.log("train/grad_norm", torch.nn.utils.get_total_norm(grads))

    def on_validation_epoch_start(self) -> None:
        """Reset the validation masks' own generator, so every pass draws the same masks."""
        # Not the global generator: validation would then shift the training masks, and its
        # interval would change what trains. The seed is fixed: the val curve compares across loss
        # variants.
        self.val_generator = torch.Generator(device=self.device).manual_seed(0)

    def validation_step(self, tiles: Tensor, batch_idx: int) -> None:
        """Log every loss term under `val/`: a sanity curve, never a selection criterion."""
        for name, value in self.losses(tiles, self.val_generator).items():
            self.log(f"val/{name}", value, batch_size=len(tiles))

    @torch.no_grad()
    def fit_patch_weighting(self, tiles: Iterable[Tensor]) -> None:
        """Set the weighting statistics from the first `num_reference_tiles` tiles.

        `tiles` yields batches `(B, C, H, W)` of normalized, unaugmented training tiles of this
        fold, in a random order; held-out tiles would leak into the objective. Call once
        before `trainer.fit`; the statistics are then saved in every checkpoint.
        """
        weighting = self.config.patch_weighting
        assert isinstance(weighting, PatchWeightingOn), "patch weighting is off; there is nothing to fit"
        signal, seen = [], 0
        for batch in tiles:
            batch = batch[: weighting.num_reference_tiles - seen]
            signal.append(self._patch_signal(self._patchify(batch)).flatten(0, 1).float().cpu())
            seen += len(batch)
            if seen == weighting.num_reference_tiles:
                break
        assert seen == weighting.num_reference_tiles, (
            f"num_reference_tiles={weighting.num_reference_tiles} but the tiles ran out after {seen}"
        )
        stats = reference_statistics(
            torch.cat(signal).numpy(),
            reference_level=weighting.reference_level,
            w_min=weighting.w_min,
            gamma=weighting.gamma,
            w_max=weighting.w_max,
        )
        for buffer, value in zip((self.reference, self.expectation, self.renormalizer), stats):
            buffer.copy_(value)

    def embed(self, tiles: Tensor) -> Tensor:
        """The pooled encoder output `(B, D)` of unmasked tiles.

        The same pooling that L_corr trains: in training the head sees the mean of the visible
        patch tokens only, here the mean of all patch tokens.
        """
        return self._pool(self._encode(tiles))

    def configure_optimizers(self) -> dict:
        """AdamW with MAE's decay groups; warmup from `1e-3 * lr`, then cosine to 0.

        The LR warms up linearly, then decays by a cosine to 0 at `max_steps`. Past `max_steps` the
        cosine rises again: the trainer must stop there, as `train` builds it. `max_steps` comes
        from the config, not the trainer: `trainer.estimated_stepping_batches` is inf for
        epoch-unbounded runs, which flattens the cosine into a constant peak LR.
        """
        config = self.config
        # MAE pretraining's groups (timm's): biases and one-dimensional parameters (norms) are not
        # decayed; every other trainable parameter is, the class and mask tokens included.
        # Frozen parameters (the fixed position embedding) are in no group.
        groups = param_groups_weight_decay(self, config.weight_decay)
        optimizer = torch.optim.AdamW(groups, lr=config.lr, betas=config.betas)
        scheduler = SequentialLR(
            optimizer,
            schedulers=[
                LinearLR(optimizer, start_factor=1e-3, end_factor=1.0, total_iters=config.warmup_steps),
                CosineAnnealingLR(optimizer, T_max=config.max_steps - config.warmup_steps, eta_min=0.0),
            ],
            milestones=[config.warmup_steps],
        )
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}
