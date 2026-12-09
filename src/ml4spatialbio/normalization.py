"""A dataset config's `normalization`: how a raw tile becomes model input.

ADR 0003. Each variant holds its own maths (`contribution`, `statistics`, `apply`), so no other code
dispatches on it.
"""

from typing import Annotated, ClassVar, Literal, NamedTuple

import numpy as np
from pydantic import Field

from ml4spatialbio.identity import Config


def _arcsinh(raw: np.ndarray, cofactor: float) -> np.ndarray:
    """`arcsinh(raw / cofactor)` of non-negative float32 counts, fast.

    numpy's float32 arcsinh is 7x slower, a third of a worker's time per tile; written out it is
    exact up to float32 rounding (absolute error ~1e-7) for x >= 0, as IMC counts are.
    """
    x = raw / cofactor
    return np.log(x + np.sqrt(x * x + 1))


class ArcsinhClip(Config):
    """The default: `arcsinh(x / cofactor)` clipped at each image's own `quantile`.

    The earlier study's normalization (f096700, `data/normalize.py`): a tissue's clip of a channel
    is the `quantile` of its non-zero arcsinh values over the whole image. Per tissue by
    definition, so the same in every fold (ADR 0007). Not divided by the clip: a rescale would
    equalise channel scales in the reconstruction loss and change the MSE's size against the
    correlation loss (findings 51).
    """

    kind: Literal["arcsinh_clip"]
    cofactor: float = Field(gt=0)
    quantile: float = Field(gt=0, lt=1)

    statistic_names: ClassVar[tuple[str, ...]] = ("clip",)

    def contribution(self, image: np.ndarray, foreground: np.ndarray, tissue_id: str) -> np.ndarray:
        """The clip `(C,)` of `image` (C, H, W); 0 for a channel without a non-zero pixel.

        Exact, in float64 (numpy interpolates a float32 quantile in float32). arcsinh keeps zero
        and order, so the non-zero arcsinh values are those of the non-zero counts. A clip of 0
        makes the channel 0 in this tissue, which is what its counts say.
        """
        clips = np.zeros(len(image))
        for channel, counts in enumerate(image):
            if (nonzero := counts[counts > 0]).size:
                clips[channel] = np.quantile(np.arcsinh(nonzero.astype(np.float64) / self.cofactor), self.quantile)
        return clips

    def statistics(
        self, contributions: dict[str, np.ndarray], train: list[str], channels: list[str]
    ) -> dict[str, np.ndarray]:
        """`clip` `(tissues, C)`: each tissue's own; the training tissues play no part."""
        return {"clip": np.stack(list(contributions.values()))}

    def apply(self, raw: np.ndarray, statistics: dict[str, np.ndarray]) -> np.ndarray:
        """A raw `(C, H, W)` tile in [0, clip] per channel; `(C,)` statistics."""
        return np.minimum(_arcsinh(raw, self.cofactor), statistics["clip"][:, None, None])


class ArcsinhSample(NamedTuple):
    """One tissue's sampled foreground pixels for `ArcsinhFoldClip`."""

    # Per channel, the non-zero arcsinh values among the sampled pixels: only they enter the
    # quantile, and dropping the zeros saves memory while every tissue is held before pooling.
    nonzero: list[np.ndarray]
    weight: float  # the foreground pixels that each sampled pixel stands for


class ArcsinhFoldClip(Config):
    """`arcsinh(x / cofactor)` per channel, clipped at one fold-wide `quantile`.

    The clip of a channel is the `quantile` of the non-zero arcsinh values of the fold's training
    tissues' foreground, estimated from `sample_size` foreground pixels per tissue. Every tissue's
    sample is held before pooling: at most tissues x `sample_size` x C x 4 bytes (1.2 GB for
    Danenberg, 3.3 GB for Cords at 10,000), a quarter to a third of it as only non-zero values are kept.
    """

    kind: Literal["arcsinh_fold_clip"]
    cofactor: float = Field(gt=0)
    quantile: float = Field(gt=0, lt=1)
    sample_size: int = Field(gt=0)  # foreground pixels per tissue

    statistic_names: ClassVar[tuple[str, ...]] = ("clip",)

    def contribution(self, image: np.ndarray, foreground: np.ndarray, tissue_id: str) -> ArcsinhSample:
        """`sample_size` foreground pixels of `image` (C, H, W), uniform, seeded by tissue.

        Each stands for `n / sample_size` of the tissue's `n` foreground pixels, so the weighted
        quantile of the pooled samples is unbiased whatever the tissues' sizes. A tissue with no
        more foreground pixels than `sample_size` gives all of them, each of weight 1: its exact
        contribution.
        """
        pixels = image[:, foreground]
        if not pixels.size:
            raise ValueError(f"{tissue_id} has no foreground pixel: arcsinh_fold_clip samples the foreground")
        if pixels.shape[1] > self.sample_size:
            rng = np.random.default_rng(list(tissue_id.encode()))
            pixels = pixels[:, rng.choice(pixels.shape[1], size=self.sample_size, replace=False)]
        values = _arcsinh(pixels, self.cofactor)
        return ArcsinhSample([v[v > 0] for v in values], foreground.sum() / pixels.shape[1])

    def statistics(
        self, contributions: dict[str, ArcsinhSample], train: list[str], channels: list[str]
    ) -> dict[str, np.ndarray]:
        """`clip` `(tissues, C)`, alike for every tissue: the training samples' quantile."""
        clip = np.empty(len(channels))
        for index, channel in enumerate(channels):
            values = np.concatenate([contributions[t].nonzero[index] for t in train])
            if not values.size:
                raise ValueError(f"channel {channel} has no non-zero sampled pixel in the training tissues")
            weights = np.concatenate(
                [np.full(len(contributions[t].nonzero[index]), contributions[t].weight) for t in train]
            )
            clip[index] = np.quantile(values, self.quantile, weights=weights, method="inverted_cdf")
        return {"clip": np.broadcast_to(clip, (len(contributions), len(channels)))}

    def apply(self, raw: np.ndarray, statistics: dict[str, np.ndarray]) -> np.ndarray:
        """A raw `(C, H, W)` tile in [0, clip] per channel; `(C,)` statistics."""
        return np.minimum(_arcsinh(raw, self.cofactor), statistics["clip"][:, None, None])


class Log1pMoments(NamedTuple):
    """One tissue's foreground summary for `Log1pStandardize`, each `(C,)` but `count`."""

    quantile: np.ndarray  # the tissue's own quantile
    count: int  # foreground pixels
    sum: np.ndarray  # of log1p(min(x, quantile))
    sum_sq: np.ndarray  # of its square


class Log1pStandardize(Config):
    """VirTues' input: clip at the tissue's `quantile`, `log1p`, standardize.

    Per channel. The tissue's `quantile` is over its foreground pixels; `mean` and `std` are over the
    foreground pixels of the fold's training tissues, after the clip and `log1p`. SPORA's
    `quantile_clipping_log1p/uq_0.99_image`, with fold statistics in place of its cohort-wide ones
    (findings 54).
    """

    kind: Literal["log1p_standardize"]
    quantile: float = Field(gt=0, lt=1)

    statistic_names: ClassVar[tuple[str, ...]] = ("quantile", "mean", "std")

    def contribution(self, image: np.ndarray, foreground: np.ndarray, tissue_id: str) -> Log1pMoments:
        """Foreground quantile and moments of `image` (C, H, W), as SPORA's (findings 54).

        Float64: numpy interpolates a float32 quantile in float32, up to 5e-4 off.
        """
        pixels = image[:, foreground].astype(np.float64)
        if not pixels.size:
            raise ValueError(f"{tissue_id} has no foreground pixel: log1p_standardize has no quantile for it")
        quantile = np.quantile(pixels, self.quantile, axis=1)
        values = np.log1p(np.minimum(pixels, quantile[:, None]))
        return Log1pMoments(quantile, pixels.shape[1], values.sum(axis=1), (values**2).sum(axis=1))

    def statistics(
        self, contributions: dict[str, Log1pMoments], train: list[str], channels: list[str]
    ) -> dict[str, np.ndarray]:
        """Each `(tissues, C)`: the tissue's `quantile`; the training `mean` and `std`."""
        count = sum(contributions[t].count for t in train)
        mean = sum(contributions[t].sum for t in train) / count
        variance = sum(contributions[t].sum_sq for t in train) / count - mean**2
        # Near constant: standardizing would amplify noise. log1p values are O(1) (Danenberg's
        # smallest std is 0.13), and float64 rounding of the variance is ~1e-8 relative.
        std_floor = 1e-4
        floor = std_floor * np.maximum(mean, 1)
        if (degenerate := ~(variance > floor**2)).any():
            names = [c for c, d in zip(channels, degenerate) if d]
            raise ValueError(
                f"channels {names} have a std below {std_floor:g} x max(mean, 1) over the training "
                "tissues' foreground: near constant, so standardizing them would amplify noise"
            )
        shape = (len(contributions), len(channels))
        return {
            "quantile": np.stack([c.quantile for c in contributions.values()]),
            "mean": np.broadcast_to(mean, shape),
            "std": np.broadcast_to(np.sqrt(variance), shape),
        }

    def apply(self, raw: np.ndarray, statistics: dict[str, np.ndarray]) -> np.ndarray:
        """A raw `(C, H, W)` tile clipped, `log1p`, standardized; `(C,)` statistics."""
        stat = {name: values[:, None, None] for name, values in statistics.items()}
        # No lower clip: raw counts are non-negative (`prepare` refuses a negative pixel).
        return (np.log1p(np.minimum(raw, stat["quantile"])) - stat["mean"]) / stat["std"]


Normalization = Annotated[ArcsinhClip | ArcsinhFoldClip | Log1pStandardize, Field(discriminator="kind")]
