"""Tiles as torch tensors: cropped from the raw Zarr, normalized, augmented.

The pixels come from the (channel, y, x) float32 Zarr array of each tissue, channels in panel
order (ADR 0003); which tiles, and the normalization with its statistics, come from the prepared
dataset. Training preloads a fold's tiles into shared memory and augments its batches on the
training device; augmentation is for training only.
"""

import math
import mmap
import multiprocessing
import queue
import threading
from collections.abc import Collection, Iterator
from concurrent.futures import ProcessPoolExecutor
from typing import Literal

import lightning.pytorch as pl
import numpy as np
import torch
import zarr
from pydantic import model_validator
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from ml4spatialbio.dataset import PreparedDataset
from ml4spatialbio.identity import Config

Split = Literal["train", "val", "test"]

# One decode thread per process: the processes (DataLoader workers, `preload`) are the
# parallelism. Zarr's default pool of one thread per CPU in each of 15 workers gave each thread its
# own glibc malloc arena, holding freed ~11 MB chunk buffers: 1.1 GB private per worker on Cords,
# 0.8 GB with one thread, which is also faster (jobs 35500807, 35500967-35500968). Set at import,
# before any read; forked processes inherit it.
zarr.config.set({"threading.max_workers": 1})


class Augmentation(Config):
    """Training augmentations of a normalized tile (findings 16: no additive offset)."""

    flip: bool  # horizontal and vertical, each with probability 1/2
    rotate: bool  # by k * 90 degrees, k uniform in 0..3
    # Each channel times a factor uniform in [low, high]. Scale-free, so a sparse marker is
    # perturbed in proportion to its own signal.
    intensity_scale: tuple[float, float]

    @model_validator(mode="after")
    def _positive_range(self) -> "Augmentation":
        """Refuse an `intensity_scale` that is not `0 < low <= high`."""
        low, high = self.intensity_scale
        assert 0 < low <= high, f"intensity_scale needs 0 < low <= high, got {self.intensity_scale}"
        return self


def augment(tiles: Tensor, augmentation: Augmentation, generator: torch.Generator) -> Tensor:
    """`tiles` `(B, C, H, W)`, each randomly flipped, rotated and scaled per channel.

    Draws per tile from `generator`, on the tiles' device. Tiles are square, so a rotation is a
    transpose and flips.
    """
    n, channels = tiles.shape[:2]

    def draw(high: int) -> Tensor:
        return torch.randint(high, (n, 1, 1, 1), device=tiles.device, generator=generator)

    if augmentation.flip:
        for dim in (-1, -2):
            tiles = torch.where(draw(2) == 1, tiles.flip(dim), tiles)
    if augmentation.rotate:
        # k * 90 degrees: transpose for odd k, then flip rows for k in {1, 2} and columns for k in
        # {2, 3}. `torch.where` keeps every tile's own k in one pass, with no host sync.
        k = draw(4)
        tiles = torch.where(k % 2 == 1, tiles.transpose(-2, -1), tiles)
        tiles = torch.where((k == 1) | (k == 2), tiles.flip(-2), tiles)
        tiles = torch.where(k >= 2, tiles.flip(-1), tiles)
    low, high = augmentation.intensity_scale
    scale = torch.empty(n, channels, 1, 1, device=tiles.device).uniform_(low, high, generator=generator)
    return tiles * scale


class TileDataset(Dataset):
    """The normalized tiles of the patients in `splits` of `fold`, in table order.

    An item is `(tile, tile_id)`, `tile` a float32 `(C, tile_size, tile_size)` tensor in panel
    order, normalized with the statistics of `fold`. Every tile of the dataset, in a fixed order:
    `splits=("train", "val", "test")`.
    """

    def __init__(
        self,
        dataset: PreparedDataset,
        fold: int,
        splits: Collection[Split],
    ):
        split_table = dataset.splits()
        assert fold in set(split_table.fold), f"{dataset.paths.splits_path} has no fold {fold}"
        in_fold = split_table[split_table.fold == fold]
        patients = in_fold.patient_id[in_fold.split.isin(splits)]
        tissues = dataset.tissues()
        tissues = tissues[tissues.patient_id.isin(patients)]
        tiles = dataset.tiles()
        tiles = tiles[tiles.tissue_id.isin(tissues.tissue_id)]
        if tiles.empty:
            raise ValueError(f"{dataset.paths.root}: fold {fold} has no tile in splits {sorted(splits)}")

        panel = dataset.panel()
        names = panel.channel_name
        table = dataset.normalization()
        table = table[table.fold == fold]
        # (tiles, C) per statistic, in panel order: the values of each tile's tissue in `fold`.
        self.statistics = {
            statistic: rows.pivot(index="tissue_id", columns="channel_name", values="value")
            .loc[tiles.tissue_id, names]
            .to_numpy(np.float32)
            for statistic, rows in table.groupby("statistic")
        }
        self.normalization = dataset.config.normalization
        self.channel_index = panel.channel_index.to_numpy()
        self.size = dataset.config.tile_size
        # Plain arrays, not a DataFrame: `iloc` per item costs more than the tile's arithmetic.
        image_path = dict(zip(tissues.tissue_id, tissues.image_path))
        self.image_paths = np.array([str(dataset.image_path(image_path[t])) for t in tiles.tissue_id])
        self.tissue_ids = tiles.tissue_id.to_numpy()
        self.tile_ids = tiles.tile_id.tolist()
        self.origins = tiles[["y", "x"]].to_numpy()
        # Filled per process on first read: nothing is opened before the DataLoader starts its
        # workers, and each worker opens a tissue's array once. Opening one costs 2-3.6 ms against
        # 25-30 ms per tile read (jobs 35499687, 35499688).
        self.arrays: dict[str, zarr.Array] = {}

    def __len__(self) -> int:
        return len(self.tile_ids)

    def open(self, path: str) -> zarr.Array:
        """Open the image at `path`; refuse it unless float32."""
        array = zarr.open_array(path, mode="r")
        # The normalization and its statistics assume the contract's float32 counts, not integer codes.
        assert array.dtype == np.float32, f"{path}: dtype {array.dtype}, the tissues contract says float32"
        return array

    def __getitem__(self, index: int) -> tuple[Tensor, str]:
        path = self.image_paths[index]
        if path not in self.arrays:
            self.arrays[path] = self.open(path)
        y, x = self.origins[index]
        # All channels, then the panel's: a chunk holds every channel, so this reads no more bytes.
        raw = self.arrays[path][:, y : y + self.size, x : x + self.size][self.channel_index]
        statistics = {name: values[index] for name, values in self.statistics.items()}
        tile = torch.from_numpy(self.normalization.apply(raw, statistics))
        return tile, self.tile_ids[index]


# The dataset and the array that `preload` fills; set before the fork, so every process inherits it.
_preloading: tuple[TileDataset, np.ndarray]


def _fill(indices: list[int]) -> None:
    """Write the tiles at `indices`, all of one tissue, into the shared array."""
    tiles, out = _preloading
    path = tiles.image_paths[indices[0]]
    # The whole image in the dataset's per-process cache: `__getitem__` crops each tile from
    # memory, the same pixels, without decoding a chunk once for every tile it overlaps.
    tiles.arrays[path] = tiles.open(path)[:]
    for index in indices:
        out[index] = tiles[index][0].numpy()
    del tiles.arrays[path]


def preload(tiles: TileDataset, processes: int) -> Tensor:
    """The items of `tiles` as one `(n, C, H, W)` float32 tensor in shared memory.

    `processes` forked processes work through the tissues, largest first so that no big one is
    left for last; each reads a tissue's image once and writes its tiles in place.
    """
    global _preloading
    shape = (len(tiles), len(tiles.channel_index), tiles.size, tiles.size)
    # Anonymous and shared: the forked processes write straight into the array that training reads.
    out = np.frombuffer(mmap.mmap(-1, math.prod(shape) * 4), np.float32).reshape(shape)
    _preloading = tiles, out
    by_tissue: dict[str, list[int]] = {}
    for index, path in enumerate(tiles.image_paths):
        by_tissue.setdefault(path, []).append(index)
    # An executor, not a Pool: it raises when a process dies (an OOM kill), where a Pool waits forever.
    with ProcessPoolExecutor(processes, mp_context=multiprocessing.get_context("fork")) as executor:
        list(executor.map(_fill, sorted(by_tissue.values(), key=len, reverse=True)))
    return torch.from_numpy(out)


class _TrainBatches:
    """Batches of `tiles` in a new seeded order each epoch, augmented on `device`.

    Order and augmentation draw from generators of their own, seeded with `seed`: on one device
    type (the CPU and CUDA generators differ), they then depend on `seed` alone, not on how much of
    the global generators model construction consumed.
    """

    def __init__(self, tiles: Tensor, batch_size: int, augmentation: Augmentation, seed: int, device: torch.device):
        self.tiles = tiles
        self.batch_size = batch_size
        self.augmentation = augmentation
        self.device = device
        self.order = torch.Generator().manual_seed(seed)
        self.draws = torch.Generator(device).manual_seed(seed)
        if device.type == "cuda":
            shape = (batch_size, *tiles.shape[1:])
            self.pinned = [torch.empty(shape).pin_memory() for _ in range(2)]
            self.on_device = [torch.empty(shape, device=device) for _ in range(2)]
            # Kept across epochs with the buffers: the last epoch's `read` events order the next
            # epoch's first copies after its final augmentations.
            self.side = torch.cuda.Stream(device)
            self.copied = [torch.cuda.Event() for _ in range(2)]
            self.read = [torch.cuda.Event() for _ in range(2)]

    def __len__(self) -> int:
        return math.ceil(len(self.tiles) / self.batch_size)

    def __iter__(self) -> Iterator[Tensor]:
        # Sorted within a batch: the gather then reads the shared array in address order.
        batches = [
            index.sort().values
            for index in torch.randperm(len(self.tiles), generator=self.order).split(self.batch_size)
        ]
        if self.device.type == "cuda":
            yield from self._overlapped(batches)
            return
        for index in batches:  # on CPU (the tests) there are no pinned buffers or streams to overlap
            yield augment(self.tiles[index], self.augmentation, self.draws)

    def _overlapped(self, batches: list[Tensor]) -> Iterator[Tensor]:
        """The CUDA path: gather, copy and compute of consecutive batches overlap.

        A thread gathers batch k + 2 into one of two pinned buffers while a side stream copies
        batch k + 1 into one of two device buffers and the default stream computes on batch k.
        Without the side stream the copy does not overlap compute (findings 56).
        """
        free = [threading.Semaphore() for _ in range(2)]
        stop = threading.Event()
        gathered: queue.Queue[Tensor | BaseException] = queue.Queue()

        def gather() -> None:
            try:
                for k, index in enumerate(batches):
                    free[k % 2].acquire()
                    if stop.is_set():
                        return
                    # `index_select` releases the GIL and splits the copy over threads; `np.take` is
                    # single-threaded and caps training at ~8 steps/s (findings 56).
                    gathered.put(torch.index_select(self.tiles, 0, index, out=self.pinned[k % 2][: len(index)]))
            except BaseException as error:  # handed to the training thread, which would wait forever
                gathered.put(error)

        side, default = self.side, torch.cuda.current_stream(self.device)
        copied, read = self.copied, self.read

        def copy(k: int) -> Tensor:
            pinned = gathered.get()
            if isinstance(pinned, BaseException):
                raise pinned
            on_device = self.on_device[k % 2][: len(pinned)]
            side.wait_event(read[k % 2])  # the augmentation of batch k - 2 has read this buffer
            with torch.cuda.stream(side):
                on_device.copy_(pinned, non_blocking=True)
            copied[k % 2].record(side)
            return on_device

        thread = threading.Thread(target=gather, daemon=True)
        thread.start()
        try:
            following = copy(0)
            for k in range(len(batches)):
                current = following
                copied[k % 2].synchronize()
                free[k % 2].release()  # the pinned buffer of batch k is copied: the gather may refill it
                following = copy(k + 1) if k + 1 < len(batches) else None
                default.wait_event(copied[k % 2])
                # A new tensor: the device buffer is free again once the augmentation has read it,
                # whenever Lightning runs the step (it fetches one batch ahead).
                tiles = augment(current, self.augmentation, self.draws)
                read[k % 2].record(default)
                yield tiles
        finally:
            # An epoch left early (fast_dev_run, max_steps, an error) would leave the gather blocked.
            stop.set()
            for semaphore in free:
                semaphore.release()
            # `gathered` is unbounded and the releases free a blocked acquire, so the join returns;
            # neither the gather nor a pending copy then outlives the epoch.
            thread.join()
            side.synchronize()


class TileDataModule(pl.LightningDataModule):
    """Train (augmented, shuffled) and val (neither) batches of one fold, preloaded.

    The fold's training and validation tiles are read once, normalized and unaugmented, into
    shared memory (`preload`); a batch is a float32 `(B, C, H, W)` tensor.
    """

    def __init__(
        self,
        dataset: PreparedDataset,
        fold: int,
        augmentation: Augmentation,
        batch_size: int,
        preload_processes: int,
        seed: int,
    ):
        super().__init__()
        # Validation first: each preload process holds a whole image, and the largest images come
        # first, so they then meet the smaller array in memory, not the full training one.
        self.val = preload(TileDataset(dataset, fold, ["val"]), preload_processes)
        self.train = preload(TileDataset(dataset, fold, ["train"]), preload_processes)
        self.augmentation = augmentation
        self.batch_size = batch_size
        self.seed = seed

    def train_dataloader(self) -> _TrainBatches:
        """The fold's training tiles, augmented on the training device, in a new order each epoch."""
        return _TrainBatches(
            self.train, self.batch_size, self.augmentation, self.seed, self.trainer.strategy.root_device
        )

    def val_dataloader(self) -> DataLoader:
        """The fold's validation tiles, unaugmented, in a fixed order."""
        # A DataLoader, not `split`: Lightning takes a tuple for several loaders. Its own generator:
        # each pass draws a seed, which would otherwise shift the global one.
        return DataLoader(self.val, self.batch_size, generator=torch.Generator())
