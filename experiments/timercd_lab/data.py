from __future__ import annotations
import gc
import hashlib
import json
import math
import os
import pickle
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import numpy as np
import torch
from torch.utils.data import Dataset


_DATA_CACHE: dict[str, list[dict[str, Any]]] = {}
_LENGTH_CACHE: dict[str, list[int]] = {}
_MMAP_CACHE: dict[str, "MmapPairedSequence"] = {}
MMAP_CACHE_SUFFIX = ".mmap_f32_i8"
MMAP_FORMAT_VERSION = 1


@dataclass
class Sample:
    x: torch.Tensor
    x0: torch.Tensor
    y: torch.Tensor
    attribute: Any


def mmap_cache_dir(data_path: str | Path) -> Path:
    path = Path(data_path)
    return path.with_name(path.stem + MMAP_CACHE_SUFFIX)


def _read_valid_mmap_meta(data_path: str | Path) -> tuple[Path, dict[str, Any]] | None:
    source = Path(data_path)
    cache_dir = mmap_cache_dir(source)
    meta_path = cache_dir / "meta.json"
    if not meta_path.is_file() or not source.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if meta.get("format_version") != MMAP_FORMAT_VERSION:
        return None
    stat = source.stat()
    if meta.get("source_bytes") != stat.st_size or meta.get("source_mtime_ns") != stat.st_mtime_ns:
        return None
    required = ("offsets.npy", "x.npy", "x0.npy", "y.npy")
    if not all((cache_dir / name).is_file() for name in required):
        return None
    return cache_dir, meta


class MmapPairedSequence:
    """Read-only mmap view over flat float32 (x, x0) and int8 (y) arrays."""

    def __init__(self, cache_dir: Path, meta: dict[str, Any]):
        self.cache_dir = Path(cache_dir)
        self.meta = dict(meta)
        self.offsets = np.load(self.cache_dir / "offsets.npy", mmap_mode="r")
        self.x = np.load(self.cache_dir / "x.npy", mmap_mode="r")
        self.x0 = np.load(self.cache_dir / "x0.npy", mmap_mode="r")
        self.y = np.load(self.cache_dir / "y.npy", mmap_mode="r")
        expected_samples = int(meta["num_samples"])
        expected_points = int(meta["total_points"])
        if len(self.offsets) != expected_samples + 1:
            raise ValueError("Mmap offsets length mismatch")
        if int(self.offsets[-1]) != expected_points or len(self.x) != expected_points:
            raise ValueError("Mmap point count mismatch")
        if self.x.shape != self.x0.shape or len(self.y) != expected_points:
            raise ValueError("Mmap array shape mismatch")
        self._num_samples = expected_samples

    def __len__(self) -> int:
        return self._num_samples

    def lengths(self) -> list[int]:
        return np.diff(np.asarray(self.offsets, dtype=np.int64)).tolist()

    def get_sample(self, index: int) -> Sample:
        start = int(self.offsets[index])
        end = int(self.offsets[index + 1])
        x = torch.from_numpy(np.array(self.x[start:end], dtype=np.float32, copy=True))
        x0 = torch.from_numpy(np.array(self.x0[start:end], dtype=np.float32, copy=True))
        y = torch.from_numpy(np.array(self.y[start:end], dtype=np.int64, copy=True))
        if x.ndim == 1:
            x = x.unsqueeze(-1)
        if x0.ndim == 1:
            x0 = x0.unsqueeze(-1)
        return Sample(x=x, x0=x0, y=y, attribute=None)

    def __getitem__(self, index: int) -> dict[str, Any]:
        start = int(self.offsets[index])
        end = int(self.offsets[index + 1])
        return {
            "time_series": np.array(self.x[start:end], dtype=np.float32, copy=True),
            "normal_time_series": np.array(self.x0[start:end], dtype=np.float32, copy=True),
            "labels": np.array(self.y[start:end], dtype=np.int8, copy=True),
            "attribute": None,
        }


def load_mmap_data(data_path: str | Path) -> MmapPairedSequence | None:
    key = str(Path(data_path).resolve())
    cached = _MMAP_CACHE.get(key)
    if cached is not None:
        valid = _read_valid_mmap_meta(key)
        if valid is not None and valid[1] == cached.meta:
            return cached
        _MMAP_CACHE.pop(key, None)
    valid = _read_valid_mmap_meta(key)
    if valid is None:
        return None
    cache_dir, meta = valid
    seq = MmapPairedSequence(cache_dir, meta)
    _MMAP_CACHE[key] = seq
    return seq


def _write_npy_header(handle, shape: tuple[int, ...], dtype: np.dtype) -> None:
    header = {
        "descr": np.lib.format.dtype_to_descr(np.dtype(dtype)),
        "fortran_order": False,
        "shape": shape,
    }
    np.lib.format.write_array_header_2_0(handle, header)


def _tensor_sha256(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def build_mmap_cache(
    data_path: str | Path,
    verify_samples: int = 32,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Convert a paired pickle dataset to a sidecar float32/int8 mmap cache."""
    source = Path(data_path).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    target_dir = mmap_cache_dir(source)
    if not overwrite:
        existing = _read_valid_mmap_meta(source)
        if existing is not None:
            return existing[1]

    stat = source.stat()
    with source.open("rb") as handle:
        data = pickle.load(handle)
    if not isinstance(data, list) or not data:
        raise ValueError("Paired dataset pickle must be a nonempty list")

    num_samples = len(data)
    offsets = np.zeros(num_samples + 1, dtype=np.int64)
    num_features: int | None = None
    for idx, item in enumerate(data):
        ts = np.asarray(item["time_series"])
        nref = np.asarray(item["normal_time_series"])
        lbl = np.asarray(item["labels"])
        if ts.ndim == 1:
            feat = 1
            length = int(ts.shape[0])
        elif ts.ndim == 2:
            length, feat = int(ts.shape[0]), int(ts.shape[1])
        else:
            raise ValueError(f"Unsupported time_series ndim={ts.ndim} at index {idx}")
        if num_features is None:
            num_features = feat
        elif feat != num_features:
            raise ValueError(f"Inconsistent feature count at index {idx}: {feat} != {num_features}")
        if nref.reshape(length, feat).shape != (length, feat) or lbl.reshape(-1).shape[0] != length:
            raise ValueError(f"Paired sample shape mismatch at index {idx}")
        offsets[idx + 1] = offsets[idx] + length

    total_points = int(offsets[-1])
    assert num_features is not None

    # Record exact reference digests before releasing original float64/int64 arrays.
    probe_indices = sorted(
        {0, num_samples - 1, num_samples // 2}
        | set(random.Random(20261130).sample(range(num_samples), min(verify_samples, num_samples)))
    )
    expected_digests: dict[int, tuple[str, str, str]] = {}
    for idx in probe_indices:
        item = data[idx]
        x_ref = torch.as_tensor(item["time_series"], dtype=torch.float32)
        x0_ref = torch.as_tensor(item["normal_time_series"], dtype=torch.float32)
        y_ref = torch.as_tensor(item["labels"], dtype=torch.long)
        if x_ref.ndim == 1:
            x_ref = x_ref.unsqueeze(-1)
        if x0_ref.ndim == 1:
            x0_ref = x0_ref.unsqueeze(-1)
        expected_digests[idx] = (_tensor_sha256(x_ref), _tensor_sha256(x0_ref), _tensor_sha256(y_ref))

    tmp_dir = target_dir.with_name(target_dir.name + f".tmp_{os.getpid()}")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        np.save(tmp_dir / "offsets.npy", offsets)
        x_shape = (total_points, num_features)
        y_shape = (total_points,)
        with (
            (tmp_dir / "x.npy").open("wb") as fx,
            (tmp_dir / "x0.npy").open("wb") as fx0,
            (tmp_dir / "y.npy").open("wb") as fy,
        ):
            _write_npy_header(fx, x_shape, np.float32)
            _write_npy_header(fx0, x_shape, np.float32)
            _write_npy_header(fy, y_shape, np.int8)
            for idx in range(num_samples):
                item = data[idx]
                length = int(offsets[idx + 1] - offsets[idx])
                x_arr = np.asarray(item["time_series"], dtype=np.float32).reshape(length, num_features)
                x0_arr = np.asarray(item["normal_time_series"], dtype=np.float32).reshape(length, num_features)
                y_raw = np.asarray(item["labels"]).reshape(length)
                y_i64 = y_raw.astype(np.int64, copy=False)
                if y_i64.size and (int(y_i64.min()) < -128 or int(y_i64.max()) > 127):
                    raise ValueError(f"Label out of int8 range at index {idx}")
                y_arr = y_i64.astype(np.int8, copy=False)
                fx.write(np.ascontiguousarray(x_arr).tobytes())
                fx0.write(np.ascontiguousarray(x0_arr).tobytes())
                fy.write(np.ascontiguousarray(y_arr).tobytes())
                # Release Python references progressively to lower peak memory pressure.
                data[idx] = None
                if (idx + 1) % 20000 == 0:
                    fx.flush()
                    fx0.flush()
                    fy.flush()
                    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                        for fh in (fx, fx0, fy):
                            try:
                                os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                            except OSError:
                                pass
        del data
        gc.collect()

        meta = {
            "format_version": MMAP_FORMAT_VERSION,
            "source_name": source.name,
            "source_bytes": stat.st_size,
            "source_mtime_ns": stat.st_mtime_ns,
            "num_samples": num_samples,
            "num_features": num_features,
            "total_points": total_points,
            "x_dtype": "float32",
            "x0_dtype": "float32",
            "y_dtype": "int8",
            "offsets_dtype": "int64",
            "verified_bitwise_samples": len(probe_indices),
        }
        # Verify bitwise equivalence on all probe samples before publishing.
        seq = MmapPairedSequence(tmp_dir, meta)
        for idx, expected in expected_digests.items():
            sample = seq.get_sample(idx)
            actual = (_tensor_sha256(sample.x), _tensor_sha256(sample.x0), _tensor_sha256(sample.y))
            if actual != expected:
                raise RuntimeError(f"Bitwise verification failed at sample index {idx}")
        del seq

        (tmp_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        if target_dir.exists():
            shutil.rmtree(target_dir)
        tmp_dir.rename(target_dir)
        _MMAP_CACHE.pop(str(source), None)
        _LENGTH_CACHE.pop(str(source), None)
        return meta
    except Exception:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        raise


def load_data(data_path: str | Path) -> list[dict[str, Any]]:
    key = str(Path(data_path).resolve())
    if key not in _DATA_CACHE:
        with Path(key).open("rb") as handle:
            _DATA_CACHE[key] = pickle.load(handle)
    return _DATA_CACHE[key]


def sample_lengths(data_path: str | Path) -> list[int]:
    """Sequence lengths in dataset order, preferring the mmap cache when valid."""
    key = str(Path(data_path).resolve())
    if key not in _LENGTH_CACHE:
        mmap_seq = load_mmap_data(key)
        if mmap_seq is not None:
            _LENGTH_CACHE[key] = mmap_seq.lengths()
        else:
            _LENGTH_CACHE[key] = [int(len(item["time_series"])) for item in load_data(key)]
    return _LENGTH_CACHE[key]


class PairedTimeSeriesDataset(Dataset):
    def __init__(self, data_path: str | Path, indices: list[int]):
        self.data_path = Path(data_path)
        mmap_seq = load_mmap_data(self.data_path)
        self._mmap = mmap_seq
        self.data = mmap_seq if mmap_seq is not None else load_data(self.data_path)
        self.indices = list(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> Sample:
        sample_index = self.indices[index]
        if self._mmap is not None:
            return self._mmap.get_sample(sample_index)
        sample = self.data[sample_index]
        x = torch.as_tensor(sample["time_series"], dtype=torch.float32)
        x0 = torch.as_tensor(sample["normal_time_series"], dtype=torch.float32)
        y = torch.as_tensor(sample["labels"], dtype=torch.long)
        if x.ndim == 1:
            x = x.unsqueeze(-1)
        if x0.ndim == 1:
            x0 = x0.unsqueeze(-1)
        if x.shape != x0.shape or x.shape[0] != y.shape[0]:
            raise ValueError(
                f"Paired sample shape mismatch: x={tuple(x.shape)}, "
                f"x0={tuple(x0.shape)}, y={tuple(y.shape)}"
            )
        return Sample(x=x, x0=x0, y=y, attribute=sample.get("attribute"))


def collate_samples(batch: list[Sample]) -> dict[str, Any]:
    if not batch:
        raise ValueError("empty batch")
    features = batch[0].x.shape[-1]
    if any(item.x.shape[-1] != features for item in batch):
        raise ValueError("inconsistent feature count")

    # Match original preprocessing: batch statistics come from observed X and
    # are applied to both X and paired X0.
    observed = torch.cat([item.x for item in batch], dim=0)
    mean = observed.mean(dim=0, keepdim=True)
    std = observed.std(dim=0, keepdim=True) + 1e-4
    xs = [(item.x - mean) / std for item in batch]
    x0s = [(item.x0 - mean) / std for item in batch]
    ys = [item.y for item in batch]
    lengths = [item.x.shape[0] for item in batch]

    x = torch.nn.utils.rnn.pad_sequence(xs, batch_first=True, padding_value=0.0)
    x0 = torch.nn.utils.rnn.pad_sequence(x0s, batch_first=True, padding_value=0.0)
    y = torch.nn.utils.rnn.pad_sequence(ys, batch_first=True, padding_value=-1)
    valid = torch.zeros(len(batch), max(lengths), dtype=torch.bool)
    for row, length in enumerate(lengths):
        valid[row, :length] = True
    return {
        "x": x,
        "x0": x0,
        "y": y,
        "valid": valid,
        "lengths": lengths,
        "attribute": [item.attribute for item in batch],
    }


def load_indices(
    data_path: str | Path,
    train_ratio: float,
    seed: int,
    max_samples: int | None = None,
) -> tuple[list[int], list[int]]:
    mmap_seq = load_mmap_data(data_path)
    total = len(mmap_seq) if mmap_seq is not None else len(load_data(data_path))
    permutation = list(range(total))
    random.Random(seed).shuffle(permutation)
    if max_samples is not None:
        if isinstance(max_samples, bool) or not isinstance(max_samples, int) or max_samples < 2 or max_samples > total:
            raise ValueError(f"split.max_samples must be in [2, {total}], got {max_samples!r}")
        permutation = permutation[:max_samples]
        total = max_samples
    train_size = int(total * train_ratio)
    return permutation[:train_size], permutation[train_size:]


class LengthBucketBatchSampler:
    """Group similar-length samples into the same batch to cut padding waste.

    A batch is padded to its longest sample, so mixing short and long series makes
    every forward pass pay for zeros. Samples are sorted by length once, cut into
    pools of batch_size * bucket_multiplier, and only the pool order and the order
    inside each pool are reshuffled every epoch. Leftovers are carried into the
    next pool so each index appears exactly once per epoch.

    Bucketing changes batch composition and therefore the batch statistics used by
    collate_samples; every experiment in a comparison must use the same setting.
    """

    def __init__(self, indices: list[int], lengths: list[int], batch_size: int,
                 seed: int, bucket_multiplier: int = 50):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if bucket_multiplier <= 0:
            raise ValueError("bucket_multiplier must be positive")
        if len(indices) != len(lengths):
            raise ValueError("indices and lengths must have the same size")
        if not indices:
            raise ValueError("empty index set")
        self.batch_size = int(batch_size)
        self.pool_size = max(self.batch_size, self.batch_size * int(bucket_multiplier))
        self.seed = int(seed)
        self.epoch = 0
        order = sorted(
            range(len(indices)),
            key=lambda position: (lengths[position], indices[position]),
        )
        self.ordered = [indices[position] for position in order]

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return math.ceil(len(self.ordered) / self.batch_size)

    def __iter__(self):
        rng = random.Random(self.seed * 1000003 + self.epoch)
        pools = [
            self.ordered[start:start + self.pool_size]
            for start in range(0, len(self.ordered), self.pool_size)
        ]
        rng.shuffle(pools)
        carry: list[int] = []
        batches: list[list[int]] = []
        for pool in pools:
            chunk = carry + pool
            rng.shuffle(chunk)
            head = (len(chunk) // self.batch_size) * self.batch_size
            batches.extend(
                chunk[start:start + self.batch_size]
                for start in range(0, head, self.batch_size)
            )
            carry = chunk[head:]
        if carry:
            batches.append(carry)
        return iter(batches)


def file_manifest(data_path: str | Path, manifest_path: str | Path) -> dict[str, Any]:
    data_path = Path(data_path)
    manifest_path = Path(manifest_path)
    record: dict[str, Any] = {
        "data_path": str(data_path),
        "manifest_path": str(manifest_path),
    }
    for path, key in ((data_path, "data"), (manifest_path, "manifest")):
        stat = path.stat()
        record[f"{key}_bytes"] = stat.st_size
    with manifest_path.open("r", encoding="utf-8") as handle:
        declared = json.load(handle)
    record["declared"] = declared
    record["data_sha256_declared"] = declared.get("pickle_sha256")
    record["manifest_sha256"] = sha256(manifest_path)
    return record


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sample_patch_mask(
    valid: torch.Tensor,
    mask_patch_size: int,
    ratio: float,
    generator: torch.Generator,
) -> torch.Tensor:
    if valid.ndim != 2:
        raise ValueError("valid must have shape (batch, time)")
    if mask_patch_size <= 0:
        raise ValueError("mask_patch_size must be positive")
    batch, _ = valid.shape
    mask = torch.zeros_like(valid, dtype=torch.bool)
    for row in range(batch):
        length = int(valid[row].sum().item())
        num_patches = (length + mask_patch_size - 1) // mask_patch_size
        count = int(num_patches * ratio)
        if count <= 0:
            continue
        selected = torch.randperm(num_patches, generator=generator)[:count]
        for patch in selected.tolist():
            start = patch * mask_patch_size
            end = min(start + mask_patch_size, length)
            mask[row, start:end] = True
    return mask & valid


def apply_input_mask(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if x.ndim != 3 or mask.shape != x.shape[:2]:
        raise ValueError("x must be (batch,time,features), mask must be (batch,time)")
    output = x.clone()
    output[mask.unsqueeze(-1).expand_as(output)] = 0.0
    return output
