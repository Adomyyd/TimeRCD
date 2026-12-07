from __future__ import annotations
import pickle
import numpy as np
import torch
from src import data as data_mod


def _make_fixture(tmp_path):
    rng = np.random.default_rng(12345)
    rows = []
    for idx, length in enumerate([17, 32, 49, 25, 64, 19]):
        x0 = rng.normal(loc=1.25, scale=0.75, size=length).astype(np.float64)
        x = x0.copy()
        labels = np.zeros(length, dtype=np.int64)
        if idx % 2 == 0:
            x[4:8] += 2.5
            labels[4:8] = 1
        elif idx == 3:
            # Include a post-shift contrast=False conflict segment.
            x[6:10] += 1.8
            labels[6:10] = 1
            x[10:] += 1.8
        rows.append({
            "time_series": x,
            "normal_time_series": x0,
            "labels": labels,
            "attribute": {"series": idx},
        })
    path = tmp_path / "paired_fixture.pkl"
    path.write_bytes(pickle.dumps(rows))
    return path, rows


def test_mmap_cache_is_bitwise_identical_to_pickle(tmp_path):
    path, rows = _make_fixture(tmp_path)
    key = str(path.resolve())
    data_mod._DATA_CACHE.pop(key, None)
    data_mod._LENGTH_CACHE.pop(key, None)
    data_mod._MMAP_CACHE.pop(key, None)

    # Baseline from raw pickle.
    pkl_lengths = data_mod.sample_lengths(path)
    pkl_train, pkl_val = data_mod.load_indices(path, 0.5, 42)
    pkl_ds = data_mod.PairedTimeSeriesDataset(path, pkl_train)
    assert pkl_ds._mmap is None
    pkl_batch = data_mod.collate_samples([pkl_ds[i] for i in range(len(pkl_ds))])

    # Build sidecar mmap cache and clear caches to force mmap loading without pickle.
    meta = data_mod.build_mmap_cache(path)
    assert meta["num_samples"] == len(rows)
    assert meta["verified_bitwise_samples"] == len(rows)
    data_mod._DATA_CACHE.pop(key, None)
    data_mod._LENGTH_CACHE.pop(key, None)
    data_mod._MMAP_CACHE.pop(key, None)

    mmap_lengths = data_mod.sample_lengths(path)
    mmap_train, mmap_val = data_mod.load_indices(path, 0.5, 42)
    mmap_ds = data_mod.PairedTimeSeriesDataset(path, mmap_train)
    assert mmap_ds._mmap is not None
    # Verify pickle was NOT loaded into _DATA_CACHE.
    assert key not in data_mod._DATA_CACHE
    assert mmap_lengths == pkl_lengths
    assert mmap_train == pkl_train and mmap_val == pkl_val

    mmap_batch = data_mod.collate_samples([mmap_ds[i] for i in range(len(mmap_ds))])
    for field in ("x", "x0", "y", "valid"):
        assert torch.equal(mmap_batch[field], pkl_batch[field]), f"mismatch on {field}"
    assert mmap_batch["lengths"] == pkl_batch["lengths"]

    # Diagnostics-style direct indexing on dataset.data still works.
    raw_0 = torch.as_tensor(mmap_ds.data[0]["time_series"], dtype=torch.float32).reshape(-1)
    expected_0 = torch.as_tensor(rows[0]["time_series"], dtype=torch.float32).reshape(-1)
    assert torch.equal(raw_0, expected_0)


def test_mmap_cache_invalidates_when_source_pickle_changes(tmp_path):
    path, rows = _make_fixture(tmp_path)
    data_mod.build_mmap_cache(path)
    assert data_mod.load_mmap_data(path) is not None

    # Rewrite pickle with an extra sample -> cache must be ignored automatically.
    rows.append(rows[0])
    path.write_bytes(pickle.dumps(rows))
    assert data_mod.load_mmap_data(path) is None
