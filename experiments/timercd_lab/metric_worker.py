"""Keep official metric process pools separate from the loaded training pickle."""
from __future__ import annotations

from concurrent.futures import Future, ProcessPoolExecutor
import multiprocessing
import os
import random
import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np


def resolve_metric_workers(protocol: dict) -> int:
    value = protocol.get("metric_workers", 1)
    if value == "auto":
        cpus = os.cpu_count() or 2
        return min(48, max(1, cpus // 2))
    if type(value) is not int or value <= 0:
        raise ValueError("Evaluation metric_workers must be a positive integer or 'auto'")
    return value


def _initialize_worker(seed: int, cpu_threads: int, single_process_inner: bool) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    threads = str(int(cpu_threads))
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[var] = threads
    if single_process_inner:
        os.environ["TQDM_DISABLE"] = "1"
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(cpu_threads)
    # A separate fork server avoids inheriting locks from concurrent metric threads
    # when inner official pools are enabled (single outer worker mode).
    if not single_process_inner and sys.platform.startswith("linux"):
        multiprocessing.set_forkserver_preload(["evaluation.metrics"])
        multiprocessing.set_start_method("forkserver", force=True)


def _worker_info() -> dict:
    import torch
    from .data import _DATA_CACHE

    return {
        "pid": os.getpid(),
        "cpu_threads": torch.get_num_threads(),
        "cuda_initialized": torch.cuda.is_initialized(),
        "cached_datasets": len(_DATA_CACHE),
        "inner_start_method": multiprocessing.get_start_method(),
    }


def _compute(scores: np.ndarray, labels: np.ndarray, sliding_window: int, protocol: dict) -> dict:
    from .benchmark_eval import official_metrics

    return official_metrics(scores, labels, sliding_window, protocol)


class OfficialMetricWorker:
    """Spawn CPU worker process(es) isolated from CUDA and the training dataset cache."""

    def __init__(self, protocol: dict):
        self.protocol = dict(protocol)
        self.workers = resolve_metric_workers(self.protocol)
        self.single_process_inner = self.workers > 1
        self.executor: ProcessPoolExecutor | None = None
        self.info: dict = {}

    def __enter__(self) -> OfficialMetricWorker:
        self.executor = ProcessPoolExecutor(
            max_workers=self.workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_initialize_worker,
            initargs=(
                int(self.protocol["seed"]),
                int(self.protocol["cpu_threads"]),
                self.single_process_inner,
            ),
        )
        try:
            info = self.executor.submit(_worker_info).result()
            info["workers"] = self.workers
            info["single_process_inner"] = self.single_process_inner
            self.info = info
        except BaseException:
            self.executor.shutdown(wait=True, cancel_futures=True)
            self.executor = None
            raise
        return self

    def submit(self, scores: np.ndarray, labels: np.ndarray, sliding_window: int) -> Future[Any]:
        if self.executor is None:
            raise RuntimeError("Metric worker is not running")
        return self.executor.submit(_compute, scores, labels, sliding_window, self.protocol)

    def compute(self, scores: np.ndarray, labels: np.ndarray, sliding_window: int) -> dict:
        return self.submit(scores, labels, sliding_window).result()

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if self.executor is not None:
            self.executor.shutdown(wait=True, cancel_futures=True)
            self.executor = None
