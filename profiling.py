"""GPU / process memory tracking and wall-clock timing that is correct for async CUDA."""
from __future__ import annotations

import resource
import sys
import time
from contextlib import contextmanager

import torch

MB = 2**20


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def process_peak_rss_mb() -> float:
    """Peak resident set size of this process (ru_maxrss is KB on Linux, bytes on macOS)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (MB if sys.platform == "darwin" else 1024)


class MemoryTracker:
    """Peak memory over a region: GPU allocator stats on CUDA, process RSS everywhere."""

    def __init__(self, device: torch.device):
        self.device = device

    def reset(self) -> None:
        if self.device.type == "cuda":
            synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)

    def snapshot(self) -> dict:
        out = {"process_peak_rss_mb": round(process_peak_rss_mb(), 1)}
        if self.device.type == "cuda":
            synchronize(self.device)
            out.update(
                gpu_allocated_mb=round(torch.cuda.memory_allocated(self.device) / MB, 1),
                gpu_peak_allocated_mb=round(torch.cuda.max_memory_allocated(self.device) / MB, 1),
                gpu_peak_reserved_mb=round(torch.cuda.max_memory_reserved(self.device) / MB, 1),
            )
        return out


@contextmanager
def timed(device: torch.device, store: dict, key: str):
    synchronize(device)
    t0 = time.perf_counter()
    try:
        yield
    finally:
        synchronize(device)
        store[key] = time.perf_counter() - t0
