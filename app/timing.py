"""Per-stage latency measurement.

Usage:
    timer = StageTimer()
    with timer.stage("stt"):
        ...
    timer.as_dict()  # {"stt": 812.4, "total": 815.0}
"""

from __future__ import annotations

from contextlib import contextmanager
from time import perf_counter
from typing import Iterator


class StageTimer:
    def __init__(self) -> None:
        self._start = perf_counter()
        self.stages: dict[str, float] = {}

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        t0 = perf_counter()
        try:
            yield
        finally:
            # perf_counter is monotonic and high-resolution: the right clock for measuring durations.
            self.stages[name] = round((perf_counter() - t0) * 1000, 1)

    def as_dict(self) -> dict[str, float]:
        result = dict(self.stages)
        result["total"] = round((perf_counter() - self._start) * 1000, 1)
        return result
