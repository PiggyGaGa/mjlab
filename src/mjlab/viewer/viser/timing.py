"""Opt-in wall-clock diagnostics; no CUDA synchronization or frame scheduling."""

import math
import statistics
import threading
from collections import defaultdict


class ViserTimingSession:
  """Collect complete operations inside a finite, main-thread-delimited window."""

  def __init__(self, now: float, warmup: float = 5.0, duration: float = 30.0):
    self.ready_at = now + warmup
    self.duration = duration
    self.started: float | None = None
    self.deadline: float | None = None
    self.start_steps = 0
    self.closed = False
    self._lock = threading.Lock()
    self._samples: dict[str, list[float]] = defaultdict(list)
    self._pending = 0
    self._peak_pending = 0
    self._errors: list[str] = []
    self._error_count = 0

  def error(self, message: str) -> None:
    """Keep bounded worker diagnostics, including failures during warmup."""
    with self._lock:
      if not self.closed:
        self._error_count += 1
        if len(self._errors) < 10:
          self._errors.append(message)

  def tick(self, now: float, steps: int) -> bool:
    """Return true once the observed measurement interval has elapsed."""
    with self._lock:
      if self.closed:
        return False
      if self.started is None and now >= self.ready_at:
        self.started = now
        self.deadline = now + self.duration
        self.start_steps = steps
        self._peak_pending = self._pending
      return self.deadline is not None and now >= self.deadline

  def record(self, name: str, start: float, end: float) -> None:
    """Exclude warmup, partial boundary operations and post-session completions."""
    with self._lock:
      if (
        not self.closed
        and self.started is not None
        and self.deadline is not None
        and self.started <= start <= end <= self.deadline
      ):
        self._samples[name].append(end - start)

  def submitted(self) -> None:
    with self._lock:
      if not self.closed:
        self._pending += 1
        if self.started is not None:
          self._peak_pending = max(self._peak_pending, self._pending)

  def completed(self) -> None:
    with self._lock:
      if not self.closed:
        self._pending -= 1

  def finish(self, now: float, steps: int, step_dt: float) -> dict:
    """Freeze samples; Actual RT uses observed step/time endpoints, not FPS."""
    with self._lock:
      self.closed = True
      elapsed = now - self.started if self.started is not None else 0.0
      summaries = {}
      for name, values in self._samples.items():
        ordered = sorted(values)
        summaries[name] = {
          "count": len(values),
          "median_ms": statistics.median(values) * 1000,
          "p95_ms": ordered[math.ceil(0.95 * len(ordered)) - 1] * 1000,
          "max_ms": max(values) * 1000,
        }
      return {
        "schema_version": 1,
        "scope": "Host wall-clock diagnostics, inclusive/overlapping stages; not pure GPU times",
        "measured_wall_seconds": elapsed,
        "measured_steps": steps - self.start_steps if self.started is not None else 0,
        "actual_rt": (steps - self.start_steps) * step_dt / elapsed
        if elapsed > 0
        else None,
        "stage_seconds": dict(self._samples),
        "summary": summaries,
        "tracked_jobs_in_flight_at_stop": self._pending,
        "peak_tracked_jobs_in_flight": self._peak_pending,
        "worker_error_count": self._error_count,
        "first_worker_errors": list(self._errors),
        "limitations": [
          "Whole operations only; samples crossing warmup/end boundaries are excluded",
          "Jobs submitted before the session are not tracked in pending counters",
          "GPU work may be asynchronous; host waits include scheduling and synchronization",
          "Actual RT endpoints include final frame-loop overrun; stages use the target window",
          "Stages overlap and must not be summed; p95 uses nearest rank",
          "Instrumentation adds host overhead; not a formal renderer benchmark",
        ],
      }
