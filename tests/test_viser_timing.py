"""Timing diagnostics preserve update scheduling and distinguish waits."""

import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from mjlab.viewer.viser import viewer as viewer_module
from mjlab.viewer.viser.timing import ViserTimingSession
from mjlab.viewer.viser.viewer import ViserPlayViewer


def test_timing_window_excludes_warmup_partial_operations_and_late_jobs():
  session = ViserTimingSession(0.0, warmup=1.0, duration=2.0)
  session.record("warmup", 0.0, 0.5)
  assert not session.tick(0.5, 0)
  assert not session.tick(1.0, 10)
  session.submitted()
  session.submitted()
  session.completed()
  session.record("partial_start", 0.9, 1.1)
  session.record("partial_end", 2.9, 3.1)
  session.record("work", 1.1, 1.3)
  assert session.tick(3.0, 110)
  report = session.finish(3.0, 110, 0.02)
  assert report["actual_rt"] == 1.0
  assert report["measured_steps"] == 100
  assert report["stage_seconds"].keys() == {"work"}
  assert report["summary"]["work"]["median_ms"] == pytest.approx(200)
  assert report["peak_tracked_jobs_in_flight"] == 2
  assert report["tracked_jobs_in_flight_at_stop"] == 1
  session.record("work", 1.2, 1.4)
  assert len(report["stage_seconds"]["work"]) == 1


def test_concurrent_samples_and_pending_counts():
  session = ViserTimingSession(0.0, warmup=0.0, duration=10.0)
  session.tick(0.0, 0)

  def worker():
    session.submitted()
    for _ in range(30):
      session.record("work", 1.0, 2.0)
    session.completed()

  with ThreadPoolExecutor(max_workers=3) as executor:
    list(executor.map(lambda _: worker(), range(10)))
  report = session.finish(10.0, 0, 0.02)
  assert report["summary"]["work"]["count"] == 300
  assert report["tracked_jobs_in_flight_at_stop"] == 0


@pytest.mark.parametrize("fails", [False, True])
def test_scene_job_probes_preserve_submission_and_latest_data(monkeypatch, fails):
  clock = SimpleNamespace(value=0.1)
  monkeypatch.setattr(viewer_module.time, "perf_counter", lambda: clock.value)
  session = ViserTimingSession(0.0, warmup=0.0, duration=10.0)
  session.tick(0.0, 0)
  viewer = object.__new__(ViserPlayViewer)
  viewer._timing_session = session
  viewer._scene = MagicMock()
  viewer._scene.needs_update = False
  viewer._pending_update_reasons = set()
  viewer._counter = 2
  viewer._is_paused = False
  viewer._server = MagicMock()
  viewer._threadpool = MagicMock()
  viewer._sim_lock = MagicMock()

  def acquire():
    clock.value += 0.25

  viewer._sim_lock.__enter__.side_effect = acquire

  def scene_update(_):
    clock.value += 0.4
    if fails:
      raise RuntimeError("scene sync failed")

  viewer._scene.update.side_effect = scene_update
  sim = MagicMock()
  viewer._submit_scene_update_if_needed(sim, has_pending_updates=False)
  viewer._threadpool.submit.assert_called_once()
  latest = object()
  sim.data = latest
  clock.value = 2.0
  if fails:
    with pytest.raises(RuntimeError, match="scene sync failed"):
      viewer._threadpool.submit.call_args.args[0]()
  else:
    viewer._threadpool.submit.call_args.args[0]()
  viewer._scene.update.assert_called_once_with(latest)
  report = session.finish(10.0, 0, 0.02)
  assert report["stage_seconds"]["executor_queue_wait"] == pytest.approx([1.9])
  assert report["stage_seconds"]["worker_lock_wait"] == pytest.approx([0.25])
  if fails:
    assert report["worker_error_count"] == 1
    assert "scene sync failed" in report["first_worker_errors"][0]
    assert "scene_update_total" not in report["stage_seconds"]
  else:
    assert report["stage_seconds"]["scene_update_total"] == pytest.approx([0.4])
  assert report["tracked_jobs_in_flight_at_stop"] == 0


def test_gui_recording_saves_report_after_window_without_stopping_viewer(
  monkeypatch, tmp_path
):
  clock = SimpleNamespace(value=0.0)
  monkeypatch.setattr(viewer_module.time, "perf_counter", lambda: clock.value)
  temp_file = viewer_module.tempfile.NamedTemporaryFile
  monkeypatch.setattr(
    viewer_module.tempfile,
    "NamedTemporaryFile",
    lambda **kwargs: temp_file(dir=tmp_path, **kwargs),
  )
  viewer = object.__new__(ViserPlayViewer)
  viewer._timing_start_requested = True
  viewer._timing_session = None
  viewer._timing_deviations = set()
  viewer._is_paused = False
  viewer._time_multiplier = 1.0
  viewer.frame_time = 1.0 / 60
  viewer._step_count = 0
  viewer._last_error = None
  viewer._timing_info = MagicMock()
  viewer._timing_button = MagicMock()
  viewer._scene = MagicMock()
  viewer._scene.env_idx = 0
  viewer._scene.batch_gpu_readback = False
  viewer._scene._gaussian_splat_data = SimpleNamespace(position=np.zeros((3, 3)))
  viewer.env = MagicMock()
  viewer.env.num_envs = 1
  viewer.env.unwrapped.step_dt = 0.02
  viewer._server = MagicMock()
  camera = SimpleNamespace(
    image_width=640,
    image_height=480,
    position=np.zeros(3),
    wxyz=np.array([1, 0, 0, 0]),
    fov=1.2,
  )
  viewer._server.get_clients.return_value = {0: SimpleNamespace(camera=camera)}
  viewer._poll_timing_profile()
  assert viewer._timing_session is not None
  clock.value = 5.0
  viewer._step_count = 10
  viewer._poll_timing_profile()
  clock.value = 35.0
  viewer._step_count = 110
  viewer._poll_timing_profile()
  assert viewer._timing_session is None
  assert viewer._scene.timing_session is None
  assert not viewer._timing_button.disabled
  assert not viewer._is_paused
  report = json.loads(next(tmp_path.glob("*.json")).read_text())
  assert report["status"] == "recorded"
  assert report["actual_rt"] == pytest.approx(2.0 / 30.0)
  assert report["start_context"]["splats"] == 3
  assert report["start_context"]["frame_rate"] == 60.0
