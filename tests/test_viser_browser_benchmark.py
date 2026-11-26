"""CPU checks for bounded browser responses and view-only setup."""

import importlib
import json
import threading
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def benchmark(monkeypatch):
  monkeypatch.syspath_prepend(
    str(Path(__file__).resolve().parents[1] / "scripts" / "benchmarks")
  )
  return importlib.import_module("measure_viser_3dgs")


def test_browser_response_checks_dimensions_and_transport(benchmark):
  arguments = []

  def render(height, width, **kwargs):
    arguments.append((height, width, kwargs))
    return np.zeros((height, width, 4), dtype=np.uint8)

  pose = {"fov": 1.0, "position": (0, 0, 1), "wxyz": (1, 0, 0, 0)}
  image = benchmark.render_with_timeout(
    SimpleNamespace(get_render=render), 2, 3, pose, 1
  )
  assert image.shape == (2, 3, 4)
  assert arguments == [(2, 3, {"transport_format": "png", **pose})]


def test_unresponsive_browser_is_bounded(benchmark):
  release = threading.Event()

  def never_reply(*args, **kwargs):
    release.wait()
    return np.zeros((2, 3, 4), dtype=np.uint8)

  try:
    with pytest.raises(TimeoutError, match="Browser render response"):
      benchmark.render_with_timeout(
        SimpleNamespace(get_render=never_reply), 2, 3, {}, 0.01
      )
  finally:
    release.set()


def test_browser_errors_and_malformed_frames_are_not_success(benchmark):
  def disconnected(*args, **kwargs):
    raise RuntimeError("disconnected")

  with pytest.raises(RuntimeError, match="disconnected"):
    benchmark.render_with_timeout(SimpleNamespace(get_render=disconnected), 2, 3, {}, 1)
  client = SimpleNamespace(get_render=lambda *args, **kwargs: np.zeros((1, 1, 3)))
  with pytest.raises(ValueError, match="Malformed"):
    benchmark.render_with_timeout(client, 2, 3, {}, 1)


def test_static_scene_setup_compiles_before_opening_browser(
  benchmark, monkeypatch, tmp_path
):
  visual = tmp_path / "scene.ply"
  visual.write_bytes(b"mocked normalized data")
  collision = tmp_path / "collision.xml"
  collision.write_text(
    "<mujoco><worldbody><geom type='box' size='1 1 .1'/></worldbody></mujoco>"
  )
  path = tmp_path / "manifest.json"
  path.write_text(
    json.dumps(
      {
        "schema_version": 1,
        "coordinate_system": {
          "handedness": "right",
          "up_axis": "z",
          "length_unit": "meter",
        },
        "visual": {"type": "3dgs_ply", "path": visual.name},
        "collision": {"type": "mjcf", "path": collision.name, "dependencies": []},
        "world_from_scene": {"position": [0, 0, 0], "quaternion_wxyz": [1, 0, 0, 0]},
        "spawn_points": [
          {"name": "default", "position": [0, 0, 0], "quaternion_wxyz": [1, 0, 0, 0]}
        ],
      }
    )
  )
  monkeypatch.setattr(
    benchmark, "installed_build_identity", lambda: {"scope": "fixture"}
  )
  monkeypatch.setattr(
    benchmark,
    "load_gaussian_splat_scene",
    lambda *args, **kwargs: SimpleNamespace(position=np.zeros((2, 3))),
  )

  def stop_before_network(**kwargs):
    assert kwargs["host"] == "127.0.0.1"
    raise InterruptedError("Stop before browser/network")

  monkeypatch.setattr(benchmark.viser, "ViserServer", stop_before_network)
  report = {}
  with pytest.raises(InterruptedError):
    benchmark.run(Namespace(scene_manifest=path, port=8080), report)
  assert report["loaded_splats"] == 2
  assert len(report["inputs"]) == 3
  assert report["scene_spec_build_compile_seconds"] > 0
