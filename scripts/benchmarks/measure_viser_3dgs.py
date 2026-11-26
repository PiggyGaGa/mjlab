"""Measure static Viser/browser response latency with an explicitly connected browser."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import queue
import statistics
import threading
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import viser
from gaussian_build_identity import installed_build_identity
from PIL import Image

from mjlab.scene import Scene, SceneCfg, apply_scene_manifest, load_gaussian_splat_scene
from mjlab.viewer.viser.scene import MjlabViserScene


def render_with_timeout(
  client: Any, height: int, width: int, pose: dict, timeout: float
) -> np.ndarray:
  """Bound Viser's otherwise unbounded synchronous get_render request."""
  responses: queue.Queue = queue.Queue(maxsize=1)

  def request() -> None:
    try:
      responses.put(client.get_render(height, width, transport_format="png", **pose))
    except Exception as error:
      responses.put(error)

  # On timeout this process aborts the benchmark; the upstream wait must not keep
  # the process alive after server shutdown. Successful calls leave no thread.
  threading.Thread(target=request, daemon=True).start()
  try:
    response = responses.get(timeout=timeout)
  except queue.Empty as error:
    raise TimeoutError("Browser render response timed out") from error
  if isinstance(response, Exception):
    raise response
  if (
    not isinstance(response, np.ndarray)
    or response.dtype != np.uint8
    or response.ndim != 3
    or response.shape[:2] != (height, width)
    or response.shape[2] not in (3, 4)
  ):
    raise ValueError("Malformed browser render response")
  return response


def run(args: argparse.Namespace, report: dict) -> None:
  cfg = SceneCfg(num_envs=1)
  manifest = apply_scene_manifest(cfg, args.scene_manifest)
  report["inputs"] = {
    str(path): hashlib.sha256(path.read_bytes()).hexdigest()
    for path in (
      args.scene_manifest.expanduser().resolve(),
      manifest.visual.path,
      manifest.collision.path,
      *(asset.path for asset in manifest.collision.dependencies),
    )
  }
  report["build_identity"] = installed_build_identity()
  assert cfg.gaussian_splats is not None
  started = time.perf_counter()
  splats = load_gaussian_splat_scene(cfg.gaussian_splats, nworld=1)
  report["gaussian_normalization_seconds"] = time.perf_counter() - started
  report["loaded_splats"] = len(splats.position)
  started = time.perf_counter()
  scene = Scene(cfg, device="cpu")
  model = scene.compile()
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  report["scene_spec_build_compile_seconds"] = time.perf_counter() - started
  assert not cfg.sensors, "This view-only experiment must not create sensors"
  server = viser.ViserServer(
    host="127.0.0.1", port=args.port, label="3DGS browser benchmark"
  )
  connected: dict[int, float] = {}
  selected: list[int] = []
  ready = threading.Event()

  @server.on_client_connect
  def on_connect(client: viser.ClientHandle) -> None:
    connected[client.client_id] = time.perf_counter()

  try:
    server.initial_camera.position = (3.0, -5.0, 2.0)
    server.initial_camera.look_at = (0.0, 0.0, 1.0)
    started = time.perf_counter()
    visual = MjlabViserScene(
      server,
      model,
      num_envs=1,
      gaussian_splats=splats,
      geom_groups_visible=(0, 1, 1, 0, 0, 0),
    )
    visual.update_from_mjdata(data)
    report["server_scene_setup_seconds"] = time.perf_counter() - started
    # Adapter to the installed Viser packing schema; not wire-byte accounting.
    handles = visual._gaussian_splat_handles
    report["packed_gaussian_buffer_bytes"] = sum(
      handle._impl.props.buffer.nbytes for handle in handles
    )
    server.gui.add_markdown(
      "Open one browser tab. Position the camera so the Gaussian room is visible. "
      "After it finishes loading, click Start. Do not move/resize the view during measurement."
    )
    browser_notes = server.gui.add_text("Browser / GPU notes", initial_value="unknown")
    start = server.gui.add_button("Scene visible - Start measurement")

    @start.on_click
    def on_start(event) -> None:
      if event.client_id is not None and not selected:
        selected.append(event.client_id)
        start.disabled = True
        ready.set()

    report["url"] = f"http://127.0.0.1:{server.get_port()}"
    print(
      f"Open {report['url']} and confirm scene visibility with the Start button.",
      flush=True,
    )
    deadline = time.monotonic() + args.ready_timeout
    while not ready.wait(0.1):
      if len(server.get_clients()) > 1:
        raise RuntimeError("Use exactly one browser tab/client")
      if time.monotonic() >= deadline:
        raise TimeoutError("Timed out waiting for user-confirmed scene visibility")
    clients = server.get_clients()
    if len(clients) != 1 or selected[0] not in clients:
      raise RuntimeError("Confirmed browser disconnected or multiple clients present")
    client = clients[selected[0]]
    report["client_id"] = client.client_id
    report["manual_visibility_confirmed"] = True
    report["connection_to_manual_visibility_seconds"] = (
      time.perf_counter() - connected[client.client_id]
    )
    report["browser_notes"] = browser_notes.value
    report["browser_viewport"] = {
      "width": client.camera.image_width,
      "height": client.camera.image_height,
    }
    if (
      client.camera.image_width < args.width or client.camera.image_height < args.height
    ):
      raise ValueError("Browser viewport is smaller than the requested capture")
    pose: dict[str, Any] = {
      "wxyz": client.camera.wxyz.copy(),
      "position": client.camera.position.copy(),
      "fov": client.camera.fov,
    }
    report["fixed_camera"] = {
      key: value.tolist() if isinstance(value, np.ndarray) else value
      for key, value in pose.items()
    }
    started = time.perf_counter()
    for _ in range(args.server_updates):
      visual.update_from_mjdata(data)
    server.flush()
    report["stationary_server_update_batch_seconds"] = time.perf_counter() - started
    images = args.output.with_suffix(".images")
    images.mkdir(parents=True, exist_ok=False)
    phases = []
    report["phases"] = phases
    for index, visible in enumerate((False, True, False, True)):
      timings: list[float] = []
      phase: dict[str, Any] = {
        "gaussians_visible": visible,
        "render_roundtrip_seconds": timings,
        "status": "warming",
      }
      phases.append(phase)
      for handle in handles:
        handle.visible = visible
      server.flush()
      for _ in range(args.warmup):
        render_with_timeout(client, args.height, args.width, pose, args.render_timeout)
      phase["status"] = "measuring"
      frame = None
      for _ in range(args.samples):
        if set(server.get_clients()) != {client.client_id}:
          raise RuntimeError("Browser disconnected or client count changed")
        started = time.perf_counter()
        frame = render_with_timeout(
          client, args.height, args.width, pose, args.render_timeout
        )
        timings.append(time.perf_counter() - started)
      assert frame is not None
      image_path = images / f"phase-{index}-{'visible' if visible else 'hidden'}.png"
      Image.fromarray(frame).save(image_path)
      phase.update(
        {
          "status": "complete",
          "median_roundtrip_seconds": statistics.median(timings),
          "min_roundtrip_seconds": min(timings),
          "max_roundtrip_seconds": max(timings),
          "image_path": str(image_path),
          "image_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
        }
      )
      print(
        f"Phase {index}: visible={visible}, median roundtrip={statistics.median(timings):.4f}s",
        flush=True,
      )
  finally:
    server.stop()


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--scene-manifest", required=True, type=Path)
  parser.add_argument("--output", required=True, type=Path)
  parser.add_argument("--port", type=int, default=8080)
  parser.add_argument("--width", type=int, default=640)
  parser.add_argument("--height", type=int, default=480)
  parser.add_argument("--samples", type=int, default=10)
  parser.add_argument("--warmup", type=int, default=2)
  parser.add_argument("--server-updates", type=int, default=100)
  parser.add_argument("--ready-timeout", type=float, default=300.0)
  parser.add_argument("--render-timeout", type=float, default=30.0)
  args = parser.parse_args()
  if min(args.width, args.height, args.samples, args.warmup, args.server_updates) < 1:
    parser.error("Dimensions and sample counts must be positive")
  if not 1 <= args.port <= 65535:
    parser.error("Port must be between 1 and 65535")
  if any(
    not math.isfinite(t) or t <= 0 for t in (args.ready_timeout, args.render_timeout)
  ):
    parser.error("Timeouts must be finite and positive")
  if args.output.exists():
    parser.error("Output already exists")
  args.output.parent.mkdir(parents=True, exist_ok=True)
  report = {
    "scope": "Static view-only browser render RPC, not viewport FPS or pure upload/GPU time",
    "arguments": {
      k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
    },
    "versions": {name: version(name) for name in ("viser", "mjviser", "mujoco")},
    "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "limitations": [
      "Manual visibility delay includes loading and human reaction, not pure upload time",
      "Hidden control retains Gaussian buffers; not a fresh no-asset baseline",
      "Render RPC includes PNG encoding, transport, decoding and thread overhead",
      "No policy, physics stepping, camera sensor or browser GPU timer is measured",
      "Input hashing warms OS file caches; CPU load times are not cold-disk measurements",
    ],
  }
  try:
    run(args, report)
    report["status"] = "passed"
  except Exception as error:
    report.update(status="failed", error=repr(error))
    raise
  finally:
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
  main()
