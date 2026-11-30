"""Explicit command phases retain transitions and censored response windows."""

import importlib
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch


@pytest.fixture
def response(monkeypatch):
  monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/benchmarks"))
  return importlib.import_module("measure_locomotion_command_response")


def test_profile_boundaries_and_three_axis_commands(response):
  phases = response.build_profile("brake", (0.2, -0.1, 0.3), 0.02)
  ref = torch.zeros(1, 3)
  for step, expected in (
    (0, [0.5, 0, 0]),
    (99, [0.5, 0, 0]),
    (100, [0.2, -0.1, 0.3]),
    (249, [0.2, -0.1, 0.3]),
    (250, [0, 0, 0]),
    (349, [0, 0, 0]),
  ):
    torch.testing.assert_close(
      response.profile_command(phases, step, ref),
      torch.tensor([expected], dtype=ref.dtype),
    )
  assert torch.equal(ref, torch.zeros(1, 3))
  with pytest.raises(ValueError, match="outside"):
    response.profile_command(phases, 350, ref)


@pytest.mark.parametrize(
  "command,dt", [((float("nan"), 0, 0), 0.02), ((0.2, 0, 0), 0), ((0.2, 0, 0), 0.03)]
)
def test_profile_rejects_invalid_commands_and_timing(response, command, dt):
  with pytest.raises(ValueError):
    response.build_profile("constant", command, dt)


def test_partial_phase_does_not_fabricate_a_final_response(response):
  phases = [
    {
      "name": "hold",
      "command": [0.1, 0, 0],
      "start_step": 0,
      "end_step": 3,
      "steps": 3,
    },
    {"name": "zero", "command": [0, 0, 0], "start_step": 3, "end_step": 6, "steps": 3},
  ]
  trace = [
    {
      "step": i,
      "nominal": [0.1, 0, 0],
      "executed": [0.1, 0, 0],
      "measured": [0.08, 0, 0],
      "position_w": [i * 0.001, 0, 0.78],
      "alpha": 1.0,
      "intervention": False,
      "obstacle_contact": False,
    }
    for i in range(5)
  ]
  rows = response.phase_metrics(trace, phases, 0.02, window_s=0.04)
  assert rows[0]["phase_completed"] and rows[0]["final_window_observed"]
  assert rows[0]["final_window"]["mae_vx_vy_wz"][0] == pytest.approx(0.02)
  assert not rows[1]["phase_completed"] and not rows[1]["final_window_observed"]
  assert rows[1]["observed_steps"] == 2 and rows[1]["final_window"] is None
  absent = response.phase_metrics([], phases, 0.02)
  assert all(
    row["observed_steps"] == 0 and row["final_window"] is None for row in absent
  )


@pytest.mark.parametrize("support", ["scene", "plane"])
def test_support_control_preserves_contacts_obstacles_and_previous_hook(
  response, support
):
  spec = mujoco.MjSpec.from_string(
    '<mujoco><worldbody><body name="terrain">'
    '<geom name="ground" type="box" size="3 4 .05" pos=".6 -1 -.05" '
    'friction=".7 .003 .0002" solref=".03 1" group="3"/>'
    '<geom name="obstacle" type="sphere" size=".1" pos="1 0 1"/>'
    "</body></worldbody></mujoco>"
  )
  called = []
  cfg = SimpleNamespace(scene=SimpleNamespace(spec_fn=lambda spec: called.append(spec)))
  before = spec.compile()
  record = {}
  response.configure_support_control(cfg, support, record)
  cfg.scene.spec_fn(spec)
  after = spec.compile()
  assert called == [spec] and record["applied"] == (support == "plane")
  gid = after.geom("ground").id
  for key in ["friction", "solref", "solimp", "condim", "contype", "conaffinity"]:
    assert record["before"][key] == record["after"][key]
  for name in ["geom_friction", "geom_solref", "geom_solimp", "geom_group"]:
    np.testing.assert_array_equal(getattr(before, name), getattr(after, name))
  np.testing.assert_array_equal(before.geom_pos[1], after.geom_pos[1])
  assert after.geom_type[gid] == (
    mujoco.mjtGeom.mjGEOM_PLANE if support == "plane" else mujoco.mjtGeom.mjGEOM_BOX
  )
  if support == "plane":
    assert after.geom_pos[gid, 2] == 0
  else:
    np.testing.assert_array_equal(before.geom_pos, after.geom_pos)
    np.testing.assert_array_equal(before.geom_size, after.geom_size)


def test_plane_control_rejects_rotated_or_missing_support(response):
  for xml in [
    "<mujoco/>",
    '<mujoco><worldbody><geom name="ground" type="box" size="1 1 1" '
    'euler="10 0 0"/></worldbody></mujoco>',
  ]:
    cfg = SimpleNamespace(scene=SimpleNamespace(spec_fn=None))
    response.configure_support_control(cfg, "plane", {})
    with pytest.raises(ValueError, match="ground geom|axis-aligned"):
      cfg.scene.spec_fn(mujoco.MjSpec.from_string(xml))


@pytest.mark.parametrize("inject_failure", [False, True])
def test_support_launcher_covers_directions_and_continues_after_error(
  tmp_path, inject_failure
):
  scripts = tmp_path / "scripts/benchmarks"
  scripts.mkdir(parents=True)
  source = Path(__file__).parents[1] / "scripts/benchmarks"
  launcher = scripts / "run_locomotion_support_comparison.sh"
  shutil.copyfile(source / launcher.name, launcher)
  for name in [
    "measure_locomotion_command_response.py",
    "evaluate_safe_velocity_closed_loop.py",
  ]:
    (scripts / name).write_text("# Not executed by the launcher stub\n")
  checkpoint = tmp_path / "actor.pt"
  checkpoint.write_bytes(b"stub")
  stub_dir = tmp_path / "bin"
  stub_dir.mkdir()
  stub = stub_dir / "uv"
  stub.write_text(
    '#!/usr/bin/env bash\nprintf "%s\\t" "$@" >> "$STUB_CALLS"\n'
    'printf "\\n" >> "$STUB_CALLS"\n'
    'if [[ "$INJECT_FAILURE" == 1 && "$*" == *plane-forward030* ]]; '
    "then exit 7; fi\n"
  )
  stub.chmod(0o755)
  calls_path = tmp_path / "calls.txt"
  result = subprocess.run(
    ["bash", str(launcher), str(checkpoint), "cuda:0"],
    env={
      **os.environ,
      "PATH": f"{stub_dir}:{os.environ['PATH']}",
      "STUB_CALLS": str(calls_path),
      "INJECT_FAILURE": str(int(inject_failure)),
    },
    capture_output=True,
    text=True,
    check=False,
  )
  assert result.returncode == int(inject_failure), result.stderr
  calls = [
    line.rstrip("\t").split("\t") for line in calls_path.read_text().splitlines()
  ]
  assert len(calls) == 18
  for support in ["scene", "plane"]:
    group = [c for c in calls if c[c.index("--support") + 1] == support]
    assert len(group) == 9
    commands = {
      tuple(c[c.index("--command") + 1 : c.index("--command") + 4]) for c in group
    }
    assert commands == {
      ("0.2", "0", "0"),
      ("0.3", "0", "0"),
      ("0.5", "0", "0"),
      ("-0.2", "0", "0"),
      ("0", "0.2", "0"),
      ("0", "-0.2", "0"),
      ("0", "0", "0.4"),
      ("0", "0", "-0.4"),
    }
    assert sum(c[c.index("--profile") + 1] == "brake" for c in group) == 1
  assert "plane-brake020-seed42" in result.stdout
  assert "execution errors: " + str(int(inject_failure)) in result.stdout
