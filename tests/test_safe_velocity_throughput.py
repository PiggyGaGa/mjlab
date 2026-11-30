"""Task-specific throughput probes preserve the frozen safety loop."""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import mujoco
import pytest
import torch

from mjlab.entity import EntityCfg
from mjlab.scene import Scene, SceneCfg
from mjlab.sensor import CameraSensorCfg, ContactSensor, ContactSensorCfg
from mjlab.sensor.contact_sensor import ContactData, ContactMatch
from mjlab.tasks.velocity.config.g1.safe_velocity_baseline import (
  SafeVelocityDepthAdapterOutput,
  adapted_velocity_command,
)


@pytest.fixture
def benchmark(monkeypatch):
  monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/benchmarks"))
  return importlib.import_module("measure_safe_velocity_throughput")


@pytest.mark.parametrize("scenario,worlds", [("free", 1), ("both_open", 4)])
def test_resource_config_keeps_depth_gate_full_assets_and_frozen_actor(
  benchmark, scenario, worlds
):
  cfg = benchmark.build_config(scenario, worlds, 42)
  assert cfg.scene.num_envs == worlds
  assert not cfg.auto_reset
  assert "camera" not in cfg.observations
  term = cfg.observations["actor"].terms["command"]
  assert term.func is adapted_velocity_command
  assert term.params["adapter_cfg"].stop_only
  assert not term.params["debug_print"]
  camera = next(s for s in cfg.scene.sensors if isinstance(s, CameraSensorCfg))
  assert (camera.width, camera.height, camera.data_types) == (64, 48, ("depth",))
  assert camera.enabled_geom_groups == (1, 2)
  assert cfg.scene.gaussian_splats is not None
  assert all(asset.max_splats is None for asset in cfg.scene.gaussian_splats.assets)
  assert cfg.rewards["base_obstacle_collision"].weight < 0


@pytest.mark.parametrize(
  "fault,code", [(None, 0), ("done", 1), ("nonfinite", 2), ("overflow", 4)]
)
def test_closed_loop_stops_on_health_failure_and_keeps_pre_action_gate(
  benchmark, fault, code, monkeypatch
):
  monkeypatch.setattr(
    benchmark, "base_contact_mask", lambda env: torch.zeros(2, dtype=torch.bool)
  )
  term = object.__new__(adapted_velocity_command)
  term.last_output = SafeVelocityDepthAdapterOutput(
    command=torch.zeros((2, 3)),
    mode=torch.zeros(2, dtype=torch.long),
    sector_clearance_m=torch.ones((2, 3)),
    sector_valid_ratio=torch.ones((2, 3)),
    intervention=torch.zeros(2, dtype=torch.bool),
    search_timed_out=torch.zeros(2, dtype=torch.bool),
    search_elapsed_s=torch.zeros(2),
  )
  env = MagicMock()
  env.num_envs, env.device = 2, "cpu"
  env.observation_manager.get_term_cfg.return_value = SimpleNamespace(func=term)
  env.command_manager.get_command.return_value = torch.tensor([[0.5, 0, 0]]).repeat(
    2, 1
  )
  data = SimpleNamespace(
    root_link_lin_vel_b=torch.tensor([[0.1, 0, 0]]).repeat(2, 1),
    root_link_ang_vel_b=torch.zeros((2, 3)),
  )
  env.scene.__getitem__.return_value = SimpleNamespace(data=data)
  env.scene.sensors = {}
  env.sim.data = SimpleNamespace(
    qpos=torch.zeros((2, 7)),
    qvel=torch.zeros((2, 6)),
    overflow=torch.zeros(1, dtype=torch.long),
  )
  wrapped = MagicMock()
  count = 0

  def step(actions):
    nonlocal count
    count += 1
    dones = torch.zeros(2, dtype=torch.bool)
    if count == 2:
      if fault == "done":
        dones[0] = True
      if fault == "nonfinite":
        data.root_link_lin_vel_b[0, 0] = float("nan")
      if fault == "overflow":
        env.sim.data.overflow.fill_(1)
    assert term.last_output is not None
    term.last_output.command.fill_(count * 0.4)
    term.last_output.mode.fill_(2)
    term.last_output.intervention.fill_(True)
    return {}, torch.zeros(2), dones, {}

  wrapped.step.side_effect = step
  policy = MagicMock(return_value=torch.zeros((2, 3)))
  initial_obs = {"actor": torch.zeros((2, 1))}
  steps, metrics, healthy = benchmark.rollout(env, wrapped, policy, 3, initial_obs)
  wrapped.get_observations.assert_not_called()
  report = metrics.report()
  assert healthy == (fault is None)
  assert steps == (3 if fault is None else 2)
  assert report["failure_code_terminal_1_nonfinite_2_overflow_4"] == code
  assert report["mode_counts_per_world"][0][0] == 1
  assert report["intervention_steps_per_world"][0] == steps - 1
  assert report["tracking_samples_per_world"] == steps - (fault == "nonfinite")
  if fault == "done":
    assert report["safe_command_mae_vx_vy_wz"][0][0] == pytest.approx(0.2)
  json.dumps(report, allow_nan=False)


def test_metrics_distinguish_safe_tracking_from_nominal_intervention(benchmark):
  metrics = benchmark.RolloutMetrics(1, "cpu")
  metrics.observe(
    torch.zeros((1, 3)),
    torch.tensor([[0.5, 0, 0]]),
    torch.tensor([[0.1, 0, 0]]),
    torch.tensor([True]),
    torch.tensor([2]),
    torch.tensor([True]),
  )
  report = metrics.report()
  assert report["safe_command_mae_vx_vy_wz"][0][0] == pytest.approx(0.1)
  assert report["nominal_command_mae_vx_vy_wz"][0][0] == pytest.approx(0.4)
  assert report["base_contact_steps_per_world"] == [1]


@pytest.mark.parametrize("source", ["found", "history", "force", "none"])
def test_contact_diagnostics_resolve_aggregate_sensors_among_builtin_fields(
  benchmark, monkeypatch, source
):
  name = "safe_velocity_base_obstacle_contact_0"
  scene = Scene(
    SceneCfg(
      num_envs=2,
      entities={
        "robot": EntityCfg(
          spec_fn=lambda: mujoco.MjSpec.from_string(
            '<mujoco><worldbody><body name="pelvis"><freejoint/>'
            '<geom size=".1"/></body></worldbody></mujoco>'
          )
        ),
        "obstacle": EntityCfg(
          spec_fn=lambda: mujoco.MjSpec.from_string(
            '<mujoco><worldbody><geom name="wall" type="box" size=".1 1 1"/>'
            "</worldbody></mujoco>"
          )
        ),
      },
      sensors=(
        ContactSensorCfg(
          name=name,
          primary=ContactMatch(mode="body", pattern="pelvis", entity="robot"),
          secondary=ContactMatch(mode="geom", pattern="wall", entity="obstacle"),
          fields=("found", "force"),
          history_length=4,
        ),
      ),
    ),
    device="cpu",
  )
  # Real registry construction creates both logical and internal builtin entries.
  assert any(
    key.startswith(name) and not isinstance(sensor, ContactSensor)
    for key, sensor in scene.sensors.items()
  )
  contact = scene[name]
  assert isinstance(contact, ContactSensor)
  data = ContactData(found=torch.zeros((2, 1)), force=torch.zeros((2, 1, 3)))
  if source == "found":
    assert data.found is not None
    data.found[0, 0] = 1
  elif source == "history":
    data.force_history = torch.zeros((2, 1, 4, 3))
    data.force_history[0, 0, 2, 1] = -0.01
  elif source == "force":
    assert data.force is not None
    data.force[0, 0, 2] = 0.01
  monkeypatch.setattr(contact, "_compute_data", lambda: data)
  env = MagicMock()
  env.scene, env.num_envs, env.device = scene, 2, "cpu"
  env.cfg.rewards = {
    "base_obstacle_collision": SimpleNamespace(params={"sensor_names": (name,)})
  }
  assert benchmark.base_contact_mask(env).tolist() == [source != "none", False]
  env.cfg.rewards["base_obstacle_collision"].params["sensor_names"] = ()
  with pytest.raises(RuntimeError, match="require configured sensors"):
    benchmark.base_contact_mask(env)
