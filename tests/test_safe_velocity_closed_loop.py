"""Evaluate a learned command gate without changing actor state or time alignment."""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.sensor import ContactSensorCfg


@pytest.fixture
def evaluation(monkeypatch):
  monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/benchmarks"))
  return importlib.import_module("evaluate_safe_velocity_closed_loop")


def _manager():
  return SimpleNamespace(
    group_obs_concatenate={"actor": True},
    group_obs_dim={"actor": (6,)},
    active_terms={"actor": ["before", "command", "after"]},
    group_obs_term_dim={"actor": [(2,), (3,), (1,)]},
    get_term_cfg=lambda *args: ObservationTermCfg(func=lambda env: None),
  )


def test_evaluation_configuration_preserves_visible_inputs_and_full_robot_contacts(
  evaluation,
):
  cfg = evaluation.build_config("both_open", 42)
  assert not cfg.auto_reset and cfg.scene.num_envs == 1
  assert "safety_teacher" not in cfg.observations
  assert "safe_velocity_tracking" not in cfg.rewards
  assert cfg.observations["camera"].history_length == 7
  assert cfg.observations["camera"].terms["depth_validity"].params["enable_corruption"]
  assert cfg.observations["actor"].terms["command"].scale is None
  names = cfg.rewards["base_obstacle_collision"].params["sensor_names"]
  matched = [
    s for s in cfg.scene.sensors if isinstance(s, ContactSensorCfg) and s.name in names
  ]
  assert matched and all(s.primary.pattern == ".*" for s in matched)
  assert cfg.scene.gaussian_splats is not None
  assert all(a.max_splats is None for a in cfg.scene.gaussian_splats.assets)


def test_student_applies_continuous_alpha_without_stop_override(evaluation):
  camera = torch.rand(1, 7, 2, 48, 64)
  nominal = torch.tensor([[0.5, 0.0, 0.0]])
  model = MagicMock(
    return_value=torch.tensor([[0.0, 0.0, torch.logit(torch.tensor(0.05)), 10.0]])
  )
  executed, pred = evaluation.student_command(model, camera, nominal)
  torch.testing.assert_close(executed, torch.tensor([[0.025, 0.0, 0.0]]))
  assert pred[0, 3] > 0.5  # Class label does not add a hidden zero-command rule.
  observations = {
    "actor": torch.tensor([[1.0, 2.0, 0.5, 0.0, 0.0, 6.0]]),
    "critic": torch.full((1, 6), 999.0),
    "camera": camera,
  }
  result = evaluation.actor_input(
    observations, executed, evaluation.command_slice(_manager())
  )
  assert set(result.keys()) == {"actor"}
  torch.testing.assert_close(
    result["actor"], torch.tensor([[1.0, 2.0, 0.025, 0.0, 0.0, 6.0]])
  )
  assert observations["actor"][0, 2] == 0.5


def test_command_injection_rejects_ambiguous_layout_and_nonfinite_gate(evaluation):
  manager = _manager()
  manager.group_obs_dim["actor"] = (2, 6)
  with pytest.raises(ValueError, match="flat actor"):
    evaluation.command_slice(manager)
  manager = _manager()
  manager.get_term_cfg = lambda *args: ObservationTermCfg(
    func=lambda env: None, scale=2.0
  )
  with pytest.raises(ValueError, match="untransformed"):
    evaluation.command_slice(manager)
  model = MagicMock(return_value=torch.full((1, 4), float("nan")))
  with pytest.raises(RuntimeError, match="Nonfinite Student"):
    evaluation.student_command(model, torch.zeros(1, 7, 2, 48, 64), torch.zeros(1, 3))


def test_cli_keeps_test_split_explicit_and_preserves_error_report(
  evaluation, tmp_path, monkeypatch
):
  actor = tmp_path / "actor.pt"
  actor.write_bytes(b"not loaded in this CLI boundary test")
  output = tmp_path / "report.json"
  args = [
    "evaluation",
    "--checkpoint",
    str(actor),
    "--mode",
    "nominal",
    "--scenario",
    "dead_end",
    "--output",
    str(output),
  ]
  monkeypatch.setattr("sys.argv", args)
  with pytest.raises(SystemExit):
    evaluation.main()
  assert not output.exists()
  args[args.index("dead_end")] = "free"

  def fail(args, report):
    report["trace"] = [{"completed_step": 0}]
    raise RuntimeError("injected execution error")

  monkeypatch.setattr(evaluation, "run", fail)
  with pytest.raises(RuntimeError, match="injected execution"):
    evaluation.main()
  report = json.loads(output.read_text())
  assert report["status"] == "error"
  assert report["trace"] == [{"completed_step": 0}]


@pytest.mark.parametrize(
  "failure", ["horizon", "contact", "termination", "overflow", "bounds"]
)
@pytest.mark.parametrize("profile_override", [False, True])
def test_rollout_joint_metrics_and_pre_action_alignment(
  evaluation, monkeypatch, failure, profile_override
):
  env = MagicMock()
  env.observation_manager = _manager()
  env.step_dt = 0.02
  env.num_envs = 1
  env.command_manager.get_command.return_value = torch.tensor([[0.5, 0.0, 0.0]])
  data = SimpleNamespace(
    root_link_pos_w=torch.tensor([[0.0, 0.0, 0.78]]),
    root_link_lin_vel_b=torch.zeros(1, 3),
    root_link_ang_vel_b=torch.zeros(1, 3),
  )
  env.scene.__getitem__.return_value = SimpleNamespace(data=data)
  env.sim.data.qpos = torch.zeros(1, 7)
  env.sim.data.qvel = torch.zeros(1, 6)
  env.sim.data.overflow = torch.zeros(1, dtype=torch.long)
  env.termination_manager.active_terms = ["fell_over"]
  env.termination_manager.get_term.return_value = torch.tensor(
    [failure == "termination"]
  )
  monkeypatch.setattr(
    evaluation, "base_contact_mask", lambda env: torch.tensor([failure == "contact"])
  )
  obs = {
    "actor": torch.tensor([[1.0, 2.0, 0.5, 0.0, 0.0, 6.0]]),
    "camera": torch.zeros(1, 7, 2, 48, 64),
  }
  wrapped = MagicMock()
  wrapped.get_observations.return_value = obs

  def step(actions):
    data.root_link_lin_vel_b[0, 0] = 0.1
    data.root_link_pos_w[0, 0] += 0.002
    if failure == "overflow":
      env.sim.data.overflow.fill_(1)
    if failure == "bounds":
      data.root_link_pos_w[0, 0] = 10
    # Changing command afterwards must not change this step's executed target.
    env.command_manager.get_command.return_value = torch.tensor([[0.9, 0.0, 0.0]])
    return obs, torch.zeros(1), torch.tensor([failure == "termination"]), {}

  wrapped.step.side_effect = step
  student = MagicMock(
    return_value=torch.tensor([[0.0, 0.0, torch.logit(torch.tensor(0.2)), 0.0]])
  )
  policy = MagicMock(return_value=torch.zeros(1, 2))
  report = {"scenario": {"id": "both_open"}}
  mode = "nominal" if profile_override else "student"
  provider = (
    (lambda i, ref: ref.new_tensor([[0.1, 0, 0]])) if profile_override else None
  )
  evaluation.rollout(
    env,
    wrapped,
    policy,
    mode,
    student,
    None,
    1,
    report,
    command_provider=provider,
    transition_observer=lambda step, observations, command, location: (
      torch.testing.assert_close(data.root_link_lin_vel_b, torch.zeros(1, 3)),
      torch.testing.assert_close(command, torch.tensor([[0.1, 0, 0]])),
    ),
  )
  assert report["metrics"]["steps"] == 1
  expected_error = 0.0 if profile_override else 0.4
  assert report["metrics"]["mean_planar_command_reduction_m_s"] == pytest.approx(
    expected_error
  )
  assert report["metrics"]["executed_command_mae_vx_vy_wz"][0] == pytest.approx(
    0, abs=1e-6
  )
  assert report["metrics"]["nominal_command_mae_vx_vy_wz"][0] == pytest.approx(
    expected_error
  )
  assert policy.call_args.args[0]["actor"][0, 2] == pytest.approx(0.1)
  expected = {
    "horizon": "horizon",
    "contact": "robot_obstacle_contact",
    "termination": "environment_termination",
    "overflow": "simulation_overflow",
    "bounds": "outside_allowed_region",
  }[failure]
  assert report["stop_reason"] == expected
