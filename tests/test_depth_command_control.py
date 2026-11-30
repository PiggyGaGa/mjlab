"""Frozen command hierarchy learns from transitions, not reset-state substitutes."""

import importlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from rsl_rl.models import MLPModel
from tensordict import TensorDict

from mjlab.tasks.depth_vision.command_control import (
  FrozenCommandEnv,
  execution_consistency_cost,
  scale_command,
)
from mjlab.tasks.depth_vision.config.g1.command_cfg import (
  TRAIN_SCENARIOS,
  command_training_env_cfg,
)
from mjlab.tasks.depth_vision.config.g1.env_cfgs import (
  unitree_g1_depth_vision_execution_env_cfg,
)


def test_scaling_is_continuous_bounded_and_has_no_deadzone_cutoff():
  nominal = torch.tensor([[0.5, -0.2, 0.3]])
  a, alpha = scale_command(torch.zeros(1, 1), nominal)
  b, _ = scale_command(torch.full((1, 1), 0.01), nominal)
  torch.testing.assert_close(a, nominal * 0.5)
  assert alpha.item() == 0.5 and not torch.equal(a, b)
  assert a[0, 1] < 0 and b[0, 1] < a[0, 1]
  with pytest.raises(ValueError, match="Nonfinite"):
    scale_command(torch.tensor([[float("nan")]]), nominal)
  with pytest.raises(ValueError, match="one command logit"):
    scale_command(torch.zeros(1, 2), nominal)


def test_frozen_wrapper_preserves_goal_and_pre_reset_execution_error():
  class LowPolicy(torch.nn.Module):
    def __init__(self):
      super().__init__()
      self.linear = torch.nn.Linear(6, 29)
      self.last_actor: torch.Tensor | None = None

    def forward(self, observations):
      self.last_actor = observations["actor"].clone()
      return self.linear(observations["actor"])

  nominal = torch.tensor([[0.5, 0, 0]])
  data = SimpleNamespace(
    root_link_lin_vel_b=torch.zeros(1, 3), root_link_ang_vel_b=torch.zeros(1, 3)
  )
  env = SimpleNamespace(
    command_manager=SimpleNamespace(get_command=lambda _: nominal),
    scene={"robot": SimpleNamespace(data=data)},
  )
  obs = TensorDict(
    {"actor": torch.tensor([[7.0, 0.5, 0, 0, 8.0, 9.0]])}, batch_size=[1]
  )

  def step(low_actions):
    assert low_actions.shape == (1, 29)
    data.root_link_lin_vel_b[:, 0] = 0.1
    cost = execution_consistency_cost(env)
    # Simulate auto reset before returning, as ManagerBasedRlEnv does.
    data.root_link_lin_vel_b.zero_()
    return obs, -2 * cost * 0.02, torch.ones(1, dtype=torch.long), {}

  inner = SimpleNamespace(
    unwrapped=env,
    get_observations=lambda: obs,
    step=step,
    num_envs=1,
    device=torch.device("cpu"),
    cfg={},
    max_episode_length=500,
    episode_length_buf=torch.zeros(1, dtype=torch.long),
  )
  low = LowPolicy()
  state = {k: v.clone() for k, v in low.state_dict().items()}
  wrapped = FrozenCommandEnv(inner, low, slice(1, 4), {})
  _, reward, _, extras = wrapped.step(torch.zeros(1, 1, requires_grad=True))
  assert wrapped.num_actions == 1 and wrapped.action_space.shape == (1, 1)
  assert low.last_actor is not None
  torch.testing.assert_close(low.last_actor[:, 1:4], torch.tensor([[0.25, 0, 0]]))
  torch.testing.assert_close(obs["actor"][:, 1:4], nominal)
  torch.testing.assert_close(
    extras["command_control"]["execution_error"], torch.tensor([[-0.15, 0, 0]])
  )
  torch.testing.assert_close(reward, torch.tensor([-2 * 0.15**2 * 0.02]))
  assert all(not p.requires_grad and p.grad is None for p in low.parameters())
  assert all(torch.equal(value, state[key]) for key, value in low.state_dict().items())


def test_new_profile_keeps_legacy_defaults_and_excludes_validation_spawns():
  cfg = command_training_env_cfg(3, 0)
  old = unitree_g1_depth_vision_execution_env_cfg("both_open", 0)
  assert cfg.auto_reset and not old.auto_reset
  assert cfg.rewards["track_linear_velocity"].weight == 2
  assert old.rewards["track_linear_velocity"].weight == 0
  assert cfg.rewards["execution_consistency"].weight == -2
  assert "obstacle_contact" in cfg.terminations
  assert "execution_consistency" not in old.rewards
  assert TRAIN_SCENARIOS == ("free", "left_open", "both_open")
  assert len(cfg.events["reset_base"].params["poses"]) == 3
  assert cfg.scene.spawn_position == (0, 0, 0)
  assert "safety_teacher" not in cfg.observations


def test_diagnostic_reload_preserves_frozen_weights_and_sampling_api(monkeypatch):
  monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/benchmarks"))
  diagnostic = importlib.import_module("diagnose_depth_vision_command")
  observations = TensorDict({"actor": torch.randn(32, 3)}, batch_size=[32])
  groups = {"actor": ["actor"]}
  distribution = {"class_name": "GaussianDistribution", "init_std": 1.0}
  cfg = {
    "class_name": "MLPModel",
    "hidden_dims": [8],
    "distribution_cfg": distribution,
  }
  source = MLPModel(
    observations,
    groups,
    "actor",
    1,
    hidden_dims=[8],
    distribution_cfg=distribution,
  )
  state = {"actor_state_dict": source.state_dict()}
  policy = diagnostic.load_policy(
    state, {"rl_cfg": {"actor": cfg, "obs_groups": groups}}, observations, "cpu"
  )
  torch.testing.assert_close(policy(observations), source(observations))
  assert not torch.equal(
    policy(observations), policy(observations, stochastic_output=True)
  )
  assert all(not p.requires_grad and p.grad is None for p in policy.parameters())
  for key, value in policy.state_dict().items():
    torch.testing.assert_close(value, state["actor_state_dict"][key])


def test_diagnostic_metadata_preserves_original_goal_and_physical_trace(monkeypatch):
  monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/benchmarks"))
  diagnostic = importlib.import_module("diagnose_depth_vision_command")
  row = {
    "nominal": [0.25, 0, 0],
    "executed": [0.25, 0, 0],
    "measured": [0.1, 0, 0],
    "position_w": [1, 2, 0.8],
    "alpha": 1.0,
    "intervention": False,
    "obstacle_contact": False,
  }
  report: dict[str, Any] = {
    "trace": [row],
    "metrics": {"net_planar_displacement_m": 2.0},
  }
  diagnostic.restore_goal_metadata(
    report, [{"nominal": [0.5, 0, 0], "alpha": 0.5, "logit": 0.0}], 0.02
  )
  assert row["executed"] == [0.25, 0, 0] and row["measured"] == [0.1, 0, 0]
  assert row["nominal"] == [0.5, 0, 0] and row["alpha"] == 0.5
  assert report["metrics"]["mean_alpha"] == 0.5
  assert report["metrics"]["net_planar_displacement_m"] == 2.0
