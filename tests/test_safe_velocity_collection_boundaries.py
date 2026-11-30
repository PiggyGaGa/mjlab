"""One-episode collection preserves defaults and separates terminal transitions."""

import importlib
import json
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch


@pytest.mark.parametrize(
  "single,quota,reason,samples,actions,randomized",
  [
    (False, None, "requested_steps", 4, 4, False),
    (True, None, "first_termination", 2, 2, False),
    (True, 1, "stop_sample_target", 1, 0, False),
    (True, None, "outside_allowed_region", 1, 1, True),
  ],
)
def test_collection_boundary_and_terminal_accounting(
  tmp_path, monkeypatch, single, quota, reason, samples, actions, randomized
):
  monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/tools"))
  module = importlib.import_module("collect_safe_velocity_vision_data")
  cfg = SimpleNamespace(scene=SimpleNamespace(num_envs=1), seed=0, auto_reset=True)
  for name in (
    "configure_torch_backends",
    "_enable_collection_camera_corruption",
    "_configure_collection_dynamics",
    "_configure_rollout_command",
    "_fix_scenario_command",
  ):
    monkeypatch.setattr(module, name, lambda *args, **kwargs: None)
  monkeypatch.setattr(
    module, "unitree_g1_safe_velocity_vision_data_3dgs_env_cfg", lambda **kwargs: cfg
  )
  env = MagicMock()
  env.device = "cpu"
  flags = torch.zeros(1, dtype=torch.bool)
  env.termination_manager.active_terms = ["nonfoot_ground_contact"]
  env.termination_manager.get_term.side_effect = lambda name: flags
  env.sim.mj_model.geom_group = np.array([1, 2])
  env.scene.sensor_context.render_context.enabled_geom_ids.numpy.return_value = (
    np.array([0, 1])
  )
  monkeypatch.setattr(module, "ManagerBasedRlEnv", lambda **kwargs: env)
  robot = MagicMock()
  if randomized:
    monkeypatch.setattr(
      module,
      "_configure_spawn_sampling",
      lambda *args: module.SafeVelocitySpawnSamplingCfg(),
    )
    monkeypatch.setattr(module, "_accept_randomized_spawn", lambda *args: {})
    robot.data.root_link_pos_w = torch.tensor([[0.0, 0.0, 0.78]])
    robot.data.root_link_quat_w = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    env.scene.__getitem__.return_value = robot
  wrapped = MagicMock()
  counter = SimpleNamespace(actions=0)

  def step(action):
    counter.actions += 1
    if randomized:
      robot.data.root_link_pos_w[0, 0] = 10
    flags.fill_(counter.actions == 2)
    return {}, torch.zeros(1), flags.clone(), {}

  wrapped.step.side_effect = step
  monkeypatch.setattr(module, "RslRlVecEnvWrapper", lambda *args, **kwargs: wrapped)
  runner = MagicMock()
  runner.get_inference_policy.return_value = lambda obs: torch.zeros((1, 1))
  monkeypatch.setattr(module, "MjlabOnPolicyRunner", lambda *args, **kwargs: runner)

  def sample(env, observations, reset_mask, rollout_command):
    return {
      "camera": torch.zeros((1, 7, 2, 48, 64), dtype=torch.float16),
      "teacher_labels": torch.tensor([[0.1, 1.0, 0.05, 1.0]]),
      "nominal_command": torch.tensor([[0.5, 0, 0]]),
      "reset": reset_mask.cpu().clone(),
      "termination": module._termination_flags(env).cpu().clone(),
    }

  monkeypatch.setattr(module, "_sample_batch", sample)
  checkpoint = tmp_path / "actor.pt"
  checkpoint.write_bytes(b"loader is mocked; original file remains read-only")
  args = Namespace(
    checkpoint=checkpoint,
    output_dir=tmp_path / "data",
    scenario="both_open",
    legacy_shared_render_context=False,
    enable_dynamics_randomization=False,
    rollout_command="nominal",
    num_envs=1,
    seed=0,
    device="cpu",
    steps=4,
    chunk_size=128,
    stop_after_stop_samples=quota,
    stop_on_first_termination=single,
  )
  report = module.collect(args)
  assert report["auto_reset"] == (not single)
  assert report["steps"] == samples
  assert report["executed_control_steps"] == actions == counter.actions
  assert report["stop_reason"] == reason
  if randomized:
    assert report["spawn_sampling"]["boundary_exit_position_w"][0] == 10
  expected_terminal = reason == "first_termination" or not single
  assert report["termination_counts"]["nonfoot_ground_contact"] == int(
    expected_terminal
  )
  chunk = torch.load(args.output_dir / report["chunks"][0]["file"], weights_only=True)
  if randomized:
    assert chunk["root_pose_w"].shape == (1, 7)
    assert chunk["root_pose_w"][0, 0] == 0
  assert len(chunk["camera"]) == samples
  assert int(chunk["reset"].sum()) == (1 if single else 2)
  if reason == "first_termination":
    assert not chunk["termination"].any()
    assert report["terminal_transition"] == {"dones": [True], "termination": [[True]]}
  else:
    assert report["terminal_transition"] is None
  assert json.loads((args.output_dir / "manifest.json").read_text()) == json.loads(
    json.dumps(report)
  )
  env.close.assert_called_once()
