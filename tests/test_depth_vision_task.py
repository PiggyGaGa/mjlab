"""Independent depth_vision ownership preserves legacy modules and task defaults."""

import inspect
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from conftest import get_test_device

from mjlab.envs import ManagerBasedRlEnv, mdp
from mjlab.sensor import CameraSensorCfg, ContactSensorCfg, RayCastSensorCfg
from mjlab.tasks.depth_vision import outcomes, risk, student
from mjlab.tasks.depth_vision.config.g1 import DEPTH_VISION_TASK_ID, sampling
from mjlab.tasks.depth_vision.config.g1.env_cfgs import (
  unitree_g1_depth_vision_execution_env_cfg,
)
from mjlab.tasks.depth_vision.mdp.observations import camera_depth_validity_robust
from mjlab.tasks.g1_3dgs_vision import camera_depth_validity_robust as old_observation
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg
from mjlab.tasks.velocity.config.g1 import (
  safe_velocity_outcomes,
  safe_velocity_risk,
  safe_velocity_sampling,
  safe_velocity_student,
)
from mjlab.tasks.velocity.config.g1.safe_velocity import SAFE_VELOCITY_TASK_ID


def test_depth_vision_task_is_registered_with_visible_actor_and_nominal_costs():
  assert DEPTH_VISION_TASK_ID in list_tasks()
  cfg = load_env_cfg(DEPTH_VISION_TASK_ID)
  agent = load_rl_cfg(DEPTH_VISION_TASK_ID)
  assert agent.experiment_name == "g1_depth_vision"
  assert agent.obs_groups["actor"] == ("actor", "camera")
  assert agent.obs_groups["critic"] == ("critic",)
  assert cfg.observations["camera"].history_length == 7
  assert cfg.observations["actor"].terms["command"].func is mdp.generated_commands
  assert (
    "safe_velocity_tracking" not in cfg.rewards
    and "safety_teacher" not in cfg.observations
  )
  assert cfg.rewards["track_linear_velocity"].weight == 2.0
  assert cfg.rewards["track_angular_velocity"].weight == 2.0
  assert cfg.rewards["base_obstacle_collision"].weight < 0
  cameras = [s for s in cfg.scene.sensors if isinstance(s, CameraSensorCfg)]
  assert len(cameras) == 1 and cameras[0].enabled_geom_groups == (1, 2)
  assert not any(isinstance(s, RayCastSensorCfg) for s in cfg.scene.sensors)
  names = cfg.rewards["base_obstacle_collision"].params["sensor_names"]
  assert all(
    s.primary.pattern == ".*"
    for s in cfg.scene.sensors
    if isinstance(s, ContactSensorCfg) and s.name in names
  )
  assert cfg.scene.gaussian_splats is not None
  # Editing a loaded task does not mutate registry prototypes or legacy configs.
  cfg.rewards["track_linear_velocity"].weight = 999
  assert (
    load_env_cfg(DEPTH_VISION_TASK_ID).rewards["track_linear_velocity"].weight == 2.0
  )
  old = load_env_cfg(SAFE_VELOCITY_TASK_ID)
  assert (
    "safe_velocity_tracking" in old.rewards
    and old.rewards["track_linear_velocity"].weight == 0
  )


def test_legacy_imports_are_identity_aliases_not_copied_implementations():
  for old, new, names in [
    (
      safe_velocity_risk,
      risk,
      [
        "ExecutionRiskModel",
        "ExecutionRiskDataset",
        "execution_risk_loss",
        "risk_metrics",
      ],
    ),
    (safe_velocity_outcomes, outcomes, ["execution_outcome_targets"]),
    (
      safe_velocity_sampling,
      sampling,
      [
        "SafeVelocitySpawnSamplingCfg",
        "SafeVelocitySpawnValidator",
        "accept_randomized_spawn",
      ],
    ),
    (
      safe_velocity_student,
      student,
      ["SafeVelocityVisionStudent", "augment_recent_frame_dropout"],
    ),
  ]:
    for name in names:
      assert getattr(old, name) is getattr(new, name)
      assert "/depth_vision/" in inspect.getfile(getattr(new, name))
  assert old_observation is camera_depth_validity_robust


def test_frozen_execution_profile_remains_separate_from_visual_rl_baseline():
  cfg = unitree_g1_depth_vision_execution_env_cfg("free", 42)
  assert cfg.seed == 42 and cfg.scene.num_envs == 1 and not cfg.auto_reset
  assert cfg.rewards["track_linear_velocity"].weight == 0
  assert cfg.rewards["track_angular_velocity"].weight == 0
  assert "safe_velocity_tracking" not in cfg.rewards
  assert cfg.observations["camera"].terms["depth_validity"].params["enable_corruption"]
  assert not {"foot_friction", "encoder_bias", "base_com"} & set(cfg.events)


def test_risk_weights_load_through_both_namespaces(tmp_path: Path):
  before = safe_velocity_risk.ExecutionRiskModel(
    history_length=2, proprio_dim=4, image_shape=(16, 16)
  )
  path = tmp_path / "old-import-state.pt"
  torch.save(before.state_dict(), path)
  after = risk.ExecutionRiskModel(history_length=2, proprio_dim=4, image_shape=(16, 16))
  after.load_state_dict(torch.load(path, weights_only=True), strict=True)
  for key, value in before.state_dict().items():
    torch.testing.assert_close(value, after.state_dict()[key])


@pytest.mark.slow
def test_registered_depth_vision_reset_step_with_fixture_visual(tmp_path: Path):
  props = "x y z scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3 opacity f_dc_0 f_dc_1 f_dc_2".split()
  ply = tmp_path / "fixture.ply"
  ply.write_text(
    "\n".join(
      [
        "ply",
        "format ascii 1.0",
        "element vertex 2",
        *[f"property float {p}" for p in props],
        "end_header",
        "1 0 0 -2 -2 -2 1 0 0 0 5 0 0 0",
        "2 0 0 -2 -2 -2 1 0 0 0 5 0 0 0",
        "",
      ]
    )
  )
  cfg = load_env_cfg(DEPTH_VISION_TASK_ID, play=True)
  cfg.scene.num_envs = 1
  assert cfg.scene.gaussian_splats is not None
  asset = replace(cfg.scene.gaussian_splats.assets[0], path=str(ply))
  cfg.scene.gaussian_splats = replace(cfg.scene.gaussian_splats, assets=(asset,))
  device = get_test_device()
  env = ManagerBasedRlEnv(cfg, device=device)
  try:
    observations, _ = env.reset()
    camera = observations["camera"]
    assert isinstance(camera, torch.Tensor) and camera.shape == (1, 7, 2, 48, 64)
    context = env.scene.sensor_context
    assert context is not None and context.has_cameras and not context.has_raycasts
    observations, reward, *_ = env.step(torch.zeros((1, 29), device=device))
    camera = observations["camera"]
    assert isinstance(camera, torch.Tensor) and isinstance(reward, torch.Tensor)
    assert torch.isfinite(camera).all() and torch.isfinite(reward).all()
  finally:
    env.close()
