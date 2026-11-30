"""G1 depth_vision configurations composed from existing robot/scene factories."""

from mjlab.envs import mdp
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.sensor import ContactSensorCfg
from mjlab.tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_env_cfg
from mjlab.tasks.velocity.config.g1.safe_velocity import (
  unitree_g1_safe_velocity_3dgs_env_cfg,
)
from mjlab.tasks.velocity.config.g1.safe_velocity_scenarios import (
  SAFE_VELOCITY_SCENARIO_CATALOG,
)
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

DEPTH_VISION_TASK_ID = "Mjlab-Depth-Vision-Unitree-G1-3DGS"


def _full_robot_contacts(cfg):
  names = cfg.rewards["base_obstacle_collision"].params["sensor_names"]
  for sensor in cfg.scene.sensors or ():
    if isinstance(sensor, ContactSensorCfg) and sensor.name in names:
      sensor.primary.pattern = ".*"


def unitree_g1_depth_vision_env_cfg(play: bool = False, scenario_id: str = "both_open"):
  """Perceptive velocity baseline with nominal tracking and contact costs.

  No distance-rule target or learned risk checkpoint is installed here. Offline
  predictor training and frozen-executor diagnostics are separate entry points.
  """
  cfg = unitree_g1_safe_velocity_3dgs_env_cfg(play=play, scenario_id=scenario_id)
  cfg.rewards.pop("safe_velocity_tracking")
  nominal = unitree_g1_flat_env_cfg(play=play)
  for name in ("track_linear_velocity", "track_angular_velocity"):
    cfg.rewards[name] = nominal.rewards[name]
  _full_robot_contacts(cfg)
  return cfg


def unitree_g1_depth_vision_execution_env_cfg(scenario_id: str, seed: int):
  """Preserve the frozen-executor collection/evaluation configuration exactly."""
  cfg = unitree_g1_safe_velocity_3dgs_env_cfg(play=True, scenario_id=scenario_id)
  cfg.scene.num_envs = 1
  cfg.seed = seed
  cfg.auto_reset = False
  cfg.observations["actor"].terms["command"] = ObservationTermCfg(
    func=mdp.generated_commands, params={"command_name": "twist"}
  )
  cfg.observations["camera"].terms["depth_validity"].params["enable_corruption"] = True
  cfg.rewards.pop("safe_velocity_tracking")
  for event in ("foot_friction", "encoder_bias", "base_com"):
    cfg.events.pop(event, None)
  twist = cfg.commands["twist"]
  assert isinstance(twist, UniformVelocityCommandCfg)
  command = SAFE_VELOCITY_SCENARIO_CATALOG.scenario(scenario_id).nominal_command
  twist.ranges.lin_vel_x = (command[0], command[0])
  twist.ranges.lin_vel_y = (command[1], command[1])
  twist.ranges.ang_vel_z = (command[2], command[2])
  twist.rel_forward_envs = twist.rel_standing_envs = 0.0
  _full_robot_contacts(cfg)
  return cfg
