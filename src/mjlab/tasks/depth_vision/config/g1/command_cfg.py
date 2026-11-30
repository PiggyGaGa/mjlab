"""Standalone command-PPO profile; existing registered joint-action task is intact."""

import torch

from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg, apply_scene_manifest
from mjlab.tasks.depth_vision.command_control import (
  execution_consistency_cost,
  reset_training_spawns,
)
from mjlab.tasks.depth_vision.config.g1.env_cfgs import (
  unitree_g1_depth_vision_execution_env_cfg,
)
from mjlab.tasks.depth_vision.config.g1.rl_cfg import (
  unitree_g1_depth_vision_ppo_runner_cfg,
)
from mjlab.tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_env_cfg
from mjlab.tasks.velocity.config.g1.safe_velocity_baseline import (
  safe_velocity_base_obstacle_collision_cost,
)
from mjlab.tasks.velocity.config.g1.safe_velocity_scenarios import (
  SAFE_VELOCITY_SCENARIO_CATALOG,
)
from mjlab.utils.lab_api.math import euler_xyz_from_quat

TRAIN_SCENARIOS = ("free", "left_open", "both_open")


def obstacle_termination(env, sensor_names):
  return (
    safe_velocity_base_obstacle_collision_cost(env, sensor_names, force_threshold=0) > 0
  )


def command_training_env_cfg(num_envs=3, seed=0):
  cfg = unitree_g1_depth_vision_execution_env_cfg("both_open", seed)
  cfg.auto_reset = True
  cfg.scene.num_envs = num_envs
  cfg.episode_length_s = 10.0
  nominal = unitree_g1_flat_env_cfg(play=True)
  for name in ("track_linear_velocity", "track_angular_velocity"):
    cfg.rewards[name] = nominal.rewards[name]
  cfg.rewards["execution_consistency"] = RewardTermCfg(
    func=execution_consistency_cost, weight=-2.0
  )
  cfg.rewards["base_obstacle_collision"].weight = -100.0
  cfg.rewards["base_obstacle_collision"].params["force_threshold"] = 0.0
  cfg.terminations["obstacle_contact"] = TerminationTermCfg(
    func=obstacle_termination,
    params={
      "sensor_names": cfg.rewards["base_obstacle_collision"].params["sensor_names"]
    },
  )
  poses = []
  for scenario_id in TRAIN_SCENARIOS:
    scenario = SAFE_VELOCITY_SCENARIO_CATALOG.scenario(scenario_id)
    if scenario.split != "train":
      raise ValueError("Command fitting requires train-only poses")
    scene = SceneCfg()
    apply_scene_manifest(
      scene,
      SAFE_VELOCITY_SCENARIO_CATALOG.scene_manifest,
      spawn_point=scenario.spawn_point,
    )
    rotation = euler_xyz_from_quat(torch.tensor([scene.spawn_quaternion_wxyz]))
    pose = {
      key: (float(value), float(value))
      for key, value in zip(("x", "y", "z"), scene.spawn_position, strict=True)
    }
    pose["z"] = (pose["z"][0] + 0.02, pose["z"][1] + 0.02)
    pose.update(
      {
        key: (float(value[0]), float(value[0]))
        for key, value in zip(("roll", "pitch", "yaw"), rotation, strict=True)
      }
    )
    poses.append(pose)
  cfg.scene.spawn_position = (0.0, 0.0, 0.0)
  cfg.scene.spawn_quaternion_wxyz = (1.0, 0.0, 0.0, 0.0)
  cfg.events["reset_base"] = EventTermCfg(
    func=reset_training_spawns, mode="reset", params={"poses": tuple(poses)}
  )
  return cfg


def command_training_rl_cfg():
  cfg = unitree_g1_depth_vision_ppo_runner_cfg()
  cfg.experiment_name = "g1_depth_vision_command"
  cfg.logger = "tensorboard"
  cfg.upload_model = False
  cfg.algorithm.learning_rate = 3e-4
  cfg.algorithm.schedule = "fixed"
  cfg.algorithm.num_learning_epochs = 5
  cfg.algorithm.num_mini_batches = 3
  cfg.save_interval = 50
  return cfg
