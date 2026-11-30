"""Reuse the temporal visual actor and asymmetric critic for depth_vision."""

from mjlab.tasks.velocity.config.g1.rl_cfg import (
  unitree_g1_3dgs_depth_validity_history_robust_asymmetric_ppo_runner_cfg,
)


def unitree_g1_depth_vision_ppo_runner_cfg():
  cfg = unitree_g1_3dgs_depth_validity_history_robust_asymmetric_ppo_runner_cfg()
  cfg.experiment_name = "g1_depth_vision"
  return cfg
