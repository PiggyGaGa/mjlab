"""Registered G1 depth_vision task; legacy velocity task IDs remain available."""

from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import DEPTH_VISION_TASK_ID, unitree_g1_depth_vision_env_cfg
from .rl_cfg import unitree_g1_depth_vision_ppo_runner_cfg

register_mjlab_task(
  task_id=DEPTH_VISION_TASK_ID,
  env_cfg=unitree_g1_depth_vision_env_cfg(),
  play_env_cfg=unitree_g1_depth_vision_env_cfg(play=True),
  rl_cfg=unitree_g1_depth_vision_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)
