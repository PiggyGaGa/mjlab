"""Learned command scaling over an immutable locomotion executor."""

from __future__ import annotations

from typing import Any

import torch
from rsl_rl.env import VecEnv
from tensordict import TensorDict

from mjlab.envs import mdp
from mjlab.utils.spaces import Box, batch_space

COMMAND_POLICY_SCHEMA = "depth_vision_frozen_executor_command_v1"


def scale_command(logits: torch.Tensor, nominal: torch.Tensor):
  if logits.shape != (nominal.shape[0], 1) or nominal.shape[1:] != (3,):
    raise ValueError("Expected one command logit and three nominal coordinates")
  if not torch.isfinite(logits).all() or not torch.isfinite(nominal).all():
    raise ValueError("Nonfinite command policy input")
  alpha = logits.sigmoid()
  return nominal * alpha, alpha


def execution_consistency_cost(env):
  """Compute after physics and before automatic reset, in the reward manager."""
  command = getattr(env, "depth_vision_issued_command", None)
  if command is None:
    raise RuntimeError("Command training requires FrozenCommandEnv")
  data = env.scene["robot"].data
  measured = torch.cat(
    (data.root_link_lin_vel_b[:, :2], data.root_link_ang_vel_b[:, 2:3]), -1
  )
  error = measured - command
  env.depth_vision_execution_error = error.detach().clone()
  return error.square().sum(-1)


def reset_training_spawns(env, env_ids, poses):
  """Sample train-only poses; public upstream reset retains robot defaults."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  selected = torch.randint(len(poses), (len(env_ids),), device=env.device)
  if not hasattr(env, "depth_vision_spawn_counts"):
    env.depth_vision_spawn_counts = torch.zeros(
      len(poses), dtype=torch.long, device=env.device
    )
  env.depth_vision_spawn_counts += torch.bincount(selected, minlength=len(poses))
  for index, pose in enumerate(poses):
    ids = env_ids[selected == index]
    if len(ids):
      mdp.reset_root_state_uniform(env, ids, pose_range=pose, velocity_range={})


class FrozenCommandEnv(VecEnv):
  """Compose an initialized 29-action inner env with a one-action upper policy."""

  def __init__(
    self, inner, executor: torch.nn.Module, location: slice, contract: dict[str, Any]
  ):
    self.inner = inner
    self.executor = executor.eval().requires_grad_(False)
    self.location = location
    self.control_contract = contract
    self.num_envs, self.device = inner.num_envs, inner.device
    self.num_actions = 1
    self.max_episode_length = inner.max_episode_length
    self.cfg = inner.cfg
    self.action_space = batch_space(Box(shape=(1,)), self.num_envs)
    self._obs = inner.get_observations()

  @property
  def unwrapped(self):
    return self.inner.unwrapped

  @property
  def episode_length_buf(self) -> torch.Tensor:
    return self.inner.episode_length_buf

  @episode_length_buf.setter
  def episode_length_buf(self, value: torch.Tensor) -> None:  # pyright: ignore[reportIncompatibleVariableOverride]
    self.inner.episode_length_buf = value

  def get_observations(self):
    self._obs = self.inner.get_observations()
    return self._obs

  @torch.no_grad()
  def step(self, actions):
    nominal = self.unwrapped.command_manager.get_command("twist").clone()
    issued, alpha = scale_command(actions, nominal)
    actor = self._obs["actor"].clone()
    actor[:, self.location] = issued
    low_actions = self.executor(
      TensorDict({"actor": actor}, batch_size=[self.num_envs])
    )
    if not torch.isfinite(low_actions).all():
      raise RuntimeError("Nonfinite frozen-executor action")
    self.unwrapped.depth_vision_issued_command = issued.clone()
    obs, reward, done, extras = self.inner.step(low_actions)
    self._obs = obs
    extras["command_control"] = {
      "alpha": alpha.clone(),
      "issued": issued.clone(),
      "nominal": nominal,
      "execution_error": self.unwrapped.depth_vision_execution_error.clone(),
    }
    return obs, reward, done, extras

  def close(self):
    self.inner.close()
