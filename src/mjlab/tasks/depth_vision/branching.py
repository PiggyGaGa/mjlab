"""Exact fork evidence and single-state future targets for offline branching."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import fields, is_dataclass
from typing import Any

import numpy as np
import torch

from mjlab.tasks.depth_vision.mdp.observations import camera_depth_validity_robust
from mjlab.tasks.depth_vision.outcomes import execution_outcome_targets
from mjlab.utils.buffers import CircularBuffer, DelayBuffer

BRANCHED_SCHEMA = "same_state_branched_execution_v1"
PHYSICS_FIELDS = (
  "time",
  "qpos",
  "qvel",
  "act",
  "history",
  "qacc_warmstart",
  "ctrl",
  "qfrc_applied",
  "xfrc_applied",
  "eq_active",
  "mocap_pos",
  "mocap_quat",
  "userdata",
)


def evidence_tree(value: Any) -> Any:
  """Copy supported mutable state to safe tensor/primitive evidence, fail closed."""
  if isinstance(value, torch.Tensor):
    if not torch.isfinite(value).all():
      raise ValueError("Nonfinite replay state")
    return value.detach().cpu().clone()
  if isinstance(value, np.ndarray):
    return evidence_tree(torch.from_numpy(value.copy()))
  if isinstance(value, torch.Generator):
    return {"generator": evidence_tree(value.get_state())}
  if isinstance(value, torch.device):
    return str(value)
  if value is None or isinstance(value, (str, int, float, bool)):
    return value
  if isinstance(value, dict):
    return {str(k): evidence_tree(v) for k, v in sorted(value.items())}
  if isinstance(value, (list, tuple)):
    return [evidence_tree(v) for v in value]
  if isinstance(value, (CircularBuffer, DelayBuffer, camera_depth_validity_robust)):
    return {
      "type": type(value).__name__,
      "state": evidence_tree({k: v for k, v in vars(value).items() if k != "_env"}),
    }
  if is_dataclass(value) and not isinstance(value, type):
    return {f.name: evidence_tree(getattr(value, f.name)) for f in fields(value)}
  raise TypeError(f"Unsupported replay evidence: {type(value).__name__}")


def tree_digest(tree: Any) -> str:
  """Hash dtype/shape and raw bytes; no floating-point tolerance or rounding."""
  digest = hashlib.sha256()

  def visit(value):
    if isinstance(value, torch.Tensor):
      value = value.detach().cpu().contiguous()
      digest.update(json.dumps([str(value.dtype), list(value.shape)]).encode())
      digest.update(value.numpy().tobytes())
    elif isinstance(value, dict):
      digest.update(b"{")
      for key in sorted(value):
        digest.update(json.dumps(key).encode())
        visit(value[key])
      digest.update(b"}")
    elif isinstance(value, list):
      digest.update(b"[")
      for item in value:
        visit(item)
      digest.update(b"]")
    else:
      digest.update(json.dumps(value, allow_nan=False).encode())

  visit(tree)
  return digest.hexdigest()


def executor_evidence(env, observations, location) -> dict[str, Any]:
  """Evidence for the frozen stateless G1 profile, not an arbitrary-state saver."""
  if env.num_envs != 1 or env.cfg.auto_reset:
    raise ValueError("Replay requires one world and no automatic resets")
  if str(env.device).startswith("cuda"):
    torch.cuda.synchronize(env.device)
  robot = env.scene["robot"]
  if any(
    act.cfg.delay_max_lag or type(act).__name__ != "BuiltinPositionActuator"
    for act in robot.actuators
  ):
    raise ValueError("Replay v1 requires delay-free builtin position actuators")
  actor = observations["actor"]
  proprio = torch.cat((actor[:, : location.start], actor[:, location.stop :]), -1)
  manager = env.observation_manager
  command = env.command_manager.get_term("twist")
  return evidence_tree(
    {
      "physics": {
        name: getattr(env.sim.data, name).detach() for name in PHYSICS_FIELDS
      },
      "visible": {"camera": observations["camera"], "proprioception": proprio},
      "observation_memory": {
        "delay": manager._group_obs_term_delay_buffer,
        "history": manager._group_obs_term_history_buffer,
        "camera_term": manager.get_term_cfg("camera", "depth_validity").func,
      },
      "control": {
        "action": env.action_manager.action,
        "previous_action": env.action_manager.prev_action,
        "previous_previous_action": env.action_manager.prev_prev_action,
        "processed_actions": {
          name: env.action_manager.get_term(name)._processed_actions
          for name in env.action_manager.active_terms
        },
        "encoder_bias": robot.data.encoder_bias,
        "command_tensors": {
          k: v for k, v in vars(command).items() if isinstance(v, torch.Tensor)
        },
        "episode_length": env.episode_length_buf,
        "common_step": env.common_step_counter,
      },
      "contact_memory": {
        name: {
          "history": getattr(sensor, "_history_state", None),
          "air_time": getattr(sensor, "_air_time_state", None),
        }
        for name, sensor in env.scene.sensors.items()
      },
      "rng": {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_device": torch.cuda.get_rng_state(env.device)
        if str(env.device).startswith("cuda")
        else None,
      },
    }
  )


def first_horizon_targets(trace, termination_flags, nominal, horizon_steps):
  """Label only the shared initial state from its actual post-branch transitions."""
  if not trace or len(trace) > horizon_steps:
    raise ValueError("Require 1..horizon executed branch transitions")
  candidate = torch.tensor([row["executed"] for row in trace])
  measured = torch.tensor([row["measured"] for row in trace])
  events = torch.zeros(len(trace), 2, dtype=torch.bool)
  events[:, 0] = torch.tensor([row["obstacle_contact"] for row in trace])
  events[-1, 1] = any(
    termination_flags.get(name, False)
    for name in ("fell_over", "pelvis_too_low", "nonfoot_ground_contact")
  )
  targets = execution_outcome_targets(
    candidate,
    candidate.new_tensor([nominal]).expand_as(candidate),
    measured,
    events,
    horizon_steps,
  )
  return {key: value[:1] for key, value in targets.items()}
