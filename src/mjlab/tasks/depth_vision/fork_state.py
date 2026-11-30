"""Task-local in-place state forks for the supported frozen G1 executor."""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch
import warp as wp

# Configuration/model/scene handles are static in the supported executor. Sensor
# and entity runtime data are separate explicit roots. No generic checkpoint API.
_STATIC = {
  "cfg",
  "_cfg",
  "_env",
  "_entity",
  "scene",
  "_scene",
  "sim",
  "_sim",
  "model",
  "_model",
  "_mj_model",
  "_wp_model",
  "_spec",
  "spec",
  "indexing",
  "_indexing",
  "_context",
  "_sensor_context",
}


class ExecutorFork:
  """Restore tensors in place and Python buffer bindings, preserving CUDA graphs.

  Supports a stateless actor and fixed model parameters. The caller must validate
  the profile and independently check restored evidence before executing a branch.
  """

  @torch.no_grad()
  def __init__(self, roots: list[Any], device: str):
    self.device = device
    if device.startswith("cuda"):
      torch.cuda.synchronize(device)
    self._nodes: list[tuple[str, Any, Any]] = []
    seen: dict[int, int] = {}

    def freeze(value):
      if isinstance(value, (str, int, float, bool, type(None))):
        return ("literal", value)
      identity = id(value)
      if identity in seen:
        return ("node", seen[identity])
      index = len(self._nodes)
      seen[identity] = index
      self._nodes.append(("pending", value, None))
      if isinstance(value, torch.Tensor):
        node = ("tensor", value, value.detach().clone())
      elif isinstance(value, wp.array):
        node = ("warp", value, wp.clone(value))
      elif isinstance(value, np.ndarray):
        node = ("numpy", value, value.copy())
      elif isinstance(value, torch.Generator):
        node = ("generator", value, value.get_state().clone())
      elif isinstance(value, dict):
        node = ("dict", value, [(k, freeze(v)) for k, v in value.items()])
      elif isinstance(value, list):
        node = ("list", value, [freeze(v) for v in value])
      elif isinstance(value, tuple):
        node = ("tuple", value, [freeze(v) for v in value])
      elif hasattr(value, "__dict__") and type(value).__module__.startswith(
        ("mjlab.", "mujoco_warp.")
      ):
        node = (
          "object",
          value,
          {k: freeze(v) for k, v in vars(value).items() if k not in _STATIC},
        )
      else:
        # Device, callable, native and stream handles are immutable handles here.
        node = ("handle", value, None)
      self._nodes[index] = node
      return ("node", index)

    self._roots = [freeze(root) for root in roots]
    self._python_rng = random.getstate()
    self._numpy_rng = np.random.get_state()
    self._torch_rng = torch.get_rng_state().clone()
    self._device_rng = (
      torch.cuda.get_rng_state(device).clone() if device.startswith("cuda") else None
    )
    if device.startswith("cuda"):
      torch.cuda.synchronize(device)

  @torch.no_grad()
  def restore(self):
    visited: set[int] = set()

    def thaw(reference):
      kind, value = reference
      if kind == "literal":
        return value
      tag, original, saved = self._nodes[value]
      if value in visited:
        return original
      visited.add(value)
      if tag == "tensor":
        original.copy_(saved)
      elif tag == "warp":
        wp.copy(original, saved)
      elif tag == "numpy":
        original[...] = saved
      elif tag == "generator":
        original.set_state(saved)
      elif tag == "dict":
        entries = [(k, thaw(v)) for k, v in saved]
        original.clear()
        original.update(entries)
      elif tag == "list":
        original[:] = [thaw(v) for v in saved]
      elif tag == "tuple":
        for v in saved:
          thaw(v)
      elif tag == "object":
        state = {k: thaw(v) for k, v in saved.items()}
        preserved = {k: v for k, v in vars(original).items() if k in _STATIC}
        vars(original).clear()
        vars(original).update(preserved)
        vars(original).update(state)
      return original

    for root in self._roots:
      thaw(root)
    random.setstate(self._python_rng)
    np.random.set_state(self._numpy_rng)
    torch.set_rng_state(self._torch_rng)
    if self._device_rng is not None:
      torch.cuda.set_rng_state(self._device_rng, self.device)
      torch.cuda.synchronize(self.device)

  @classmethod
  def capture(cls, env):
    return cls(
      [
        env.sim.wp_data,
        env,
        env.scene.sensors,
        env.scene["robot"].data,
      ],
      str(env.device),
    )
