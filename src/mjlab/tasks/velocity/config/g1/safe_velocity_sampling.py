"""Compatibility exports; canonical implementation lives in depth_vision."""

from mjlab.tasks.depth_vision.config.g1.sampling import (
  SafeVelocitySpawnSamplingCfg,
  SafeVelocitySpawnValidator,
  accept_randomized_spawn,
)

__all__ = [
  "SafeVelocitySpawnSamplingCfg",
  "SafeVelocitySpawnValidator",
  "accept_randomized_spawn",
]
