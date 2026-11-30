"""Compatibility exports; canonical implementation lives in depth_vision."""

from mjlab.tasks.depth_vision.outcomes import (
  EXECUTION_OUTCOME_SCHEMA_VERSION,
  execution_outcome_targets,
)

__all__ = [
  "EXECUTION_OUTCOME_SCHEMA_VERSION",
  "execution_outcome_targets",
]
