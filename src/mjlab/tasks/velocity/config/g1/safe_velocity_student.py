"""Compatibility exports; canonical implementation lives in depth_vision."""

from mjlab.tasks.depth_vision.student import (
  SAFE_VELOCITY_STUDENT_MODEL_VERSION,
  SafeVelocityStudentLossCfg,
  SafeVelocityVisionDataset,
  SafeVelocityVisionStudent,
  augment_recent_frame_dropout,
  decode_safe_velocity_student,
  safe_velocity_student_loss,
  validate_visual_isolation,
)

__all__ = [
  "SAFE_VELOCITY_STUDENT_MODEL_VERSION",
  "SafeVelocityStudentLossCfg",
  "SafeVelocityVisionDataset",
  "SafeVelocityVisionStudent",
  "augment_recent_frame_dropout",
  "decode_safe_velocity_student",
  "safe_velocity_student_loss",
  "validate_visual_isolation",
]
