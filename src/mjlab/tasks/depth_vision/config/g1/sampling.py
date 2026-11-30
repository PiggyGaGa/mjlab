"""CPU collision checks for opt-in G1 offline collection reset sampling."""

import copy
import hashlib
import inspect
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import numpy.typing as npt

from mjlab.entity import Entity


@dataclass(frozen=True)
class SafeVelocitySpawnSamplingCfg:
  """Offsets in the scene spawn frame; these are not world-coordinate bounds."""

  x_range: tuple[float, float] = (-0.6, 0.6)
  y_range: tuple[float, float] = (-0.4, 0.4)
  yaw_range_deg: tuple[float, float] = (-60.0, 60.0)
  max_attempts: int = 32
  obstacle_margin_m: float = 0.02
  max_support_drop_m: float = 0.15
  penetration_tolerance_m: float = 0.001

  def __post_init__(self) -> None:
    for bounds in (self.x_range, self.y_range, self.yaw_range_deg):
      if not all(math.isfinite(v) for v in bounds) or bounds[0] >= bounds[1]:
        raise ValueError("Spawn ranges must be finite and strictly increasing")
    if self.max_attempts < 1:
      raise ValueError("Spawn max_attempts must be positive")
    for value in (
      self.obstacle_margin_m,
      self.max_support_drop_m,
      self.penetration_tolerance_m,
    ):
      if not math.isfinite(value) or value <= 0:
        raise ValueError("Spawn validation distances must be finite and positive")

  @property
  def pose_range(self) -> dict[str, tuple[float, float]]:
    return {
      "x": self.x_range,
      "y": self.y_range,
      "z": (0.02, 0.02),
      "yaw": (
        math.radians(self.yaw_range_deg[0]),
        math.radians(self.yaw_range_deg[1]),
      ),
    }


class SafeVelocitySpawnValidator:
  """Check a reset pose without using camera pixels or changing simulation state.

  Support rays check five points around each foot site, not a stability proof.
  Collision queries use the compiled model, including its contact filters.
  """

  def __init__(
    self,
    model: mujoco.MjModel,
    robot_geom_ids: list[int],
    root_qpos_adr: list[int],
    foot_site_ids: list[int],
    ground_geom_ids: list[int],
    allowed_region_xy: tuple[float, float, float, float],
    cfg: SafeVelocitySpawnSamplingCfg,
  ) -> None:
    if not robot_geom_ids or len(root_qpos_adr) != 7 or len(foot_site_ids) != 2:
      raise ValueError("Spawn checks require robot geoms, free root and two feet")
    if not ground_geom_ids or any(i < 0 for i in foot_site_ids + ground_geom_ids):
      raise ValueError("Spawn support requires named foot sites and ground geoms")
    # G1 and scene collision geoms share group3. Isolate robot ray visibility on
    # a CPU model copy; never change host/GPU simulation model groups.
    model = copy.copy(model)
    self.model = model
    self.data = mujoco.MjData(model)
    self.robot = set(robot_geom_ids)
    self.root_adr = root_qpos_adr
    self.feet = foot_site_ids
    self.ground = set(ground_geom_ids)
    self.region = allowed_region_xy
    self.cfg = cfg
    self.obstacles = [
      g
      for g in range(model.ngeom)
      if g not in self.robot | self.ground
      and (model.geom_contype[g] or model.geom_conaffinity[g])
    ]
    # Ray groups include collidable environment geometry, excluding robot-only
    # groups. An unexpected hit (e.g. a platform) is rejected, not called ground.
    self.ray_groups = np.zeros(6, dtype=np.uint8)
    for geom in self.ground | set(self.obstacles):
      self.ray_groups[model.geom_group[geom]] = 1
    if self.ray_groups[5]:
      raise ValueError("Spawn support checks reserve group5 for robot ray exclusion")
    model.geom_group[robot_geom_ids] = 5

  def check(self, qpos: npt.NDArray[np.float64]) -> dict[str, object]:
    if qpos.shape != (self.model.nq,) or not np.isfinite(qpos).all():
      return {"accepted": False, "reason": "nonfinite_or_invalid_qpos"}
    pose = qpos[self.root_adr]
    x0, x1, y0, y1 = self.region
    if not (x0 <= pose[0] <= x1 and y0 <= pose[1] <= y1):
      return {"accepted": False, "reason": "outside_allowed_region"}
    self.data.qpos[:] = qpos
    mujoco.mj_forward(self.model, self.data)
    for contact in self.data.contact:
      first, second = int(contact.geom1), int(contact.geom2)
      if (first in self.robot) != (second in self.robot):
        if contact.dist < -self.cfg.penetration_tolerance_m:
          return {"accepted": False, "reason": "initial_penetration"}
    for first in self.robot:
      for second in self.obstacles:
        compatible = (
          self.model.geom_contype[first] & self.model.geom_conaffinity[second]
        ) or (self.model.geom_contype[second] & self.model.geom_conaffinity[first])
        if compatible:
          distance = mujoco.mj_geomDistance(
            self.model,
            self.data,
            first,
            second,
            self.cfg.obstacle_margin_m,
            None,
          )
          if distance < self.cfg.obstacle_margin_m:
            return {"accepted": False, "reason": "obstacle_margin"}
    support_distances = []
    hit = np.array([-1], dtype=np.int32)
    direction = np.array([0.0, 0.0, -1.0])
    for site in self.feet:
      for dx, dy in ((0, 0), (0.06, 0), (-0.06, 0), (0, 0.04), (0, -0.04)):
        point = self.data.site_xpos[site] + np.array([dx, dy, 0.05])
        distance = mujoco.mj_ray(
          self.model, self.data, point, direction, self.ray_groups, True, -1, hit
        )
        if (
          hit[0] not in self.ground
          or distance < 0
          or distance > self.cfg.max_support_drop_m
        ):
          return {"accepted": False, "reason": "unsupported_foot"}
        support_distances.append(float(distance))
    return {
      "accepted": True,
      "reason": "accepted",
      "root_pose_w": pose.tolist(),
      "support_ray_distances_m": support_distances,
    }


def accept_randomized_spawn(
  env: Any,
  sampling: SafeVelocitySpawnSamplingCfg,
  allowed_region_xy: tuple[float, float, float, float],
  validator_factory=None,
) -> dict[str, Any]:
  robot = env.scene["robot"]
  if not isinstance(robot, Entity):
    raise TypeError("Spawn validation requires the robot entity")
  model = env.sim.mj_model
  validator = (validator_factory or SafeVelocitySpawnValidator)(
    model,
    robot.indexing.geom_ids.cpu().tolist(),
    robot.indexing.free_joint_q_adr.cpu().tolist(),
    [model.site(f"robot/{side}_foot").id for side in ("left", "right")],
    [model.geom("ground").id],
    allowed_region_xy,
    sampling,
  )
  rejected: dict[str, int] = defaultdict(int)
  for attempt in range(1, sampling.max_attempts + 1):
    # The wrapper already performed the first reset. Retry only before collecting
    # any sample; env.reset clears observation history for the new candidate.
    if attempt > 1:
      env.reset()
    qpos = env.sim.data.qpos.detach().cpu().numpy()[0].astype("float64")
    result = validator.check(qpos)
    if result["accepted"]:
      return {
        "config": asdict(sampling),
        "offset_frame": "scene_spawn",
        "attempts": attempt,
        "rejected": dict(rejected),
        "validation": result,
        "trajectory_pose_field": "root_pose_w",
        "validator_source_sha256": hashlib.sha256(
          Path(inspect.getfile(SafeVelocitySpawnValidator)).read_bytes()
        ).hexdigest(),
      }
    rejected[str(result["reason"])] += 1
  raise RuntimeError(
    f"No valid randomized spawn after {sampling.max_attempts} resets: {dict(rejected)}"
  )
