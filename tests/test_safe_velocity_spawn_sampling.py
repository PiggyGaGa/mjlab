"""Check randomized collection reset constraints with real CPU MuJoCo geometry."""

import importlib
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import mujoco
import numpy as np
import pytest
import torch

from mjlab.scene import Scene
from mjlab.tasks.velocity.config.g1.safe_velocity import (
  unitree_g1_safe_velocity_vision_data_3dgs_env_cfg,
)
from mjlab.tasks.velocity.config.g1.safe_velocity_sampling import (
  SafeVelocitySpawnSamplingCfg,
  SafeVelocitySpawnValidator,
)


def _validator():
  model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
  <geom name="ground" type="box" size="2 2 .1" pos="0 0 -.1" group="3"/>
  <geom name="obstacle" type="box" size=".15 .4 .7" pos="1 0 .7" group="3"/>
  <body name="robot" pos="0 0 .75"><freejoint/>
    <geom name="torso" type="box" size=".15 .1 .3" group="3"/>
    <geom name="left_foot" type="sphere" pos="0 .1 -.7" size=".02" group="3"/>
    <geom name="right_foot" type="sphere" pos="0 -.1 -.7" size=".02" group="3"/>
    <site name="left" pos="0 .1 -.7"/>
    <site name="right" pos="0 -.1 -.7"/>
  </body>
</worldbody></mujoco>""")
  validator = SafeVelocitySpawnValidator(
    model,
    [2, 3, 4],
    list(range(7)),
    [0, 1],
    [0],
    (-4, 4, -4, 4),
    SafeVelocitySpawnSamplingCfg(),
  )
  return model, validator


@pytest.mark.parametrize(
  "x,z,reason",
  [
    (0, 0.75, "accepted"),
    (1, 0.75, "initial_penetration"),
    (0.69, 0.75, "obstacle_margin"),
    (2.5, 0.75, "unsupported_foot"),
    (0, 1.0, "unsupported_foot"),
    (0, 0.68, "initial_penetration"),
    (5, 0.75, "outside_allowed_region"),
  ],
)
def test_spawn_collision_and_support(x, z, reason):
  model, validator = _validator()
  qpos = model.qpos0.copy()
  qpos[[0, 2]] = (x, z)
  result = validator.check(qpos)
  assert result["reason"] == reason
  assert result["accepted"] == (reason == "accepted")
  # Robot and floor share group3; support must exclude the robot on the CPU copy.
  assert np.all(model.geom_group == 3)
  if reason == "accepted":
    distances = result["support_ray_distances_m"]
    assert isinstance(distances, list) and len(distances) == 10
    np.testing.assert_array_equal(result["root_pose_w"], qpos)


def test_spawn_config_and_training_only_activation(monkeypatch):
  monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/tools"))
  module = importlib.import_module("collect_safe_velocity_vision_data")
  original = {"yaw": (0, 0)}
  cfg = SimpleNamespace(
    events={"reset_base": SimpleNamespace(params={"pose_range": original})}
  )
  args = Namespace(randomize_spawn=False)
  assert module._configure_spawn_sampling(args, cfg, "train") is None
  assert cfg.events["reset_base"].params["pose_range"] is original
  args = Namespace(
    randomize_spawn=True,
    num_envs=1,
    stop_on_first_termination=True,
    spawn_x_range=(-0.6, 0.6),
    spawn_y_range=(-0.4, 0.4),
    spawn_yaw_range_deg=(-60, 60),
    spawn_max_attempts=32,
  )
  with pytest.raises(ValueError, match="train split"):
    module._configure_spawn_sampling(args, cfg, "validation")
  module._configure_spawn_sampling(args, cfg, "train")
  assert cfg.events["reset_base"].params["pose_range"]["x"] == (-0.6, 0.6)
  assert cfg.events["reset_base"].params["pose_range"]["yaw"][1] == pytest.approx(
    np.pi / 3
  )
  args.num_envs = 2
  with pytest.raises(ValueError, match="num-envs=1"):
    module._configure_spawn_sampling(args, cfg, "train")
  with pytest.raises(ValueError, match="finite"):
    SafeVelocitySpawnSamplingCfg(x_range=(float("nan"), 1))


@pytest.mark.parametrize("accepted", [True, False])
@pytest.mark.parametrize("source", ["tensor", "device_guard"])
def test_spawn_retry_before_collection_and_bounded_failure(
  monkeypatch, accepted, source
):
  monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/tools"))
  module = importlib.import_module("collect_safe_velocity_vision_data")
  robot = MagicMock(spec=module.Entity)
  robot.indexing = SimpleNamespace(
    geom_ids=torch.tensor([0]), free_joint_q_adr=torch.arange(7)
  )
  env = MagicMock()
  env.scene.__getitem__.return_value = robot
  qpos = MagicMock(spec=torch.Tensor)
  if source == "tensor":
    env.sim.data.qpos = torch.zeros((1, 7), requires_grad=True)
  else:
    # Model a device tensor that cannot expose NumPy storage before a host copy.
    qpos.numpy.side_effect = TypeError("Device tensor requires a CPU copy")
    qpos.detach.return_value = qpos
    qpos.cpu.return_value = torch.zeros((1, 7))
    env.sim.data.qpos = qpos
  validator = MagicMock()
  validator.check.side_effect = [
    {"accepted": False, "reason": "unsupported_foot"},
    {"accepted": accepted, "reason": "accepted" if accepted else "obstacle_margin"},
  ]
  monkeypatch.setattr(module, "SafeVelocitySpawnValidator", lambda *args: validator)
  sampling = SafeVelocitySpawnSamplingCfg(max_attempts=2)
  if accepted:
    record = module._accept_randomized_spawn(env, sampling, (-4, 4, -4, 4))
    assert record["attempts"] == 2
    assert record["rejected"] == {"unsupported_foot": 1}
  else:
    with pytest.raises(RuntimeError, match="No valid randomized spawn after 2"):
      module._accept_randomized_spawn(env, sampling, (-4, 4, -4, 4))
  env.reset.assert_called_once_with()
  assert validator.check.call_count == 2
  for call in validator.check.call_args_list:
    qpos_array = call.args[0]
    assert isinstance(qpos_array, np.ndarray) and qpos_array.dtype == np.float64
    np.testing.assert_array_equal(qpos_array, np.zeros(7))
  if source == "device_guard":
    assert qpos.cpu.call_count == 2
    qpos.numpy.assert_not_called()


def test_real_g1_reset_geometry_support_and_pose_variation():
  cfg = unitree_g1_safe_velocity_vision_data_3dgs_env_cfg(
    play=True, scenario_id="both_open"
  )
  model = Scene(cfg.scene, device="cpu").compile()
  robot = [i for i in range(model.ngeom) if model.geom(i).name.startswith("robot/")]
  validator = SafeVelocitySpawnValidator(
    model,
    robot,
    list(range(7)),
    [model.site(f"robot/{side}_foot").id for side in ("left", "right")],
    [model.geom("ground").id],
    (-2.2, 2.5, -5.4, 2.9),
    SafeVelocitySpawnSamplingCfg(),
  )
  reference = model.key_qpos[0].copy()
  reference[2] += 0.02
  assert validator.check(reference)["accepted"]
  candidate = reference.copy()
  candidate[:2] = (0.3, -0.2)
  candidate[3:7] = (np.cos(0.3), 0, 0, np.sin(0.3))
  assert validator.check(candidate)["accepted"]
  np.testing.assert_array_equal(model.key_qpos[0, :2], [0, 0])
