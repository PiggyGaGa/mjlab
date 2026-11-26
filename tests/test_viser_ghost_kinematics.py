"""Reference ghosts require body kinematics, with no contact/dynamics pass."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import mujoco
import numpy as np
import viser.transforms as vtf

from mjlab.viewer.viser.scene import MjlabViserScene


def test_ghost_poses_match_full_forward_for_multiple_poses_and_mocap(monkeypatch):
  model = mujoco.MjModel.from_xml_string("""
  <mujoco><worldbody>
    <geom type="plane" size="3 3 .1"/>
    <body pos="0 0 1"><freejoint/><geom size=".1" rgba=".2 .4 .8 1"/>
      <body pos=".2 0 0"><joint type="hinge" axis="0 1 0"/>
        <geom type="capsule" size=".04 .2"/>
        <body pos="0 0 .2"><geom size=".03"/></body>
      </body>
    </body>
    <body mocap="true" pos="1 0 1"><geom size=".1"/>
      <body pos=".1 0 0"><geom size=".05"/></body>
    </body>
  </worldbody></mujoco>
  """)
  server = MagicMock()
  scene = MjlabViserScene(server, model, num_envs=1)
  scene.debug_visualization_enabled = True
  offset = np.array([0.3, -0.2, 0.1])
  scene._scene_offset = offset
  poses = []
  reference = []
  for angle in (0.4, -0.7):
    data = mujoco.MjData(model)
    data.qpos[3:7] = [np.cos(angle / 2), 0, 0, np.sin(angle / 2)]
    data.qpos[-1] = angle
    data.mocap_pos[0] = [1.0, angle, 2.0]
    data.mocap_quat[0] = [np.cos(angle / 2), 0, np.sin(angle / 2), 0]
    mujoco.mj_forward(model, data)
    reference.append((data.xpos.copy(), data.xmat.reshape(-1, 3, 3).copy()))
    poses.append(data.qpos.copy())
    scene.add_ghost_mesh(data.qpos, model, data.mocap_pos, data.mocap_quat, alpha=0.35)

  def forbidden_forward(*args):
    raise AssertionError("Ghost drawing must not run contact/dynamics computation")

  monkeypatch.setattr(mujoco, "mj_forward", forbidden_forward)

  # Use ordinary mutable handles to inspect both creation and subsequent updates.
  def create(name, vertices, faces, **kwargs):
    return SimpleNamespace(name=name, remove=MagicMock(), visible=True, **kwargs)

  server.scene.add_batched_meshes_simple.side_effect = create
  scene._sync_ghosts()
  assert len(scene._ghost_handles) == 4
  for (_, body), handle in scene._ghost_handles.items():
    np.testing.assert_allclose(
      handle.batched_positions, [p[body] + offset for p, _ in reference], atol=1e-7
    )
    np.testing.assert_allclose(
      vtf.SO3(handle.batched_wxyzs).as_matrix(),
      [r[body] for _, r in reference],
      atol=2e-7,
    )
    assert handle.opacity == 0.35
    assert len(handle.batched_colors) == 2
  original_handles = dict(scene._ghost_handles)
  scene._scene_offset = -offset
  scene._sync_ghosts()
  for key, handle in scene._ghost_handles.items():
    assert handle is original_handles[key]
    body = key[1]
    np.testing.assert_allclose(
      handle.batched_positions, [p[body] - offset for p, _ in reference], atol=1e-7
    )
  for expected, queued in zip(poses, scene._queued_ghosts, strict=True):
    np.testing.assert_array_equal(queued[0], expected)
  scene.clear()
  scene._sync_ghosts()
  assert all(not h.visible for h in scene._ghost_handles.values())
