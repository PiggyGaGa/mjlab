"""Strict client patch compatibility and the depth-sort invariance it uses."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import viser


def test_installed_client_patch_preserves_draw_and_blocking_sort_paths():
  path = (
    Path(__file__).resolve().parents[1] / "scripts/tools/build_viser_transparency.py"
  )
  spec = importlib.util.spec_from_file_location("viser_sort_patch", path)
  assert spec is not None and spec.loader is not None
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  client = Path(viser.__file__).resolve().parent / "client"
  source = (client / "src/Splatting/GaussianSplats.tsx").read_text()
  patched = module.patch_redundant_splat_sorts(source)
  assert "(blockingSort || sortInputsChanged)" in patched
  assert (
    "prevSortBufferVersionRef.current !== currentBufferVersionRef.current" in patched
  )
  # Geometry, per-frame uniforms and texture updates stay exactly as installed.
  assert (
    patched[patched.index("      if (groupsMovedWrtCam || visibilitiesChanged)") :]
    == (source[source.index("      if (groupsMovedWrtCam || visibilitiesChanged)") :])
  )
  assert (
    patched[: patched.index("  const prevVisiblesRef")]
    == (source[: source.index("  const prevVisiblesRef")])
  )
  with pytest.raises(RuntimeError, match="Unsupported or already patched"):
    module.patch_redundant_splat_sorts(patched)
  with pytest.raises(RuntimeError, match="Unsupported or already patched"):
    module.patch_redundant_splat_sorts("unsupported source")


def test_screen_plane_motion_keeps_depth_keys_but_depth_motion_does_not():
  points = np.random.default_rng(42).normal(size=(1000, 4)).astype(np.float32)
  points[:, 3] = 1
  transform = np.eye(4, dtype=np.float32)
  moved = transform.copy()
  moved[0, 3] = 10
  moved[1, 3] = -5
  assert not np.array_equal(transform[:3], moved[:3])
  np.testing.assert_array_equal(points @ transform[2], points @ moved[2])
  # A changed Z offset is deliberately not reused, even for a single group.
  moved[2, 3] = 0.25
  assert not np.array_equal(transform[2], moved[2])
  assert not np.array_equal(points @ transform[2], points @ moved[2])
