"""Readback preserves bits, optional fields and cached-frame lifetimes."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from mjlab.viewer.viser import scene as scene_module
from mjlab.viewer.viser.readback import readback_arrays
from mjlab.viewer.viser.scene import MjlabViserScene


class _CudaInput:
  """Exercise packing on CPU while failing if a per-field transfer is attempted."""

  device = torch.device("cuda:0")

  def __init__(self, value):
    self.value = value
    self.dtype = value.dtype
    self.shape = value.shape

  def reshape(self, *shape):
    return self.value.reshape(*shape)

  def numel(self):
    return self.value.numel()

  def cpu(self):
    raise AssertionError("Packed readback must not transfer each field")


def test_packing_preserves_bits_shapes_strides_and_previous_snapshot():
  values = {
    "position": torch.tensor([0.0, -0.0, float("nan"), float("inf")]),
    "matrix": torch.arange(18, dtype=torch.float32).reshape(2, 3, 3).transpose(1, 2),
    "empty": torch.empty((2, 0), dtype=torch.float32),
  }
  inputs = {name: _CudaInput(value) for name, value in values.items()}
  first = readback_arrays(inputs, batch_cuda=True)
  for name, value in values.items():
    assert first[name].shape == tuple(value.shape)
    assert first[name].dtype == np.float32
    assert first[name].tobytes() == value.numpy().tobytes()
  saved = {name: value.copy() for name, value in first.items()}
  for value in values.values():
    value.fill_(17)
  second = readback_arrays(inputs, batch_cuda=True)
  assert not np.shares_memory(first["position"], second["position"])
  for name in saved:
    assert first[name].tobytes() == saved[name].tobytes()
    assert np.all(second[name] == 17)


@pytest.mark.parametrize("batch", [False, True])
def test_cpu_and_mixed_dtype_fallback_preserve_original_conversion(batch):
  fields = {"float": torch.tensor([1.5]), "int": torch.tensor([3], dtype=torch.int32)}
  result = readback_arrays(fields, batch_cuda=batch)
  assert result["int"].dtype == np.int32
  assert result["float"].dtype == np.float32
  assert readback_arrays({}, batch_cuda=batch) == {}
  assert result["float"].ctypes.data == fields["float"].data_ptr()


def test_mixed_cuda_dtypes_do_not_cast_or_pack(monkeypatch):
  fields = {
    "float": torch.tensor([1.5]),
    "int": torch.tensor([3], dtype=torch.int32),
  }
  inputs = {
    name: SimpleNamespace(
      device=torch.device("cuda:0"),
      dtype=value.dtype,
      cpu=MagicMock(return_value=value),
    )
    for name, value in fields.items()
  }
  cat = MagicMock(side_effect=AssertionError("Mixed types must not be packed"))
  monkeypatch.setattr(torch, "cat", cat)
  result = readback_arrays(inputs, batch_cuda=True)
  cat.assert_not_called()
  for name, value in fields.items():
    assert result[name].dtype == value.numpy().dtype
    inputs[name].cpu.assert_called_once_with()


@pytest.mark.parametrize("decor", [False, True])
def test_scene_copies_all_required_fields_and_no_unrequested_decor(decor, monkeypatch):
  scene = MagicMock(spec=MjlabViserScene)
  scene.timing_session = None
  scene.mj_model = SimpleNamespace(nmocap=1, nu=1)
  scene._gaussian_splat_data = object()
  scene.batch_gpu_readback = True
  scene._any_decor_visible = MagicMock(return_value=decor)
  scene.update_from_arrays = MagicMock()
  fields = {
    "xpos": torch.zeros((2, 3, 3)),
    "xmat": torch.eye(3).expand(2, 3, 3, 3),
    "mocap_pos": torch.ones((2, 1, 3)),
    "mocap_quat": torch.ones((2, 1, 4)),
  }
  if decor:
    fields.update(
      qpos=torch.ones((2, 4)), qvel=torch.ones((2, 3)), ctrl=torch.ones((2, 1))
    )
  readback = MagicMock(wraps=readback_arrays)
  monkeypatch.setattr(scene_module, "readback_arrays", readback)
  MjlabViserScene.update(scene, SimpleNamespace(**fields), env_idx=1)
  assert readback.call_args.kwargs["batch_cuda"] == decor
  kwargs = dict(scene.update_from_arrays.call_args.kwargs)
  assert kwargs.pop("env_idx") == 1
  expected = {
    "body_xpos" if k == "xpos" else "body_xmat" if k == "xmat" else k: v
    for k, v in fields.items()
  }
  assert kwargs.keys() == expected.keys()
  for name, value in expected.items():
    np.testing.assert_array_equal(kwargs[name], value.numpy())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA readback")
def test_cuda_readback_matches_direct_and_retains_old_snapshot():
  arrays = {
    "xpos": torch.randn((4, 40, 3), device="cuda"),
    "xmat": torch.randn((4, 40, 3, 3), device="cuda").transpose(-1, -2),
  }
  direct = readback_arrays(arrays)
  packed = readback_arrays(arrays, batch_cuda=True)
  for name in arrays:
    assert direct[name].tobytes() == packed[name].tobytes()
  for value in arrays.values():
    value.fill_(99)
  newer = readback_arrays(arrays, batch_cuda=True)
  for name in arrays:
    assert direct[name].tobytes() == packed[name].tobytes()
    assert np.all(newer[name] == 99)
