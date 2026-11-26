"""Optional batched pose readback for the Gaussian viewer boundary."""

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch


def readback_arrays(
  arrays: Mapping[str, Any], *, batch_cuda: bool = False
) -> dict[str, np.ndarray]:
  """Copy tensor-like arrays without changing precision, shape or frame cadence.

  TorchArray proxies expose the same methods as tensors. Batch only compatible
  CUDA inputs; other inputs retain the original per-array path. The blocking CPU
  copy finishes before NumPy views are exposed. Allocate a fresh packed buffer per
  call because mjviser retains these arrays for GUI refreshes between frames.
  """
  values = list(arrays.values())
  if (
    not batch_cuda
    or len(values) < 2
    or values[0].device.type != "cuda"
    or any(
      value.device != values[0].device or value.dtype != values[0].dtype
      for value in values
    )
  ):
    return {name: value.cpu().numpy() for name, value in arrays.items()}

  packed = torch.cat([value.reshape(-1) for value in values]).cpu().numpy()
  result = {}
  offset = 0
  for name, value in arrays.items():
    end = offset + value.numel()
    result[name] = packed[offset:end].reshape(value.shape)
    offset = end
  return result
