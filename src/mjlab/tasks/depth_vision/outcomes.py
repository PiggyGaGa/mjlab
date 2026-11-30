"""Executed-command outcome targets with explicit right censoring."""

import torch
from torch import Tensor

EXECUTION_OUTCOME_SCHEMA_VERSION = 1


def execution_outcome_targets(
  candidate: Tensor,
  nominal: Tensor,
  measured: Tensor,
  events: Tensor,
  horizon_steps: int,
) -> dict[str, Tensor]:
  """Label one reset-free episode holding a constant candidate body twist.

  Events are (collision, instability) after each action. Predictor inputs belong
  to the state before that action. Unknown risk labels are -1, never safe=0.
  Tracking placeholders must be excluded wherever tracking_mask is false.
  """
  n = measured.shape[0]
  if type(horizon_steps) is not int or horizon_steps < 1:
    raise ValueError("Outcome horizon must be a positive integer")
  if n < 1 or any(t.shape != (n, 3) for t in (candidate, nominal, measured)):
    raise ValueError("Expected nonempty (N,3) command and measured tensors")
  if events.shape != (n, 2) or events.dtype != torch.bool:
    raise ValueError("Events must be boolean (N,2): collision and instability")
  if not all(torch.isfinite(t).all().item() for t in (candidate, nominal, measured)):
    raise ValueError("Outcome commands and motion must be finite")
  if not torch.equal(candidate, candidate[:1].expand_as(candidate)):
    raise ValueError("Outcome episodes must hold one constant candidate command")
  if len({t.device for t in (candidate, nominal, measured, events)}) != 1:
    raise ValueError("Outcome tensors must share a device")
  start = torch.arange(n, device=measured.device)
  end = (start + horizon_steps).clamp_max(n)
  exposure = end - start
  complete = exposure == horizon_steps
  counts = torch.cat(
    (events.new_zeros((1, 2), dtype=torch.long), events.long().cumsum(0))
  )
  positive = counts[end] - counts[start] > 0
  mask = positive | complete[:, None]
  labels = torch.where(mask, positive.to(torch.int8), -1)
  result = {
    "risk_labels": labels,
    "risk_mask": mask,
    "observed_steps": exposure,
    "tracking_mask": complete,
  }
  for name, command in (("candidate", candidate), ("nominal", nominal)):
    error = (measured - command).abs()
    prefix = torch.cat((error.new_zeros((1, 3)), error.cumsum(0)))
    mae = (prefix[end] - prefix[start]) / exposure[:, None]
    result[f"{name}_tracking_mae"] = torch.where(complete[:, None], mae, 0)
  return result
