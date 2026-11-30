"""Offline command-conditioned execution-risk and tracking baseline components."""

from __future__ import annotations

import bisect
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import Dataset

from mjlab.rl.spatial_softmax import SpatialSoftmaxCNN

EXECUTION_RISK_MODEL_VERSION = 1
EXECUTION_RISK_MODEL_TYPE = "command_conditioned_execution_risk"
PREDICTOR_KEYS = ("camera", "proprioception", "nominal_command", "candidate_command")
INPUT_ABLATIONS = ("full", "no_depth", "no_candidate")


def file_sha256(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as stream:
    for block in iter(lambda: stream.read(1024 * 1024), b""):
      digest.update(block)
  return digest.hexdigest()


class ExecutionRiskDataset(Dataset[dict[str, Tensor]]):
  """Map audited episode files without concatenating a gigabyte of camera data.

  The trainer must also run the full bundle audit before constructing this loader.
  Episode/group boundaries and all data-file identities are retained for reporting.
  """

  def __init__(self, bundle: Path, split: str):
    if split not in {"train", "validation"}:
      raise ValueError("Risk datasets support only train/validation, never test")
    self.split = split
    self.records: list[dict[str, Any]] = []
    self.episodes: list[dict[str, Tensor]] = []
    self.ends: list[int] = []
    self.supervised_indices: list[int] = []
    self.inputs: list[Tensor] = []
    plan = json.loads((bundle / "plan.json").read_text())
    offset = 0
    for job in plan["jobs"]:
      if job["split"] != split:
        continue
      directory = (bundle / job["id"]).resolve()
      manifest = directory / "manifest.json"
      d = json.loads(manifest.read_text())
      if (
        d.get("schema_version") != 1
        or d.get("dataset_type") != "command_conditioned_execution_outcomes"
        or d.get("status") != "complete"
        or d.get("collection_valid") is not True
        or d.get("collection_split") != split
        or d["scenario"]["split"] != split
        or d["scenario"]["id"] != job["scenario"]
        or d.get("usable_for_training") != (split == "train")
        or d.get("usable_for_evaluation") != (split == "validation")
      ):
        raise ValueError(f"Invalid risk schema or split role: {manifest}")
      path = directory / "samples.pt"
      if file_sha256(path) != d["samples_sha256"]:
        raise ValueError(f"Risk sample checksum mismatch: {path}")
      batch = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
      n = d["samples"]
      if batch["camera"].shape[0] != n or batch["proprioception"].shape[0] != n:
        raise ValueError(f"Risk sample count mismatch: {path}")
      eligible = batch["risk_mask"].any(1) | batch["tracking_mask"]
      self.supervised_indices.extend((eligible.nonzero().flatten() + offset).tolist())
      self.inputs.append(torch.cat([batch[k].float() for k in PREDICTOR_KEYS[1:]], -1))
      self.episodes.append(batch)
      self.ends.append(offset + n)
      self.records.append(
        {
          "id": job["id"],
          "split": split,
          "scenario": job["scenario"],
          "reset_seed": job["reset_seed"],
          "candidate_index": job["candidate_index"],
          "directory": str(directory),
          "samples": n,
          "manifest_sha256": file_sha256(manifest),
          "samples_sha256": d["samples_sha256"],
          "start": offset,
          "end": offset + n,
        }
      )
      offset += n
    if not self.records or not self.supervised_indices:
      raise ValueError(f"No supervised risk samples for {split}")
    self.camera_shape = tuple(self.episodes[0]["camera"].shape[1:])
    self.proprio_dim = self.episodes[0]["proprioception"].shape[1]
    if any(
      tuple(b["camera"].shape[1:]) != self.camera_shape
      or b["proprioception"].shape[1] != self.proprio_dim
      for b in self.episodes
    ):
      raise ValueError("Inconsistent risk input layouts")

  def __len__(self):
    return self.ends[-1]

  def __getitem__(self, index):
    if not 0 <= index < len(self):
      raise IndexError(index)
    episode = bisect.bisect_right(self.ends, index)
    local = index - self.records[episode]["start"]
    batch = self.episodes[episode]
    result = {k: batch[k][local].float() for k in PREDICTOR_KEYS}
    result.update(
      {
        k: batch[k][local]
        for k in (
          "risk_labels",
          "risk_mask",
          "tracking_mask",
          "candidate_tracking_mae",
          "nominal_tracking_mae",
        )
      }
    )
    return result

  def normalization_inputs(self):
    if self.split != "train":
      raise ValueError("Normalization must be fitted on train inputs only")
    return torch.cat(self.inputs)[self.supervised_indices]

  def verify_unchanged(self):
    for record in self.records:
      directory = Path(record["directory"])
      if (
        file_sha256(directory / "manifest.json") != record["manifest_sha256"]
        or file_sha256(directory / "samples.pt") != record["samples_sha256"]
      ):
        raise RuntimeError(f"Dataset changed during fitting: {directory}")


class ExecutionRiskModel(nn.Module):
  """A visible-input predictor; it neither executes commands nor reads outcomes."""

  input_mean: Tensor
  input_scale: Tensor

  def __init__(
    self, history_length=7, proprio_dim=96, image_shape=(48, 64), input_ablation="full"
  ):
    super().__init__()
    if input_ablation not in INPUT_ABLATIONS:
      raise ValueError(f"Unknown input ablation: {input_ablation}")
    self.input_ablation = input_ablation
    if history_length < 1 or proprio_dim < 1:
      raise ValueError("History/proprioception dimensions must be positive")
    self.model_config: dict[str, Any] = {
      "history_length": history_length,
      "proprio_dim": proprio_dim,
      "image_shape": list(image_shape),
    }
    if input_ablation != "full":
      self.model_config["input_ablation"] = input_ablation
    self.encoder = SpatialSoftmaxCNN(
      input_dim=tuple(image_shape),
      input_channels=history_length * 2,
      output_channels=[32, 64, 96],
      kernel_size=[5, 3, 3],
      stride=2,
      padding="zeros",
      norm="layer",
      activation="elu",
    )
    width = proprio_dim + 6
    self.register_buffer("input_mean", torch.zeros(width))
    self.register_buffer("input_scale", torch.ones(width))
    self.head = nn.Sequential(
      nn.Linear(self.encoder.output_dim + width, 128),
      nn.ELU(),
      nn.Linear(128, 128),
      nn.ELU(),
      nn.Linear(128, 8),
    )

  @torch.no_grad()
  def fit_normalization(self, train_inputs: Tensor):
    if (
      train_inputs.ndim != 2
      or train_inputs.shape[1:] != self.input_mean.shape
      or not len(train_inputs)
    ):
      raise ValueError("Invalid normalization input shape")
    if not torch.isfinite(train_inputs).all():
      raise ValueError("Nonfinite normalization inputs")
    values = train_inputs.double()
    self.input_mean.copy_(values.mean(0))
    self.input_scale.copy_(values.std(0, unbiased=False).clamp_min(1e-3))

  def forward(
    self,
    camera: Tensor,
    proprioception: Tensor,
    nominal_command: Tensor,
    candidate_command: Tensor,
  ):
    b = camera.shape[0]
    expected = (
      self.model_config["history_length"],
      2,
      *self.model_config["image_shape"],
    )
    if (
      tuple(camera.shape[1:]) != expected
      or proprioception.shape != (b, self.model_config["proprio_dim"])
      or nominal_command.shape != (b, 3)
      or candidate_command.shape != (b, 3)
    ):
      raise ValueError("Invalid execution-risk predictor input shape")
    vector = torch.cat((proprioception, nominal_command, candidate_command), -1)
    vector = (vector - self.input_mean) / self.input_scale
    if self.input_ablation == "no_candidate":
      vector = torch.cat((vector[:, :-3], torch.zeros_like(vector[:, -3:])), -1)
    features = (
      vector.new_zeros((b, self.encoder.output_dim))
      if self.input_ablation == "no_depth"
      else self.encoder(camera.flatten(1, 2))
    )
    output = self.head(torch.cat((features, vector), -1))
    return {
      "risk_logits": output[:, :2],
      "tracking_mae": F.softplus(output[:, 2:]).reshape(b, 2, 3),
    }


def execution_risk_loss(predictions: dict[str, Tensor], batch: dict[str, Tensor]):
  """Unknown risks and incomplete tracking windows contribute no gradient."""
  risk_mask = batch["risk_mask"]
  tracking_mask = batch["tracking_mask"][:, None, None].expand(-1, 2, 3)
  risk = F.binary_cross_entropy_with_logits(
    predictions["risk_logits"],
    batch["risk_labels"].clamp_min(0).float(),
    reduction="none",
  )
  target = torch.stack(
    (batch["candidate_tracking_mae"], batch["nominal_tracking_mae"]), 1
  )
  tracking = F.smooth_l1_loss(predictions["tracking_mae"], target, reduction="none")
  risk_loss = risk.masked_select(risk_mask).sum() / risk_mask.sum().clamp_min(1)
  tracking_loss = tracking.masked_select(
    tracking_mask
  ).sum() / tracking_mask.sum().clamp_min(1)
  return {
    "loss": risk_loss + tracking_loss,
    "risk_bce": risk_loss,
    "tracking_smooth_l1": tracking_loss,
  }


def risk_metrics(predictions: dict[str, Tensor], targets: dict[str, Tensor]):
  """Count actual exposure; threshold 0.5 is diagnostic, never a runtime rule."""
  output: dict[str, Any] = {"samples": len(targets["risk_labels"]), "risk": []}
  for channel in range(2):
    known = targets["risk_mask"][:, channel]
    labels = targets["risk_labels"][known, channel].float()
    logits = predictions["risk_logits"][known, channel]
    probability = logits.sigmoid()
    positive = labels.bool()
    detected = probability >= 0.5
    p, n = int(positive.sum()), int((~positive).sum())
    fn, fp = int((positive & ~detected).sum()), int((~positive & detected).sum())
    output["risk"].append(
      {
        "known": len(labels),
        "positive": p,
        "negative": n,
        "unknown": int((~known).sum()),
        "nll": float(F.binary_cross_entropy_with_logits(logits, labels))
        if len(labels)
        else None,
        "brier": float((probability - labels).square().mean()) if len(labels) else None,
        "misses": fn,
        "false_alarms": fp,
        "miss_rate": fn / p if p else None,
        "false_alarm_rate": fp / n if n else None,
      }
    )
  mask = targets["tracking_mask"]
  truth = torch.stack(
    (targets["candidate_tracking_mae"], targets["nominal_tracking_mae"]), 1
  )
  error = (predictions["tracking_mae"][mask] - truth[mask]).abs()
  output["tracking_complete"] = int(mask.sum())
  output["tracking_prediction_mae_candidate_nominal_vx_vy_wz"] = (
    error.mean(0).tolist() if mask.any() else None
  )
  known = targets["risk_mask"]
  output["risk_nll"] = (
    float(
      F.binary_cross_entropy_with_logits(
        predictions["risk_logits"][known], targets["risk_labels"][known].float()
      )
    )
    if known.any()
    else None
  )
  return output
