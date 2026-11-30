"""Masked execution-risk learning does not reinterpret unknown or held-out data."""

import importlib
import json
from pathlib import Path

import pytest
import torch

from mjlab.tasks.velocity.config.g1.safe_velocity_outcomes import (
  execution_outcome_targets,
)
from mjlab.tasks.velocity.config.g1.safe_velocity_risk import (
  ExecutionRiskDataset,
  ExecutionRiskModel,
  execution_risk_loss,
  file_sha256,
  risk_metrics,
)


@pytest.fixture
def bundle(tmp_path):
  jobs = []
  for split, scenario, value in [
    ("train", "free", 1.0),
    ("validation", "right_open", 1000.0),
  ]:
    job = {
      "id": split,
      "scenario": scenario,
      "split": split,
      "reset_seed": 0 if split == "train" else 100,
      "candidate_index": 0,
    }
    jobs.append(job)
    directory = tmp_path / split
    directory.mkdir()
    candidate = torch.tensor([[0.4, 0, 0]]).repeat(4, 1)
    nominal = torch.tensor([[0.5, 0, 0]]).repeat(4, 1)
    measured = torch.zeros(4, 3)
    events = torch.zeros(4, 2, dtype=torch.bool)
    events[-1] = True
    camera = torch.rand(4, 2, 2, 16, 16, dtype=torch.float16)
    camera[:, :, 1] = 1
    batch = {
      "camera": camera,
      "proprioception": torch.full((4, 4), value),
      "candidate_command": candidate,
      "nominal_command": nominal,
      **execution_outcome_targets(candidate, nominal, measured, events, 2),
    }
    torch.save(batch, directory / "samples.pt")
    d = {
      "schema_version": 1,
      "dataset_type": "command_conditioned_execution_outcomes",
      "status": "complete",
      "collection_valid": True,
      "collection_split": split,
      "scenario": {"id": scenario, "split": split},
      "usable_for_training": split == "train",
      "usable_for_evaluation": split == "validation",
      "samples": 4,
      "samples_sha256": file_sha256(directory / "samples.pt"),
    }
    (directory / "manifest.json").write_text(json.dumps(d))
  (tmp_path / "plan.json").write_text(json.dumps({"jobs": jobs}))
  (tmp_path / "audit.json").write_text(json.dumps({"baseline_data_ready": True}))
  return tmp_path


def test_train_only_normalization_and_checkpoint_roundtrip(bundle, tmp_path):
  train = ExecutionRiskDataset(bundle, "train")
  val = ExecutionRiskDataset(bundle, "validation")
  model = ExecutionRiskModel(history_length=2, proprio_dim=4, image_shape=(16, 16))
  model.fit_normalization(train.normalization_inputs())
  assert model.input_mean[:4].tolist() == [1.0] * 4
  with pytest.raises(ValueError, match="train inputs only"):
    val.normalization_inputs()
  inputs = {
    k: train[0][k][None]
    for k in ("camera", "proprioception", "nominal_command", "candidate_command")
  }
  result = model(**inputs)
  assert result["risk_logits"].shape == (1, 2) and result["tracking_mae"].shape == (
    1,
    2,
    3,
  )
  assert (result["tracking_mae"] >= 0).all()
  path = tmp_path / "state.pt"
  torch.save(model.state_dict(), path)
  restored = ExecutionRiskModel(history_length=2, proprio_dim=4, image_shape=(16, 16))
  restored.load_state_dict(torch.load(path, weights_only=True), strict=True)
  for key, prediction in result.items():
    torch.testing.assert_close(restored(**inputs)[key], prediction)


def test_unknown_and_incomplete_targets_have_zero_gradient():
  predictions = {
    "risk_logits": torch.zeros(2, 2, requires_grad=True),
    "tracking_mae": torch.zeros(2, 2, 3, requires_grad=True),
  }
  batch = {
    "risk_labels": torch.tensor([[1, 0], [-1, -1]]),
    "risk_mask": torch.tensor([[True, True], [False, False]]),
    "tracking_mask": torch.tensor([True, False]),
    "candidate_tracking_mae": torch.tensor([[0.2, 0, 0], [999.0, 999.0, 999.0]]),
    "nominal_tracking_mae": torch.tensor([[0.5, 0, 0], [999.0, 999.0, 999.0]]),
  }
  losses = execution_risk_loss(predictions, batch)
  losses["loss"].backward()
  risk_grad = predictions["risk_logits"].grad
  tracking_grad = predictions["tracking_mae"].grad
  assert risk_grad is not None and tracking_grad is not None
  assert risk_grad[1].eq(0).all()
  assert tracking_grad[1].eq(0).all()
  assert risk_grad[0].abs().sum() > 0
  batch["risk_mask"].zero_()
  batch["tracking_mask"].zero_()
  assert execution_risk_loss(predictions, batch)["loss"].item() == 0


def test_metrics_count_unknown_without_fabricated_rates():
  pred = {
    "risk_logits": torch.tensor([[10.0, -10.0], [-10.0, 10.0]]),
    "tracking_mae": torch.zeros(2, 2, 3),
  }
  targets = {
    "risk_labels": torch.tensor([[1, 0], [-1, -1]]),
    "risk_mask": torch.tensor([[True, True], [False, False]]),
    "tracking_mask": torch.zeros(2, dtype=torch.bool),
    "candidate_tracking_mae": torch.zeros(2, 3),
    "nominal_tracking_mae": torch.zeros(2, 3),
  }
  metrics = risk_metrics(pred, targets)
  assert metrics["risk"][0]["known"] == 1 and metrics["risk"][0]["unknown"] == 1
  assert (
    metrics["risk"][0]["misses"] == 0 and metrics["risk"][0]["false_alarm_rate"] is None
  )
  assert metrics["risk"][1]["miss_rate"] is None
  assert metrics["tracking_prediction_mae_candidate_nominal_vx_vy_wz"] is None


def test_reader_rejects_test_and_mutated_role_or_samples(bundle):
  with pytest.raises(ValueError, match="never test"):
    ExecutionRiskDataset(bundle, "test")
  path = bundle / "validation/manifest.json"
  d = json.loads(path.read_text())
  d["usable_for_training"] = True
  path.write_text(json.dumps(d))
  with pytest.raises(ValueError, match="split role"):
    ExecutionRiskDataset(bundle, "validation")
  train = bundle / "train/samples.pt"
  train.write_bytes(b"changed")
  with pytest.raises(ValueError, match="checksum"):
    ExecutionRiskDataset(bundle, "train")


@pytest.fixture
def trainer(monkeypatch):
  monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/benchmarks"))
  return importlib.import_module("train_execution_risk")


def test_preflight_failure_blocks_model_construction(
  trainer, bundle, tmp_path, monkeypatch
):
  output = tmp_path / "output"
  output.mkdir()
  monkeypatch.setattr(
    trainer, "audit_bundle", lambda *a, **kw: {"baseline_data_ready": False}
  )
  with pytest.raises(ValueError, match="fresh integrity"):
    trainer.prepare_data(bundle, output)
  assert not (output / "best.pt").exists()


@pytest.mark.parametrize("preflight", [True, False])
@pytest.mark.parametrize("ablation", ["full", "no_depth", "no_candidate"])
def test_cpu_cli_preflight_and_synthetic_training_save_provenance(
  trainer, bundle, tmp_path, monkeypatch, preflight, ablation
):
  calls = []

  def audit(path, write_results=True):
    calls.append((path, write_results))
    return {"baseline_data_ready": True, "totals": {"fixture": True}}

  monkeypatch.setattr(trainer, "audit_bundle", audit)
  if preflight:

    def forbidden(*args, **kwargs):
      pytest.fail("Preflight created a model or optimizer")

    monkeypatch.setattr(trainer, "ExecutionRiskModel", forbidden)
    monkeypatch.setattr(trainer, "AdamW", forbidden)
  output = tmp_path / "trained"
  argv = [
    "train",
    "--bundle",
    str(bundle),
    "--output-dir",
    str(output),
    "--device",
    "cpu",
    "--epochs",
    "1",
    "--batch-size",
    "2",
    "--input-ablation",
    ablation,
  ]
  if preflight:
    argv.append("--preflight-only")
  monkeypatch.setattr("sys.argv", argv)
  # inspect.getfile remains valid for the fixture auditor function above.
  trainer.main()
  assert calls == [(bundle, False)]
  config = json.loads((output / "config.json").read_text())
  assert config["input_ablation"] == ablation
  status = json.loads((output / "status.json").read_text())
  assert set(config["records"]) == {"train", "validation"} and config["seed"] == 0
  if preflight:
    assert (
      status["status"] == "preflight_complete" and not status["formal_training_started"]
    )
    assert not (output / "best.pt").exists()
  else:
    assert status["status"] == "complete" and status["formal_training_started"]
    checkpoint = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
    model = ExecutionRiskModel(**checkpoint["model_config"])
    assert model.input_ablation == ablation
    model.load_state_dict(checkpoint["model"], strict=True)
    assert model.input_mean[:4].tolist() == [1.0] * 4
    assert checkpoint["selection_metric"] == "validation_masked_risk_nll"
    assert (output / "last.pt").exists() and (output / "validation-best.pt").exists()
    metrics = torch.load(output / "validation-best.pt", weights_only=True)
    assert set(metrics["episodes"]) == {"validation"}
