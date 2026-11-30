"""Retrained ablations remove input information and preserve default checkpoints."""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from mjlab.tasks.depth_vision.risk import ExecutionRiskModel


@pytest.mark.parametrize(
  "ablation,removed", [("no_depth", "camera"), ("no_candidate", "candidate_command")]
)
def test_removed_input_cannot_change_outputs_or_receive_gradient(ablation, removed):
  torch.manual_seed(7)
  model = ExecutionRiskModel(2, 4, (16, 16), input_ablation=ablation)
  model.fit_normalization(torch.randn(20, 10) * 3 + 5)
  inputs = {
    "camera": torch.rand(2, 2, 2, 16, 16, requires_grad=True),
    "proprioception": torch.rand(2, 4, requires_grad=True),
    "nominal_command": torch.rand(2, 3, requires_grad=True),
    "candidate_command": torch.rand(2, 3, requires_grad=True),
  }
  result = model(**inputs)
  perturbed = {**inputs, removed: inputs[removed] * 100 + 42}
  for key, expected in result.items():
    torch.testing.assert_close(model(**perturbed)[key], expected, atol=0, rtol=0)
  result["risk_logits"].sum().backward()
  gradient = inputs[removed].grad
  assert gradient is None or gradient.eq(0).all()
  assert inputs["proprioception"].grad is not None
  if ablation == "no_depth":
    assert all(p.grad is None for p in model.encoder.parameters())


def test_variants_have_identical_initialized_parameters_and_legacy_default_layout():
  states = []
  for ablation in ("full", "no_depth", "no_candidate"):
    torch.manual_seed(0)
    model = ExecutionRiskModel(2, 4, (16, 16), input_ablation=ablation)
    if ablation == "full":
      assert model.model_config == {
        "history_length": 2,
        "proprio_dim": 4,
        "image_shape": [16, 16],
      }
    states.append(model.state_dict())
  assert all(set(state) == set(states[0]) for state in states)
  assert all(
    torch.equal(value, states[0][key])
    for state in states
    for key, value in state.items()
  )
  with pytest.raises(ValueError, match="Unknown input ablation"):
    ExecutionRiskModel(input_ablation="typo")


@pytest.fixture
def matrix(monkeypatch):
  monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/benchmarks"))
  return importlib.import_module("run_execution_risk_ablations")


@pytest.mark.parametrize("dry", [True, False])
def test_matrix_freezes_plan_preflights_and_runs_only_requested_training(
  matrix, tmp_path, monkeypatch, dry
):
  bundle = tmp_path / "bundle"
  bundle.mkdir()
  for name in ("plan.json", "audit.json"):
    (bundle / name).write_text("{}")
  output = tmp_path / "matrix"
  calls = []

  def fake_run(command, **kwargs):
    assert (output / "plan.json").is_file()
    calls.append(command)
    return SimpleNamespace(returncode=0)

  monkeypatch.setattr(matrix.subprocess, "run", fake_run)
  monkeypatch.setattr(matrix, "summarize", lambda path: [])
  argv = ["matrix", "--bundle", str(bundle), "--output-dir", str(output)]
  if dry:
    argv.append("--dry-run")
  monkeypatch.setattr("sys.argv", argv)
  matrix.main()
  assert "--preflight-only" in calls[0]
  assert calls[0][calls[0].index("--device") + 1] == "cpu"
  assert len(calls) == (1 if dry else 4)
  if not dry:
    assert [c[c.index("--input-ablation") + 1] for c in calls[1:]] == [
      "full",
      "no_depth",
      "no_candidate",
    ]
  plan = json.loads((output / "plan.json").read_text())
  assert plan["recipe"]["seed"] == 0 and plan["recipe"]["epochs"] == 30
  assert all(c[:4] == ["uv", "run", "--no-sync", "python"] for c in calls)
  (bundle / "audit.json").write_text("changed")
  with pytest.raises(ValueError, match="Frozen"):
    matrix.verify_frozen(plan)


def test_matrix_preflight_error_blocks_all_training(matrix, tmp_path, monkeypatch):
  bundle = tmp_path / "bundle"
  bundle.mkdir()
  for name in ("plan.json", "audit.json"):
    (bundle / name).write_text("{}")
  calls = []

  def fake_run(command, **kwargs):
    calls.append(command)
    return SimpleNamespace(returncode=1)

  monkeypatch.setattr(matrix.subprocess, "run", fake_run)
  monkeypatch.setattr(
    "sys.argv",
    ["matrix", "--bundle", str(bundle), "--output-dir", str(tmp_path / "out")],
  )
  with pytest.raises(RuntimeError, match="preflight failed"):
    matrix.main()
  assert len(calls) == 1


def test_matrix_preserves_failed_run_and_continues_independent_variants(
  matrix, tmp_path, monkeypatch
):
  bundle = tmp_path / "bundle"
  bundle.mkdir()
  for name in ("plan.json", "audit.json"):
    (bundle / name).write_text("{}")
  calls = []

  def fake_run(command, **kwargs):
    calls.append(command)
    return SimpleNamespace(returncode=7 if len(calls) == 2 else 0)

  monkeypatch.setattr(matrix.subprocess, "run", fake_run)
  output = tmp_path / "out"
  monkeypatch.setattr(
    "sys.argv", ["matrix", "--bundle", str(bundle), "--output-dir", str(output)]
  )
  with pytest.raises(RuntimeError, match="Failed variants"):
    matrix.main()
  assert len(calls) == 4
  assert (output / "full.log").exists()
  assert not (output / "comparison.json").exists()


@pytest.fixture
def completed_matrix(matrix, tmp_path, monkeypatch):
  bundle = tmp_path / "bundle"
  bundle.mkdir()
  for name in ("plan.json", "audit.json"):
    (bundle / name).write_text("{}")
  monkeypatch.setattr(
    matrix, "audit_bundle", lambda *a, **k: {"baseline_data_ready": True}
  )
  targets = {
    "risk_labels": torch.tensor([[1, 0], [0, 1]], dtype=torch.int8),
    "risk_mask": torch.ones(2, 2, dtype=torch.bool),
    "tracking_mask": torch.ones(2, dtype=torch.bool),
    "candidate_tracking_mae": torch.zeros(2, 3),
    "nominal_tracking_mae": torch.zeros(2, 3),
  }
  records = [{"id": "validation", "start": 0, "end": 2}]
  monkeypatch.setattr(
    matrix,
    "ExecutionRiskDataset",
    lambda *a: SimpleNamespace(records=records, episodes=[targets]),
  )
  output = tmp_path / "matrix"
  output.mkdir()
  plan = matrix.build_plan(bundle, "cpu")
  (output / "plan.json").write_text(json.dumps(plan))
  predicted = {"risk_logits": torch.zeros(2, 2), "tracking_mae": torch.zeros(2, 2, 3)}
  metrics = matrix.risk_metrics(predicted, targets)
  for variant in plan["variants"]:
    run = output / variant
    run.mkdir()
    model = ExecutionRiskModel(2, 4, (16, 16), input_ablation=variant)
    sources = {}
    for name, path in {
      "trainer": matrix.TRAINER,
      "model": Path(matrix.inspect.getfile(ExecutionRiskModel)),
      "audit": Path(matrix.inspect.getfile(matrix.audit_bundle)),
    }.items():
      (run / f"{name}-source.py").write_bytes(path.read_bytes())
      sources[name] = matrix.file_sha256(path)
    config = {
      **matrix.RECIPE,
      "input_ablation": variant,
      "bundle": plan["bundle"],
      "plan_sha256": plan["plan_sha256"],
      "submitted_audit_sha256": plan["audit_sha256"],
      "source_sha256": sources,
      "selection": plan["selection"],
      "diagnostic_threshold": 0.5,
      "model_config": model.model_config,
      "records": {"validation": records},
    }
    (run / "config.json").write_text(json.dumps(config))
    (run / "status.json").write_text(
      json.dumps({"status": "complete", "completed_epochs": 30})
    )
    (run / "metrics.json").write_text(
      json.dumps([{"epoch": n, "validation": metrics} for n in range(1, 31)])
    )
    torch.save(
      {
        "epoch": 1,
        "model_config": model.model_config,
        "training_config": config,
        "model": model.state_dict(),
        "validation": metrics,
      },
      run / "best.pt",
    )
    torch.save(
      {
        "epoch": 1,
        "records": records,
        "targets": targets,
        "predictions": predicted,
        "metrics": metrics,
      },
      run / "validation-best.pt",
    )
  return output


def test_comparison_uses_frozen_selection_and_identical_real_targets(
  matrix, completed_matrix
):
  rows = matrix.summarize(completed_matrix)
  assert [row["variant"] for row in rows] == ["full", "no_depth", "no_candidate"]
  assert all(row["selected_epoch"] == 1 for row in rows)
  assert (completed_matrix / "comparison.csv").exists()
  path = completed_matrix / "no_candidate/validation-best.pt"
  payload = torch.load(path, weights_only=True)
  payload["targets"]["risk_labels"][0, 0] = 0
  torch.save(payload, path)
  with pytest.raises(AssertionError):
    matrix.summarize(completed_matrix)
