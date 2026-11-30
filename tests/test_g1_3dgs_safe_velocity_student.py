from __future__ import annotations

import importlib
import json
import shutil
from pathlib import Path

import pytest
import torch

from mjlab.tasks.velocity.config.g1.safe_velocity_student import (
  SafeVelocityStudentLossCfg,
  SafeVelocityVisionDataset,
  SafeVelocityVisionStudent,
  decode_safe_velocity_student,
  safe_velocity_student_loss,
  validate_visual_isolation,
)


def _write_dataset(directory: Path, *, split: str) -> None:
  directory.mkdir()
  chunk = {
    "camera": torch.rand(3, 7, 2, 48, 64, dtype=torch.float16),
    "teacher_labels": torch.tensor(
      [[0.1, 1.0, 0.0, 1.0], [0.5, 1.0, 0.5, 0.0], [1.0, 1.0, 1.0, 0.0]]
    ),
    "nominal_command": torch.tensor([[0.5, 0.0, 0.0]]).repeat(3, 1),
  }
  torch.save(chunk, directory / "chunk_000000.pt")
  manifest = {
    "schema_version": 2,
    "samples": 3,
    "chunks": [{"file": "chunk_000000.pt", "samples": 3}],
    "scenario": {"id": "fixture", "split": split},
  }
  (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_student_model_outputs_normalized_teacher_shape() -> None:
  model = SafeVelocityVisionStudent()
  logits = model(torch.rand(2, 7, 2, 48, 64), torch.rand(2, 3))
  predictions = decode_safe_velocity_student(logits)

  assert logits.shape == (2, 4)
  assert torch.all((predictions >= 0.0) & (predictions <= 1.0))
  assert torch.equal(predictions[:, 3] >= 0.5, predictions[:, 2] <= 0.1)


def test_student_loss_penalizes_unsafe_alpha_overestimate() -> None:
  cfg = SafeVelocityStudentLossCfg(
    clearance_weight=0.0,
    validity_weight=0.0,
    stop_weight=0.0,
    unsafe_alpha_weight=4.0,
  )
  teacher = torch.tensor([[0.5, 1.0, 0.5, 0.0]])
  unsafe = torch.tensor([[0.0, 0.0, torch.logit(torch.tensor(0.7)), 0.0]])
  conservative = torch.tensor([[0.0, 0.0, torch.logit(torch.tensor(0.3)), 0.0]])

  unsafe_loss = safe_velocity_student_loss(unsafe, teacher, cfg)["loss"]
  conservative_loss = safe_velocity_student_loss(conservative, teacher, cfg)["loss"]

  assert unsafe_loss > conservative_loss * 3.9


def test_vision_dataset_loads_chunks_and_enforces_split(tmp_path: Path) -> None:
  dataset_path = tmp_path / "train"
  _write_dataset(dataset_path, split="train")

  dataset = SafeVelocityVisionDataset(
    [dataset_path], allowed_splits=frozenset({"train"})
  )

  assert len(dataset) == 3
  assert dataset.stop_positive_count == 1
  assert dataset.sources == [("fixture", 0, 3)]
  assert dataset[0]["camera"].dtype == torch.float32
  with pytest.raises(ValueError, match="expected validation"):
    SafeVelocityVisionDataset([dataset_path], allowed_splits=frozenset({"validation"}))


def _isolated_protocol() -> dict:
  return {
    "sources": ["3dgs", "visible_mesh"],
    "camera_geom_groups": [1, 2],
    "teacher_geom_groups": [1, 3],
    "teacher_query": "direct_collision_rays",
    "collision_only_in_camera": False,
  }


@pytest.mark.parametrize(
  "field,value",
  [
    ("camera_geom_groups", [1, 2, 3]),
    ("camera_geom_groups", [True, 2]),
    ("teacher_query", "shared_render_bvh"),
    ("collision_only_in_camera", True),
    ("collision_only_in_camera", None),
    ("sources", ["3dgs", "collision_only"]),
  ],
)
def test_isolated_protocol_rejects_unverified_or_collision_assisted_inputs(
  field, value
):
  visual = _isolated_protocol()
  visual[field] = value
  with pytest.raises(ValueError):
    validate_visual_isolation({"visual_input": visual})


def test_strict_dataset_requires_declaration_and_finite_binary_labels(tmp_path):
  directory = tmp_path / "train"
  _write_dataset(directory, split="train")
  with pytest.raises(ValueError, match="unknown"):
    SafeVelocityVisionDataset([directory], require_visual_isolation=True)
  path = directory / "manifest.json"
  manifest = json.loads(path.read_text())
  manifest["visual_input"] = _isolated_protocol()
  path.write_text(json.dumps(manifest))
  assert len(SafeVelocityVisionDataset([directory], require_visual_isolation=True)) == 3
  chunk_path = directory / "chunk_000000.pt"
  chunk = torch.load(chunk_path, weights_only=True)
  chunk["teacher_labels"][0, 3] = 0.25
  torch.save(chunk, chunk_path)
  with pytest.raises(ValueError, match="binary"):
    SafeVelocityVisionDataset([directory], require_visual_isolation=True)
  # Explicit legacy loading remains available for historical reproduction.
  assert len(SafeVelocityVisionDataset([directory])) == 3
  chunk["teacher_labels"][0, 3] = 1
  chunk["camera"][0, 0, 0, 0, 0] = float("nan")
  torch.save(chunk, chunk_path)
  with pytest.raises(ValueError, match="Nonfinite"):
    SafeVelocityVisionDataset([directory], require_visual_isolation=True)


def test_data_audit_keeps_unknown_and_detects_cross_split_chunk_overlap(
  tmp_path, monkeypatch
):
  monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/tools"))
  audit = importlib.import_module("audit_safe_velocity_data").audit
  directories = []
  for split, scenario in (
    ("train", "both_open"),
    ("validation", "right_open"),
    ("test", "dead_end"),
  ):
    directory = tmp_path / split
    _write_dataset(directory, split=split)
    path = directory / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["scenario"]["id"] = scenario
    path.write_text(json.dumps(manifest))
    directories.append(directory)
  unknown = audit(directories, verify_chunks=True)
  assert unknown["unknown_isolation_count"] == 3
  assert unknown["isolated_candidates"] == 0
  for directory in directories:
    path = directory / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["visual_input"] = _isolated_protocol()
    path.write_text(json.dumps(manifest))
  verified = audit(directories, verify_chunks=True)
  assert verified["isolated_candidates"] == 3
  assert verified["coverage_ready_for_baseline_training"]
  shutil.copyfile(
    directories[0] / "chunk_000000.pt", directories[1] / "chunk_000000.pt"
  )
  duplicate = audit(directories, verify_chunks=True)
  assert duplicate["cross_split_identical_chunk_hashes"]
  assert not duplicate["coverage_ready_for_baseline_training"]
