"""Train-only missing-history augmentation preserves clean inference inputs."""

import importlib
import json
from pathlib import Path

import pytest
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

from mjlab.tasks.velocity.config.g1.safe_velocity_student import (
  SafeVelocityStudentLossCfg,
  SafeVelocityVisionDataset,
  SafeVelocityVisionStudent,
  augment_recent_frame_dropout,
)


def test_disabled_dropout_preserves_identity_and_rng():
  camera = torch.ones(2, 1, 2, 3, 4)
  state = torch.random.get_rng_state().clone()
  assert augment_recent_frame_dropout(camera) is camera
  assert torch.equal(state, torch.random.get_rng_state())


def test_dropout_only_masks_recent_suffix_and_keeps_older_evidence():
  camera = torch.full((32, 7, 2, 3, 4), 0.25)
  camera[:, :, 1] = 1
  camera[0, :-2, 1] = 0
  original = camera.clone()
  with torch.random.fork_rng(devices=[]):
    torch.manual_seed(42)
    augmented = augment_recent_frame_dropout(camera, 1.0)
  assert torch.equal(camera, original)
  assert torch.equal(augmented[:, :-2], original[:, :-2])
  assert torch.equal(augmented[0], original[0])
  missing = augmented[1:, :, 1].sum(dim=(-1, -2)) == 0
  assert missing[:, -1].all()
  assert set(missing.sum(dim=1).tolist()) == {1, 2}
  assert (augmented[1:, :, 0][missing] == 1).all()
  assert torch.equal(augmented[1:][~missing], original[1:][~missing])


@pytest.mark.parametrize("probability", [-0.1, 1.1, float("nan"), float("inf")])
def test_dropout_rejects_invalid_probability(probability):
  with pytest.raises(ValueError, match="probability"):
    augment_recent_frame_dropout(torch.zeros(1, 7, 2, 3, 4), probability)


def test_active_dropout_requires_older_history():
  with pytest.raises(ValueError, match="T>=3"):
    augment_recent_frame_dropout(torch.ones(1, 2, 2, 3, 4), 0.1)


def test_trainer_augments_only_training_and_records_checkpoint(tmp_path, monkeypatch):
  monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/tools"))
  module = importlib.import_module("train_safe_velocity_student")
  camera = torch.full((7, 2, 48, 64), 0.25)
  camera[:, 1] = 1
  directory = tmp_path / "data"
  directory.mkdir()
  torch.save(
    {
      "camera": camera[None],
      "nominal_command": torch.tensor([[0.5, 0, 0]]),
      "teacher_labels": torch.tensor([[0.1, 1, 0.05, 1]]),
    },
    directory / "chunk.pt",
  )
  (directory / "manifest.json").write_text(
    json.dumps(
      {
        "schema_version": 2,
        "samples": 1,
        "chunks": [{"file": "chunk.pt", "samples": 1}],
        "scenario": {"id": "fixture", "split": "train"},
      }
    )
  )
  loader = DataLoader(SafeVelocityVisionDataset([directory]), batch_size=1)
  model = SafeVelocityVisionStudent()
  optimizer = AdamW(model.parameters())
  seen = []
  handle = model.register_forward_pre_hook(
    lambda module, args: seen.append(args[0].detach().clone())
  )
  loss_cfg = SafeVelocityStudentLossCfg()
  module._run_epoch(
    model,
    loader,
    loss_cfg,
    torch.device("cpu"),
    optimizer,
    recent_frame_dropout_prob=1.0,
  )
  assert (seen[-1][:, -1, 1] == 0).all()
  module._run_epoch(
    model,
    loader,
    loss_cfg,
    torch.device("cpu"),
    optimizer=None,
    recent_frame_dropout_prob=1.0,
  )
  assert torch.equal(seen[-1][0], camera)
  assert (camera[-1, 1] == 1).all()
  handle.remove()
  path = tmp_path / "model.pt"
  module._save_checkpoint(
    path,
    model=model,
    optimizer=optimizer,
    epoch=1,
    loss_cfg=loss_cfg,
    history_length=7,
    datasets={"train": [], "validation": [], "test": []},
    recent_frame_dropout_prob=0.1,
  )
  checkpoint = torch.load(path, map_location="cpu", weights_only=True)
  assert checkpoint["training_augmentation"]["recent_frame_dropout_prob"] == 0.1
  assert checkpoint["model_version"] == 2
  restored = SafeVelocityVisionStudent()
  restored.load_state_dict(checkpoint["model"], strict=True)
