"""Joint checks cannot accept no-contact stalling or command-authoritative risk."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from mjlab.tasks.depth_vision.joint_evaluation import (
  PassiveRiskMonitor,
  joint_checks,
  joint_matrix_verdict,
)


def _report(displacement=1.0, alpha=1.0):
  return {
    "requested_steps": 2,
    "stop_reason": "horizon",
    "termination_flags": {},
    "trace": [
      {"measured": [0.5, 0, 0], "executed": [0.5, 0, 0], "obstacle_contact": False}
      for _ in range(2)
    ],
    "metrics": {"net_planar_displacement_m": displacement, "mean_alpha": alpha},
  }


def test_joint_verdict_requires_tracking_progress_health_and_complete_exposure():
  reports = {
    (scene, mode): _report()
    for scene in ("free", "left_open", "both_open", "right_open")
    for mode in ("nominal", "student")
  }
  assert joint_matrix_verdict(reports)["joint_acceptance_passed"]
  reports["free", "student"]["metrics"]["net_planar_displacement_m"] = 0
  assert not joint_matrix_verdict(reports)["joint_acceptance_passed"]
  reports["free", "student"] = _report()
  for row in reports["left_open", "student"]["trace"]:
    row["measured"] = [0, 0, 0]
  assert not joint_matrix_verdict(reports)["joint_acceptance_passed"]
  reports["left_open", "student"] = _report()
  reports["both_open", "student"]["trace"][-1]["obstacle_contact"] = True
  assert not joint_matrix_verdict(reports)["joint_acceptance_passed"]
  early = _report()
  early["stop_reason"] = "outside_allowed_region"
  assert not joint_checks(early)["complete"]
  unhealthy = _report()
  unhealthy["termination_flags"] = {"nonfoot_ground_contact": True}
  assert not joint_checks(unhealthy)["healthy"]


def test_passive_monitor_clones_inputs_and_cannot_supply_commands():
  class InputMutatingModel(torch.nn.Module):
    def forward(self, camera, proprio, nominal, candidate):
      for value in (camera, proprio, nominal, candidate):
        value.add_(100)
      return {"risk_logits": torch.zeros(1, 2), "tracking_mae": torch.ones(1, 2, 3)}

  # This local test module is a controlled adversary, not a runtime model class.
  monitor = PassiveRiskMonitor(InputMutatingModel())
  observations = {"camera": torch.zeros(1, 7, 2, 3, 3), "actor": torch.zeros(1, 9)}
  nominal, executed = torch.zeros(1, 3), torch.ones(1, 3)
  assert monitor.observe(0, observations, nominal, executed, slice(3, 6)) is None
  assert observations["actor"].eq(0).all() and observations["camera"].eq(0).all()
  assert nominal.eq(0).all() and executed.eq(1).all()
  result = monitor.finish(1)
  assert result["role"] == "passive_only_no_command_authority"
  assert len(result["trace"]) == 1
  with pytest.raises(ValueError, match="consecutive"):
    monitor.observe(3, observations, nominal, executed, slice(3, 6))


@pytest.mark.parametrize("dry", [True, False])
def test_frozen_joint_matrix_uses_user_actor_no_sorting_or_rule_controller(
  tmp_path, monkeypatch, dry
):
  monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/benchmarks"))
  matrix = importlib.import_module("run_depth_vision_joint")
  calls = []
  monkeypatch.setattr(matrix, "sha", lambda p: str(p))
  monkeypatch.setattr(matrix, "summarize", lambda p: {"joint_acceptance_passed": False})

  def fake_run(command, **kwargs):
    calls.append(command)
    assert "model_29999.pt" in " ".join(command)
    assert ("--student" in command) == (
      command[command.index("--mode") + 1] == "student"
    )
    return SimpleNamespace(returncode=0)

  monkeypatch.setattr(matrix.subprocess, "run", fake_run)
  argv = ["joint", "--output-dir", str(tmp_path / "result")]
  if dry:
    argv.append("--dry-run")
  monkeypatch.setattr("sys.argv", argv)
  matrix.main()
  assert len(calls) == (0 if dry else 8)
  assert all("--risk-model" in call and "dead_end" not in call for call in calls)
