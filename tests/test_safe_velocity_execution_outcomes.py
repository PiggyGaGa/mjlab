"""Outcome supervision never silently turns censored transitions into safety."""

import importlib
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from mjlab.tasks.velocity.config.g1.safe_velocity_outcomes import (
  execution_outcome_targets,
)


def test_events_are_observed_but_other_censored_channels_remain_unknown():
  candidate = torch.tensor([[0.2, 0, 0]]).repeat(4, 1)
  nominal = torch.tensor([[0.5, 0, 0]]).repeat(4, 1)
  measured = torch.zeros(4, 3)
  events = torch.zeros(4, 2, dtype=torch.bool)
  events[-1, 0] = True
  targets = execution_outcome_targets(candidate, nominal, measured, events, 3)
  assert targets["risk_labels"].tolist() == [[0, 0], [1, 0], [1, -1], [1, -1]]
  assert targets["observed_steps"].tolist() == [3, 3, 2, 1]
  assert targets["tracking_mask"].tolist() == [True, True, False, False]
  assert torch.equal(targets["risk_mask"], targets["risk_labels"] >= 0)
  assert targets["candidate_tracking_mae"][0, 0] == pytest.approx(0.2)
  assert targets["nominal_tracking_mae"][0, 0] == pytest.approx(0.5)
  # Rest with no collision still has large desired-command tracking error.
  assert not targets["tracking_mask"][-1]


def test_short_episode_and_instability_are_not_assumed_safe():
  commands = torch.zeros(2, 3)
  events = torch.tensor([[False, False], [False, True]])
  targets = execution_outcome_targets(commands, commands, commands, events, 4)
  assert targets["risk_labels"].tolist() == [[-1, 1], [-1, 1]]
  assert not targets["tracking_mask"].any()
  # Separate reset-free episode: do not propagate a previous terminal event.
  other = execution_outcome_targets(commands, commands, commands, events & False, 4)
  assert (other["risk_labels"] == -1).all()


def test_outcomes_reject_unexecuted_counterfactual_command_changes():
  commands = torch.zeros(2, 3)
  commands[-1, 0] = 0.5
  with pytest.raises(ValueError, match="constant candidate"):
    execution_outcome_targets(
      commands, commands, commands, torch.zeros(2, 2, dtype=torch.bool), 1
    )
  with pytest.raises(ValueError, match="positive integer"):
    execution_outcome_targets(
      commands, commands, commands, torch.zeros(2, 2, dtype=torch.bool), 0
    )


@pytest.fixture
def collector(monkeypatch):
  monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/benchmarks"))
  return importlib.import_module("collect_safe_velocity_execution_data")


def test_pre_action_inputs_exclude_command_and_privileged_state(collector):
  samples = collector.ExecutionSamples()
  camera = torch.ones(1, 7, 2, 3, 4)
  actor = torch.tensor([[1.0, 2.0, 0.5, 0, 0, 9.0]])
  command = torch.tensor([[0.3, 0, 0]])
  samples.observe(
    0,
    {"camera": camera, "actor": actor, "critic": torch.full((1, 100), 999.0)},
    command,
    slice(2, 5),
  )
  camera.zero_()
  actor.zero_()
  command.zero_()
  assert samples.camera[0].bool().all()
  assert samples.proprioception[0].tolist() == [1, 2, 9]
  report = {
    "trace": [
      {"executed": [0.3, 0, 0], "measured": [0, 0, 0], "obstacle_contact": False}
    ],
    "termination_flags": {"time_out": True},
  }
  batch = samples.assemble(report, [0.5, 0, 0], 3)
  assert batch["risk_labels"].tolist() == [[-1, -1]]
  assert not batch["tracking_mask"].any()
  assert set(batch).isdisjoint(
    {"critic", "root_pose_w", "world_position", "teacher_labels"}
  )


def test_collector_restricts_splits_before_running_policy(collector, monkeypatch):
  monkeypatch.setattr(
    collector, "run", lambda *args, **kwargs: pytest.fail("ran policy")
  )
  with pytest.raises(ValueError, match="train scenarios"):
    collector.collect(SimpleNamespace(scenario="dead_end"), {})


@pytest.mark.parametrize("scenario,allow", [("free", False), ("right_open", True)])
def test_collector_writes_aligned_masked_data_without_model_training(
  collector, tmp_path, monkeypatch, scenario, allow
):
  def fake_run(
    args, report, command_provider, config, transition_observer, reset_observer
  ):
    reset_observer(
      SimpleNamespace(
        observation_manager=SimpleNamespace(
          active_terms={"actor": ["before", "command", "after"]},
          group_obs_term_dim={"actor": [(2,), (3,), (1,)]},
        ),
        sim=SimpleNamespace(
          data=SimpleNamespace(qpos=torch.zeros(1, 7), qvel=torch.zeros(1, 6))
        ),
      )
    )
    report.update(trace=[], termination_flags={}, stop_reason="horizon", step_dt=0.02)
    for i in range(2):
      executed = command_provider(i, torch.zeros(1, 3))
      transition_observer(
        i,
        {"actor": torch.zeros(1, 6), "camera": torch.ones(1, 7, 2, 3, 4)},
        executed,
        slice(2, 5),
      )
      report["trace"].append(
        {
          "executed": executed[0].tolist(),
          "measured": [0, 0, 0],
          "obstacle_contact": False,
        }
      )

  monkeypatch.setattr(collector, "run", fake_run)
  report = {}
  args = SimpleNamespace(
    scenario=scenario,
    allow_validation_scenario=allow,
    seed=0,
    horizon_s=1.0,
    fixed_spawn=True,
    candidate_command=[0.2, 0, 0],
    nominal_command=[0.5, 0, 0],
    output_dir=tmp_path,
  )
  collector.collect(args, report)
  batch = torch.load(tmp_path / "samples.pt", weights_only=True)
  assert batch["camera"].shape[0] == report["samples"] == 2
  assert report["risk_unknown_per_channel"] == [2, 2]
  assert report["risk_positive_per_channel"] == [0, 0]
  assert report["tracking_complete_windows"] == 0
  assert (batch["risk_labels"] == -1).all()
  assert report["usable_for_training"] == (scenario == "free")
  assert report["usable_for_evaluation"] == allow
  assert report["initial_predictor_input_sha256"] == collector.input_fingerprint(
    batch["camera"][0], batch["proprioception"][0]
  )


def test_outcome_pilot_stays_train_only_and_preserves_execution_failures(tmp_path):
  root = Path(__file__).parents[1]
  bench = tmp_path / "scripts/benchmarks"
  bench.mkdir(parents=True)
  for name in [
    "run_execution_outcome_pilot.sh",
    "collect_safe_velocity_execution_data.py",
    "evaluate_safe_velocity_closed_loop.py",
  ]:
    shutil.copyfile(root / "scripts/benchmarks" / name, bench / name)
  module = Path("src/mjlab/tasks/depth_vision/outcomes.py")
  (tmp_path / module).parent.mkdir(parents=True)
  shutil.copyfile(root / module, tmp_path / module)
  checkpoint = tmp_path / "actor.pt"
  checkpoint.write_bytes(b"stub")
  bindir = tmp_path / "bin"
  bindir.mkdir()
  calls = tmp_path / "calls.txt"
  stub = bindir / "uv"
  stub.write_text(
    '#!/usr/bin/env bash\nprintf "%s\\t" "$@" >> "$CALLS"\nprintf "\\n" >> "$CALLS"\nif [[ "$*" == *free-seed1* ]]; then exit 7; fi\n'
  )
  stub.chmod(0o755)
  result = subprocess.run(
    ["bash", str(bench / "run_execution_outcome_pilot.sh"), str(checkpoint)],
    env={**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}", "CALLS": str(calls)},
    capture_output=True,
    text=True,
    check=False,
  )
  assert result.returncode == 1
  argv = [line.split("\t") for line in calls.read_text().splitlines()]
  assert len(argv) == 12
  assert {(a[a.index("--scenario") + 1], a[a.index("--seed") + 1]) for a in argv} == {
    (scenario, str(seed))
    for scenario in ["free", "left_open", "both_open"]
    for seed in range(4)
  }
  assert all(
    a[:4]
    == [
      "run",
      "--no-sync",
      "python",
      "scripts/benchmarks/collect_safe_velocity_execution_data.py",
    ]
    for a in argv
  )
  assert "Recorded both_open-seed3" in result.stdout
  assert "execution errors: 1" in result.stdout


def test_candidate_rng_decouples_reset_and_preserves_legacy_values(collector):
  torch.manual_seed(12)
  before = torch.get_rng_state().clone()
  legacy, _ = collector.sample_candidate(0)
  assert legacy == [
    float(torch.rand((), generator=torch.Generator().manual_seed(0))) * 0.7,
    0,
    0,
  ]
  a, details = collector.sample_candidate(10, 123, (0.2, 0.4))
  b, _ = collector.sample_candidate(99, 123, (0.2, 0.4))
  assert a == b and 0.2 <= a[0] < 0.4
  assert details["seed_source"] == "candidate_seed"
  assert torch.equal(before, torch.get_rng_state())
  with pytest.raises(ValueError, match="sampling options"):
    collector.sample_candidate(0, 123, explicit=[0.5, 0, 0])
  with pytest.raises(ValueError, match="finite and increasing"):
    collector.sample_candidate(0, vx_range=(0.4, 0.2))


@pytest.mark.parametrize(
  "scenario,allow", [("right_open", False), ("dead_end", False), ("dead_end", True)]
)
def test_validation_requires_opt_in_and_test_is_always_excluded(
  collector, monkeypatch, scenario, allow
):
  monkeypatch.setattr(collector, "run", lambda *a, **kw: pytest.fail("ran policy"))
  with pytest.raises(ValueError, match="explicit validation opt-in"):
    collector.collect(
      SimpleNamespace(scenario=scenario, allow_validation_scenario=allow), {}
    )
