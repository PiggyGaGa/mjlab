"""Same-state replay evidence never rounds states or invents censored safety."""

import importlib
import inspect
import json
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from mjlab.tasks.depth_vision.branching import (
  BRANCHED_SCHEMA,
  PHYSICS_FIELDS,
  evidence_tree,
  first_horizon_targets,
  tree_digest,
)
from mjlab.tasks.depth_vision.fork_state import ExecutorFork
from mjlab.utils.buffers import CircularBuffer, DelayBuffer


def _trace(n, command, contact=False):
  return [
    {
      "step": i,
      "executed": command,
      "measured": [0.0, 0.0, 0.0],
      "obstacle_contact": contact and i == n - 1,
      "alpha": 1.0,
      "intervention": False,
      "prediction": None,
    }
    for i in range(n)
  ]


def test_only_initial_state_gets_actual_future_target_and_censoring():
  short = first_horizon_targets(_trace(3, [0.5, 0, 0]), {}, [0.5, 0, 0], 5)
  assert short["risk_labels"].tolist() == [[-1, -1]]
  assert short["tracking_mask"].tolist() == [False]
  assert short["observed_steps"].tolist() == [3]
  event = first_horizon_targets(_trace(3, [0.5, 0, 0], True), {}, [0.5, 0, 0], 5)
  assert event["risk_labels"].tolist() == [[1, -1]]
  complete = first_horizon_targets(_trace(5, [0.2, 0, 0]), {}, [0.5, 0, 0], 5)
  assert complete["risk_labels"].tolist() == [[0, 0]]
  assert complete["candidate_tracking_mae"].shape == (1, 3)
  torch.testing.assert_close(
    complete["candidate_tracking_mae"], torch.tensor([[0.2, 0, 0]])
  )
  assert complete["tracking_mask"].tolist() == [True]


def test_replay_evidence_includes_hidden_buffer_state_and_copies_values():
  history = CircularBuffer(3, 1, "cpu")
  history.append(torch.tensor([[1.0]]))
  delay = DelayBuffer(0, 2, 1, "cpu")
  delay.append(torch.tensor([[2.0]]))
  generator = torch.Generator().manual_seed(10)
  state = evidence_tree({"history": history, "delay": delay, "rng": generator})
  digest = tree_digest(state)
  history.append(
    torch.tensor([[1.0]])
  )  # Same visible value, different history/pointer.
  assert (
    tree_digest(evidence_tree({"history": history, "delay": delay, "rng": generator}))
    != digest
  )
  assert tree_digest(state) == digest
  generator_state = generator.get_state().clone()
  evidence_tree(generator)
  assert torch.equal(generator_state, generator.get_state())
  with pytest.raises(TypeError, match="Unsupported"):
    evidence_tree(object())
  with pytest.raises(ValueError, match="Nonfinite"):
    evidence_tree(torch.tensor(float("nan")))


def test_in_place_fork_restores_bindings_aliases_history_and_rng():
  history = CircularBuffer(2, 1, "cpu")
  history.append(torch.tensor([[1.0]]))
  original = torch.tensor([2.0])
  root = {"x": original, "alias": original, "history": history, "counter": 1}
  before = tree_digest(evidence_tree(root))
  fork = ExecutorFork([root], "cpu")
  expected = (random.random(), float(np.random.rand()), torch.rand(2))
  original.add_(10)
  root["x"] = torch.tensor([99.0])
  root["counter"] = 20
  root["new"] = "remove me"
  history.append(torch.tensor([[7.0]]))
  fork.restore()
  assert root["x"] is original and root["alias"] is original
  assert tree_digest(evidence_tree(root)) == before
  assert random.random() == expected[0] and float(np.random.rand()) == expected[1]
  assert torch.equal(torch.rand(2), expected[2])
  original.zero_()
  fork.restore()
  assert tree_digest(evidence_tree(root)) == before


@pytest.fixture
def pilot(monkeypatch):
  monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/benchmarks"))
  return importlib.import_module("run_branched_execution_pilot")


def test_pilot_jobs_are_train_only_predeclared_and_candidates_independent(pilot):
  jobs = pilot.pilot_jobs()
  assert len(jobs) == 16 and jobs == pilot.pilot_jobs()
  assert {j["scenario"] for j in jobs} == {"left_open", "both_open"}
  assert {j["anchor_step"] for j in jobs} == {50, 150}
  assert len({j["candidate_seed"] for j in jobs}) == 16


@pytest.fixture
def bundle(pilot, tmp_path):
  actor = tmp_path / "actor.pt"
  actor.write_bytes(b"fixture, not loaded")
  plan: dict[str, Any] = {
    "schema": BRANCHED_SCHEMA,
    "jobs": pilot.pilot_jobs(),
    "prefix_command": [0.5, 0, 0],
    "horizon_steps": 50,
    "device": "cpu",
    "checkpoint": str(actor),
    "checkpoint_sha256": pilot.file_sha256(actor),
    "sources": {
      str(p): pilot.file_sha256(p)
      for p in [
        pilot.COLLECTOR,
        Path(inspect.getfile(first_horizon_targets)),
        Path(inspect.getfile(ExecutorFork)),
      ]
    },
  }
  (tmp_path / "plan.json").write_text(json.dumps(plan))
  for index, source in enumerate(plan["sources"]):
    (tmp_path / f"source-{index}-{Path(source).name}").write_bytes(
      Path(source).read_bytes()
    )
  for job in plan["jobs"]:
    directory = pilot.branch_directory(tmp_path, job)
    directory.mkdir(parents=True)
    fork: dict[str, Any] = {
      "physics": {
        name: torch.tensor([float(job["anchor_step"])]) for name in PHYSICS_FIELDS
      },
      "visible": {
        "camera": torch.zeros(1, 7, 2, 48, 64),
        "proprioception": torch.zeros(1, 96),
      },
      "observation_memory": {},
      "control": {},
      "contact_memory": {},
      "rng": torch.tensor([1]),
    }
    torch.save(fork, directory / "fork.pt")
    event = job["candidate_index"] == 3
    length = 50 if job["candidate_index"] == 0 else 10
    suffix = _trace(length, job["candidate_command"], event)
    flags = {"nonfoot_ground_contact": event}
    batch = {
      "camera": fork["visible"]["camera"].half(),
      "proprioception": fork["visible"]["proprioception"],
      "candidate_command": torch.tensor([job["candidate_command"]]),
      "nominal_command": torch.tensor([plan["prefix_command"]]),
      **first_horizon_targets(suffix, flags, plan["prefix_command"], 50),
    }
    torch.save(batch, directory / "samples.pt")
    trace = _trace(job["anchor_step"], plan["prefix_command"]) + suffix
    for index, row in enumerate(trace):
      row["step"] = index
    report = {
      "status": "complete",
      "collection_valid": True,
      "usable_for_training": False,
      "dataset_type": BRANCHED_SCHEMA,
      "fork_method": "in_place_supported_executor_v1",
      "split": "train",
      "seed": job["seed"],
      "scenario": {"id": job["scenario"]},
      "anchor_step": job["anchor_step"],
      "horizon_steps": 50,
      "candidate_command": job["candidate_command"],
      "prefix_command": plan["prefix_command"],
      "device": "cpu",
      "num_envs": 1,
      "auto_reset": False,
      "mode": "nominal",
      "command_source": "external_actor_profile",
      "locomotion_checkpoint": {"sha256": plan["checkpoint_sha256"]},
      "collector_sha256": plan["sources"][str(pilot.COLLECTOR)],
      "branching_sha256": plan["sources"][inspect.getfile(first_horizon_targets)],
      "snapshot_sha256": plan["sources"][inspect.getfile(ExecutorFork)],
      "camera_bvh_actual_groups": [1, 2],
      "spawn_sampling": {"validation": {"accepted": True}},
      "build_identity": {},
      "scene_sha256": {},
      "camera_protocol": {},
      "actor_layout": {},
      "actor_command_slice": [96, 99],
      "splat_asset_limits": [None],
      "trace": trace,
      "stop_reason": "robot_obstacle_contact"
      if event
      else "horizon"
      if length == 50
      else "outside_allowed_region",
      "branch_reached": True,
      "samples": 1,
      "executed_branch_steps": length,
      "fork_file_sha256": pilot.file_sha256(directory / "fork.pt"),
      "fork_sha256": tree_digest(fork),
      "fork_components": {k: tree_digest(v) for k, v in fork.items()},
      "samples_sha256": pilot.file_sha256(directory / "samples.pt"),
      "prefix_input_sha256": f"prefix-{job['scenario']}-{job['anchor_step']}",
      "termination_flags": flags,
    }
    (directory / "manifest.json").write_text(json.dumps(report))
  return tmp_path, plan


def test_audit_accepts_real_labels_and_rejects_nearly_equal_fork(pilot, bundle):
  output, plan = bundle
  result = pilot.audit(output)
  assert result["collection_proof_passed"]
  assert result["contrast_groups_per_channel"] == [4, 4]
  directory = pilot.branch_directory(output, plan["jobs"][0])
  fork = torch.load(directory / "fork.pt", weights_only=True)
  fork["physics"]["qacc_warmstart"] += 0.0001
  torch.save(fork, directory / "fork.pt")
  path = directory / "manifest.json"
  report = json.loads(path.read_text())
  report.update(
    fork_file_sha256=pilot.file_sha256(directory / "fork.pt"),
    fork_sha256=tree_digest(fork),
    fork_components={k: tree_digest(v) for k, v in fork.items()},
  )
  path.write_text(json.dumps(report))
  result = pilot.audit(output)
  assert result["integrity_passed"] and not result["collection_proof_passed"]


def test_audit_rejects_unknown_promoted_to_safe(pilot, bundle):
  output, plan = bundle
  directory = pilot.branch_directory(output, plan["jobs"][1])
  batch = torch.load(directory / "samples.pt", weights_only=True)
  batch["risk_labels"].zero_()
  torch.save(batch, directory / "samples.pt")
  path = directory / "manifest.json"
  report = json.loads(path.read_text())
  report["samples_sha256"] = pilot.file_sha256(directory / "samples.pt")
  path.write_text(json.dumps(report))
  assert not pilot.audit(output)["collection_proof_passed"]


def test_collector_rejects_nontrain_before_simulation(monkeypatch):
  monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/benchmarks"))
  collector = importlib.import_module("collect_branched_execution_outcomes")
  with pytest.raises(ValueError, match="train scenarios"):
    collector.collect(SimpleNamespace(scenario="right_open"), {})


def test_unreachable_anchor_is_not_a_safe_branch_sample(pilot, bundle):
  output, plan = bundle
  for job in plan["jobs"][:4]:
    directory = pilot.branch_directory(output, job)
    (directory / "samples.pt").unlink()
    path = directory / "manifest.json"
    report = json.loads(path.read_text())
    report.update(
      status="unavailable",
      branch_reached=False,
      trace=report["trace"][: job["anchor_step"] - 3],
      stop_reason="outside_allowed_region",
    )
    path.write_text(json.dumps(report))
  result = pilot.audit(output)
  assert result["collection_proof_passed"]
  assert result["unavailable_groups"] == 1 and result["reachable_groups"] == 3
  assert result["contrast_groups_per_channel"] == [3, 3]
