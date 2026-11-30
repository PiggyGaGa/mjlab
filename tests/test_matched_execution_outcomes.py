"""Matched candidate protocol retains episode groups and verifies actual inputs."""

import importlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from mjlab.tasks.depth_vision.risk import ExecutionRiskDataset
from mjlab.tasks.velocity.config.g1.safe_velocity_outcomes import (
  execution_outcome_targets,
)


@pytest.fixture
def protocol(monkeypatch):
  monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/benchmarks"))
  return importlib.import_module("run_matched_execution_outcomes")


def test_crossed_plan_keeps_roles_seeds_and_candidates_independent(protocol, tmp_path):
  plan = protocol.build_plan()
  assert len(plan["jobs"]) == 48
  train = [j for j in plan["jobs"] if j["split"] == "train"]
  val = [j for j in plan["jobs"] if j["split"] == "validation"]
  assert len(train) == 36 and len(val) == 12
  assert {j["reset_seed"] for j in train}.isdisjoint(j["reset_seed"] for j in val)
  for split, jobs in [("train", train), ("validation", val)]:
    for index in range(4):
      assert (
        len(
          {tuple(j["candidate_command"]) for j in jobs if j["candidate_index"] == index}
        )
        == 1
      )
    for j in jobs:
      group = [
        other
        for other in jobs
        if (other["scenario"], other["reset_seed"]) == (j["scenario"], j["reset_seed"])
      ]
      assert {other["candidate_index"] for other in group} == {0, 1, 2, 3}
      argv = protocol.collector_command(
        j, {**plan, "checkpoint": "actor.pt", "device": "cuda:0"}, tmp_path
      )
      assert ("--allow-validation-scenario" in argv) == (split == "validation")
      assert "dead_end" not in argv


def test_expansion_preserves_validation_and_varies_train_candidates(protocol):
  baseline = protocol.build_plan()
  expanded = protocol.build_plan("expanded-v2")
  train = [j for j in expanded["jobs"] if j["split"] == "train"]
  assert len(train) == 144
  assert [j for j in expanded["jobs"] if j["split"] == "validation"] == [
    j for j in baseline["jobs"] if j["split"] == "validation"
  ]
  assert {j["reset_seed"] for j in train}.isdisjoint(
    j["reset_seed"] for j in baseline["jobs"]
  )
  assert len({j["candidate_seed"] for j in train}) == 144
  assert len({j["candidate_command"][0] for j in train}) == 144
  assert all(j["scenario"] in {"free", "left_open", "both_open"} for j in train)


@pytest.fixture
def expanded_bundle(protocol, bundle, tmp_path):
  reference, original = bundle
  output = tmp_path / "expanded"
  output.mkdir()
  plan: dict[str, Any] = {
    **original,
    **protocol.build_plan("expanded-v2"),
    "reference_bundle": str(reference),
    "reference_plan_sha256": protocol.sha(reference / "plan.json"),
    "validation_sha256": {
      job["id"]: {
        name: protocol.sha(reference / job["id"] / name)
        for name in ("manifest.json", "samples.pt")
      }
      for job in original["jobs"]
      if job["split"] == "validation"
    },
  }
  (output / "plan.json").write_text(json.dumps(plan))
  for source in reference.glob("*-source.py"):
    shutil.copyfile(source, output / source.name)
  # New collection code may differ, while reused validation retains old sources.
  (output / "collector-source.py").write_text("# expanded collector snapshot")
  for job in plan["jobs"]:
    if job["split"] == "validation":
      shutil.copytree(reference / job["id"], output / job["id"])
      continue
    template = reference / (
      f"train-{job['scenario']}-reset10-candidate{job['candidate_index']}"
    )
    directory = output / job["id"]
    shutil.copytree(template, directory)
    batch = torch.load(directory / "samples.pt", weights_only=True)
    n = len(batch["events"])
    batch["candidate_command"] = torch.tensor([job["candidate_command"]]).expand(n, 3)
    batch.update(
      execution_outcome_targets(
        batch["candidate_command"],
        batch["nominal_command"],
        batch["measured_twist"],
        batch["events"],
        50,
      )
    )
    torch.save(batch, directory / "samples.pt")
    path = directory / "manifest.json"
    d = json.loads(path.read_text())
    d["collector_sha256"] = protocol.sha(output / "collector-source.py")
    d["seed"] = job["reset_seed"]
    d["candidate_sampling_details"].update(
      seed=job["candidate_seed"], vx_range=job["candidate_vx_range"]
    )
    d["initial_physics_state_sha256"] = f"{job['scenario']}-{job['reset_seed']}"
    d["samples_sha256"] = protocol.sha(directory / "samples.pt")
    for trace in d["trace"]:
      trace["executed"] = batch["candidate_command"][0].tolist()
    path.write_text(json.dumps(d))
  return output, plan


def test_expanded_audit_reuses_exact_validation_and_counts_real_groups(
  protocol, expanded_bundle
):
  output, plan = expanded_bundle
  result = protocol.audit_bundle(output, write_results=False)
  assert result["baseline_data_ready"]
  assert result["totals"]["train"]["episodes"] == 144
  assert result["training_coverage_expanded"]
  assert result["independent_hazardous_groups"]["train"] == [36, 36]
  assert result["independent_hazardous_groups"]["validation"] == [3, 3]
  train = ExecutionRiskDataset(output, "train")
  validation = ExecutionRiskDataset(output, "validation")
  assert len(train.records) == 144 and len(validation.records) == 12
  job = next(j for j in plan["jobs"] if j["split"] == "validation")
  manifest = output / job["id"] / "manifest.json"
  manifest.write_text(manifest.read_text() + "\n")
  result = protocol.audit_bundle(output, write_results=False)
  assert not result["integrity_passed"]
  assert not result["baseline_data_ready"]


def test_expanded_audit_rejects_reference_drift(protocol, expanded_bundle):
  output, plan = expanded_bundle
  reference_plan = Path(plan["reference_bundle"]) / "plan.json"
  reference_plan.write_text(reference_plan.read_text() + "\n")
  with pytest.raises(ValueError, match="Reference plan changed"):
    protocol.audit_bundle(output, write_results=False)


def test_expansion_requires_more_independent_starts_not_more_windows(
  protocol, expanded_bundle
):
  output, plan = expanded_bundle
  for job in plan["jobs"]:
    if job["split"] == "train":
      path = output / job["id"] / "manifest.json"
      manifest = json.loads(path.read_text())
      manifest["initial_physics_state_sha256"] = "same repeated training start"
      path.write_text(json.dumps(manifest))
  result = protocol.audit_bundle(output, write_results=False)
  assert result["integrity_passed"] and result["matched_starts_passed"]
  assert result["split_class_coverage_passed"]
  assert result["independent_hazardous_groups"]["train"] == [1, 1]
  assert not result["training_coverage_expanded"]
  assert not result["baseline_data_ready"]


@pytest.mark.parametrize("dry", [True, False])
def test_expanded_orchestrator_never_recollects_validation(
  protocol, bundle, tmp_path, monkeypatch, dry
):
  reference, original = bundle
  checkpoint = tmp_path / "actor.pt"
  checkpoint.write_bytes(b"not loaded by this orchestration test")
  output = tmp_path / "expanded-run"
  actual_sha = protocol.sha
  monkeypatch.setattr(
    protocol, "sha", lambda p: "actor-sha" if p == checkpoint else actual_sha(p)
  )
  actual_audit = protocol.audit_bundle
  monkeypatch.setattr(
    protocol,
    "audit_bundle",
    lambda p, **kwargs: (
      actual_audit(p, **kwargs) if p == reference else {"baseline_data_ready": False}
    ),
  )
  calls = []

  def fake_run(argv, **kwargs):
    assert (output / "plan.json").is_file()
    assert "--allow-validation-scenario" not in argv
    calls.append(argv)
    return SimpleNamespace(returncode=7 if len(calls) == 2 else 0)

  monkeypatch.setattr(protocol.subprocess, "run", fake_run)
  argv = [
    "protocol",
    "--protocol",
    "expanded-v2",
    "--reference-bundle",
    str(reference),
    "--checkpoint",
    str(checkpoint),
    "--output-dir",
    str(output),
  ]
  if dry:
    argv.append("--dry-run")
  monkeypatch.setattr("sys.argv", argv)
  if dry:
    protocol.main()
    assert not calls
    assert not list(output.glob("validation-*"))
  else:
    with pytest.raises(SystemExit) as exc:
      protocol.main()
    assert exc.value.code == 1 and len(calls) == 144
    for job in original["jobs"]:
      if job["split"] == "validation":
        for name in ("manifest.json", "samples.pt"):
          assert actual_sha(output / job["id"] / name) == actual_sha(
            reference / job["id"] / name
          )
  assert not (reference / "audit.json").exists()


@pytest.fixture
def bundle(protocol, tmp_path):
  plan: dict[str, Any] = {
    **protocol.build_plan(),
    "checkpoint": "actor.pt",
    "checkpoint_sha256": "actor-sha",
    "device": "cuda:0",
  }
  (tmp_path / "plan.json").write_text(json.dumps(plan))
  sources = {}
  for name in ["collector", "evaluator", "outcomes", "sampling"]:
    path = tmp_path / f"{name}-source.py"
    path.write_text(f"# fixture {name}")
    sources[name] = protocol.sha(path)
  for job in plan["jobs"]:
    directory = tmp_path / job["id"]
    directory.mkdir()
    n = 51
    command = torch.tensor([job["candidate_command"]]).expand(n, 3)
    nominal = torch.tensor([[0.5, 0, 0]]).expand(n, 3)
    measured = torch.zeros(n, 3)
    events = torch.zeros(n, 2, dtype=torch.bool)
    hazardous = job["candidate_index"] == 3
    events[-1] = hazardous
    # Expanded constant storage keeps the fixture tiny while retaining real shapes.
    batch = {
      "camera": torch.ones(1, 1, 2, 1, 1, dtype=torch.float16).expand(n, 7, 2, 48, 64),
      "proprioception": torch.zeros(1, 96).expand(n, 96),
      "candidate_command": command,
      "nominal_command": nominal,
      "measured_twist": measured,
      "events": events,
      **execution_outcome_targets(command, nominal, measured, events, 50),
    }
    samples = directory / "samples.pt"
    torch.save(batch, samples)
    d = {
      "status": "complete",
      "collection_valid": True,
      "schema_version": 1,
      "dataset_type": "command_conditioned_execution_outcomes",
      "collection_split": job["split"],
      "mode": "nominal",
      "command_source": "external_actor_profile",
      "scenario": {"id": job["scenario"], "split": job["split"]},
      "usable_for_training": job["split"] == "train",
      "usable_for_evaluation": job["split"] == "validation",
      "seed": job["reset_seed"],
      "device": "cuda:0",
      "auto_reset": False,
      "num_envs": 1,
      "requested_steps": 300,
      "horizon_s": 1.0,
      "horizon_steps": 50,
      "step_dt": 0.02,
      "captured_but_unexecuted": 0,
      "candidate_sampling_details": {
        "seed": job["candidate_seed"],
        "vx_range": job["candidate_vx_range"],
        "seed_source": "candidate_seed",
      },
      "locomotion_checkpoint": {"sha256": "actor-sha"},
      "collector_sha256": sources["collector"],
      "evaluator_sha256": sources["evaluator"],
      "outcome_source_sha256": sources["outcomes"],
      "spawn_sampling": {
        "validation": {"accepted": True},
        "validator_source_sha256": sources["sampling"],
      },
      "build_identity": {},
      "camera_protocol": {},
      "scene_sha256": {},
      "actor_layout": {},
      "splat_asset_limits": [None],
      "camera_bvh_actual_groups": [1, 2],
      "samples_sha256": protocol.sha(samples),
      "samples": n,
      "executed_control_steps": n,
      "predictor_inputs": [
        "camera",
        "proprioception",
        "nominal_command",
        "candidate_command",
      ],
      "initial_physics_state_sha256": f"{job['scenario']}-{job['reset_seed']}",
      "initial_predictor_input_sha256": protocol.input_fingerprint(
        batch["camera"][0], batch["proprioception"][0]
      ),
      "termination_flags": {"nonfoot_ground_contact": hazardous},
      "stop_reason": "robot_obstacle_contact"
      if hazardous
      else "outside_allowed_region",
      "trace": [
        {
          "step": i,
          "alpha": 1,
          "intervention": False,
          "prediction": None,
          "executed": command[i].tolist(),
          "measured": [0, 0, 0],
          "obstacle_contact": bool(events[i, 0]),
        }
        for i in range(n)
      ],
    }
    (directory / "manifest.json").write_text(json.dumps(d))
  return tmp_path, plan


def test_audit_checks_real_pairing_censoring_and_split_coverage(protocol, bundle):
  path, plan = bundle
  result = protocol.audit_bundle(path)
  assert result["baseline_data_ready"]
  assert result["totals"]["train"]["episodes"] == 36
  assert result["totals"]["validation"]["episodes"] == 12
  target = path / plan["jobs"][0]["id"] / "manifest.json"
  d = json.loads(target.read_text())
  d["initial_physics_state_sha256"] = "different start"
  target.write_text(json.dumps(d))
  result = protocol.audit_bundle(path)
  assert result["integrity_passed"] and not result["matched_starts_passed"]
  assert not result["baseline_data_ready"]


def test_training_preflight_audit_never_changes_input_bundle(protocol, bundle):
  path, _ = bundle
  audit = path / "audit.json"
  summary = path / "summary.csv"
  audit.write_text("keep original audit bytes")
  summary.write_text("keep original summary bytes")
  result = protocol.audit_bundle(path, write_results=False)
  assert result["baseline_data_ready"]
  assert audit.read_text() == "keep original audit bytes"
  assert summary.read_text() == "keep original summary bytes"


def test_audit_rejects_target_corruption_and_role_leakage(protocol, bundle):
  path, plan = bundle
  first = path / plan["jobs"][0]["id"]
  batch = torch.load(first / "samples.pt", weights_only=True)
  batch["risk_labels"][-1] = 0  # Censored suffix cannot become observed safe.
  torch.save(batch, first / "samples.pt")
  d = json.loads((first / "manifest.json").read_text())
  d["samples_sha256"] = protocol.sha(first / "samples.pt")
  (first / "manifest.json").write_text(json.dumps(d))
  val = path / plan["jobs"][-1]["id"] / "manifest.json"
  d = json.loads(val.read_text())
  d["usable_for_training"] = True
  val.write_text(json.dumps(d))
  result = protocol.audit_bundle(path)
  assert not result["integrity_passed"] and not result["baseline_data_ready"]
  assert len(result["issues"]) == 2


def test_audit_detects_actual_start_overlap_even_with_different_split_seeds(
  protocol, bundle
):
  path, plan = bundle
  train = plan["jobs"][0]
  for job in plan["jobs"]:
    if job["split"] == "validation" and job["reset_seed"] == 110:
      target = path / job["id"] / "manifest.json"
      d = json.loads(target.read_text())
      d["initial_physics_state_sha256"] = f"{train['scenario']}-{train['reset_seed']}"
      target.write_text(json.dumps(d))
  result = protocol.audit_bundle(path)
  assert result["matched_starts_passed"]
  assert not result["split_start_states_disjoint"] and not result["baseline_data_ready"]


def test_audit_blocks_baseline_when_validation_has_no_hazard_exposure(protocol, bundle):
  path, plan = bundle
  for job in plan["jobs"]:
    if job["split"] != "validation":
      continue
    directory = path / job["id"]
    batch = torch.load(directory / "samples.pt", weights_only=True)
    batch["events"].zero_()
    batch.update(
      execution_outcome_targets(
        batch["candidate_command"],
        batch["nominal_command"],
        batch["measured_twist"],
        batch["events"],
        50,
      )
    )
    torch.save(batch, directory / "samples.pt")
    target = directory / "manifest.json"
    d = json.loads(target.read_text())
    for t in d["trace"]:
      t["obstacle_contact"] = False
    d["termination_flags"] = {}
    d["stop_reason"] = "outside_allowed_region"
    d["samples_sha256"] = protocol.sha(directory / "samples.pt")
    target.write_text(json.dumps(d))
  result = protocol.audit_bundle(path)
  assert result["integrity_passed"] and result["matched_starts_passed"]
  assert not result["split_class_coverage_passed"] and not result["baseline_data_ready"]


@pytest.mark.parametrize("dry", [True, False])
def test_orchestrator_freezes_plan_before_calls_and_continues_errors(
  protocol, tmp_path, monkeypatch, dry
):
  actual_root = Path(__file__).parents[1]
  for relative in [
    protocol.COLLECTOR,
    Path("scripts/benchmarks/evaluate_safe_velocity_closed_loop.py"),
    Path("src/mjlab/tasks/depth_vision/outcomes.py"),
    Path("src/mjlab/tasks/depth_vision/config/g1/sampling.py"),
  ]:
    target = tmp_path / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(actual_root / relative, target)
  checkpoint = tmp_path / "actor.pt"
  checkpoint.write_bytes(b"not loaded by this orchestration test")
  output = tmp_path / "result"
  calls = []

  def fake_run(argv, **kwargs):
    assert (output / "plan.json").is_file()
    calls.append(argv)
    return SimpleNamespace(returncode=7 if len(calls) == 2 else 0)

  monkeypatch.setattr(protocol, "ROOT", tmp_path)
  monkeypatch.setattr(protocol.subprocess, "run", fake_run)
  monkeypatch.setattr(
    protocol, "audit_bundle", lambda path: {"baseline_data_ready": False}
  )
  argv = ["protocol", "--checkpoint", str(checkpoint), "--output-dir", str(output)]
  if dry:
    argv.append("--dry-run")
  monkeypatch.setattr("sys.argv", argv)
  if dry:
    protocol.main()
    assert not calls
  else:
    with pytest.raises(SystemExit) as exc:
      protocol.main()
    assert exc.value.code == 1 and len(calls) == 48
    assert sum("--allow-validation-scenario" in c for c in calls) == 12
    assert all(c[:4] == ["uv", "run", "--no-sync", "python"] for c in calls)
    assert "dead_end" not in str(calls)
  assert len(json.loads((output / "plan.json").read_text())["jobs"]) == 48
