"""Collect a frozen matched-start train/validation protocol, without fitting."""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import os
import shutil
import subprocess
import tempfile
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from collect_safe_velocity_execution_data import input_fingerprint, sample_candidate
from evaluate_safe_velocity_closed_loop import sha

from mjlab.tasks.depth_vision.config.g1.sampling import SafeVelocitySpawnValidator
from mjlab.tasks.depth_vision.outcomes import execution_outcome_targets
from mjlab.tasks.velocity.config.g1.safe_velocity_scenarios import (
  SAFE_VELOCITY_SCENARIO_CATALOG,
)

ROOT = Path(__file__).resolve().parents[2]
COLLECTOR = Path("scripts/benchmarks/collect_safe_velocity_execution_data.py")


def build_plan(profile: str = "baseline") -> dict[str, Any]:
  """Freeze roles and the full crossed design before seeing any new outcomes."""
  if profile not in {"baseline", "expanded-v2"}:
    raise ValueError(f"Unknown protocol: {profile}")
  jobs: list[dict[str, Any]] = []
  for split, scenarios, seeds, candidate_base in (
    (
      "train",
      ("free", "left_open", "both_open"),
      range(20, 32) if profile == "expanded-v2" else (10, 11, 12),
      3000 if profile == "expanded-v2" else 1000,
    ),
    ("validation", ("right_open",), (110, 111, 112), 2000),
  ):
    for scenario in scenarios:
      for reset_seed in seeds:
        for index in range(4):
          bounds = [index * 0.7 / 4, (index + 1) * 0.7 / 4]
          candidate_seed = candidate_base + index
          if profile == "expanded-v2" and split == "train":
            candidate_seed += len(jobs) // 4 * 4
          command, _ = sample_candidate(reset_seed, candidate_seed, bounds)
          jobs.append(
            {
              "id": f"{split}-{scenario}-reset{reset_seed}-candidate{index}",
              "split": split,
              "scenario": scenario,
              "reset_seed": reset_seed,
              "candidate_index": index,
              "candidate_seed": candidate_seed,
              "candidate_vx_range": bounds,
              "candidate_command": command,
            }
          )
  return {
    "protocol_version": 2 if profile == "expanded-v2" else 1,
    "purpose": (
      "expanded train starts with frozen validation"
      if profile == "expanded-v2"
      else "matched forward outcome baseline data"
    ),
    "steps": 300,
    "horizon_s": 1.0,
    "nominal_command": [0.5, 0, 0],
    "grouping": "All candidates for one scenario/reset stay in one split",
    "limits": "One scene and forward commands; not cross-scene transfer or calibrated safety",
    "jobs": jobs,
  }


def collector_command(
  job: dict[str, Any], plan: dict[str, Any], output: Path
) -> list[str]:
  command = [
    "uv",
    "run",
    "--no-sync",
    "python",
    str(COLLECTOR),
    "--checkpoint",
    plan["checkpoint"],
    "--scenario",
    job["scenario"],
    "--seed",
    str(job["reset_seed"]),
    "--candidate-seed",
    str(job["candidate_seed"]),
    "--candidate-vx-range",
    *(str(v) for v in job["candidate_vx_range"]),
    "--steps",
    str(plan["steps"]),
    "--horizon-s",
    str(plan["horizon_s"]),
    "--device",
    plan["device"],
    "--output-dir",
    str(output / job["id"]),
  ]
  if job["split"] == "validation":
    command.append("--allow-validation-scenario")
  return command


def audit_bundle(output: Path, write_results: bool = True):
  """Verify raw labels, role separation, pairing and exposure before a baseline fit."""
  plan = json.loads((output / "plan.json").read_text())
  expanded = plan.get("protocol_version") == 2
  expected = build_plan("expanded-v2" if expanded else "baseline")
  if any(plan.get(k) != v for k, v in expected.items()):
    raise ValueError("Plan differs from the frozen protocol")
  reference = None
  reference_audit = None
  if expanded:
    reference = Path(plan["reference_bundle"])
    reference_plan = json.loads((reference / "plan.json").read_text())
    if reference_plan.get("protocol_version") != 1:
      raise ValueError("Expansion requires a baseline reference")
    if sha(reference / "plan.json") != plan["reference_plan_sha256"]:
      raise ValueError("Reference plan changed")
    reference_audit = audit_bundle(reference, write_results=False)
    if not reference_audit["baseline_data_ready"]:
      raise ValueError("Reference bundle failed read-only audit")
    for key in ("checkpoint_sha256", "device"):
      if plan[key] != reference_plan[key]:
        raise ValueError(f"Expansion must preserve reference {key}")
  issues, rows = [], []
  groups = defaultdict(list)
  start_states = {split: set() for split in ("train", "validation")}
  totals = {
    split: {
      "episodes": 0,
      "samples": 0,
      "event_episodes": [0, 0],
      "positive_windows": [0, 0],
      "negative_windows": [0, 0],
      "unknown_windows": [0, 0],
      "tracking_complete": 0,
    }
    for split in ("train", "validation")
  }
  shared = None
  source_hashes = {p.name: sha(p) for p in output.glob("*-source.py")}
  reference_hashes = (
    {p.name: sha(p) for p in reference.glob("*-source.py")}
    if reference is not None
    else source_hashes
  )
  hazardous_groups: dict[str, list[set[str]]] = {
    split: [set(), set()] for split in totals
  }
  for job in plan["jobs"]:
    try:
      manifest = output / job["id"] / "manifest.json"
      job_sources = source_hashes
      if reference is not None and job["split"] == "validation":
        job_sources = reference_hashes
        for filename in ("manifest.json", "samples.pt"):
          assert (
            sha(output / job["id"] / filename)
            == sha(reference / job["id"] / filename)
            == plan["validation_sha256"][job["id"]][filename]
          )
      d = json.loads(manifest.read_text())
      assert d["status"] == "complete" and d["collection_valid"]
      assert d["dataset_type"] == "command_conditioned_execution_outcomes"
      assert d["schema_version"] == 1 and d["collection_split"] == job["split"]
      assert d["mode"] == "nominal" and d["command_source"] == "external_actor_profile"
      assert d["scenario"]["id"] == job["scenario"]
      assert d["scenario"]["split"] == job["split"]
      assert (
        SAFE_VELOCITY_SCENARIO_CATALOG.scenario(job["scenario"]).split == job["split"]
      )
      assert d["usable_for_training"] == (job["split"] == "train")
      assert d["usable_for_evaluation"] == (job["split"] == "validation")
      assert d["seed"] == job["reset_seed"] and not d["auto_reset"]
      assert d["device"] == plan["device"]
      assert d["num_envs"] == 1 and d["requested_steps"] == plan["steps"]
      assert d["horizon_s"] == plan["horizon_s"] and d["horizon_steps"] == 50
      assert d["step_dt"] == 0.02 and d["captured_but_unexecuted"] == 0
      details = d["candidate_sampling_details"]
      assert details["seed"] == job["candidate_seed"]
      assert details["vx_range"] == job["candidate_vx_range"]
      assert details["seed_source"] == "candidate_seed"
      assert d["locomotion_checkpoint"]["sha256"] == plan["checkpoint_sha256"]
      for archive, key in [
        ("collector-source.py", "collector_sha256"),
        ("evaluator-source.py", "evaluator_sha256"),
        ("outcomes-source.py", "outcome_source_sha256"),
      ]:
        assert d[key] == job_sources[archive]
      assert d["spawn_sampling"]["validation"]["accepted"]
      assert (
        d["spawn_sampling"]["validator_source_sha256"]
        == job_sources["sampling-source.py"]
      )
      identity = {
        k: d[k]
        for k in (
          "build_identity",
          "camera_protocol",
          "scene_sha256",
          "actor_layout",
          "splat_asset_limits",
          "camera_bvh_actual_groups",
        )
      }
      if shared is None:
        shared = identity
      assert identity == shared
      assert d["camera_bvh_actual_groups"] == [1, 2] and d["splat_asset_limits"] == [
        None
      ]
      path = manifest.with_name("samples.pt")
      assert sha(path) == d["samples_sha256"]
      batch = torch.load(path, map_location="cpu", weights_only=True)
      assert set(batch) == {
        "camera",
        "proprioception",
        "nominal_command",
        "candidate_command",
        "measured_twist",
        "events",
        "risk_labels",
        "risk_mask",
        "observed_steps",
        "tracking_mask",
        "candidate_tracking_mae",
        "nominal_tracking_mae",
      }
      assert set(d["predictor_inputs"]) == {
        "camera",
        "proprioception",
        "nominal_command",
        "candidate_command",
      }
      n = len(d["trace"])
      assert n == d["samples"] == d["executed_control_steps"] and n > 0
      assert all(
        t["step"] == i
        and t["alpha"] == 1
        and not t["intervention"]
        and t["prediction"] is None
        for i, t in enumerate(d["trace"])
      )
      assert batch["camera"].shape == (n, 7, 2, 48, 64)
      assert batch["proprioception"].shape == (n, 96)
      assert all(torch.isfinite(t).all() for t in batch.values())
      assert batch["risk_labels"].dtype == torch.int8
      assert batch["observed_steps"].dtype == torch.int64
      assert all(
        batch[k].dtype == torch.bool for k in ("events", "risk_mask", "tracking_mask")
      )
      assert ((batch["camera"][:, :, 1] == 0) | (batch["camera"][:, :, 1] == 1)).all()
      assert ((batch["camera"][:, :, 0] >= 0) & (batch["camera"][:, :, 0] <= 1)).all()
      assert (
        input_fingerprint(batch["camera"][0], batch["proprioception"][0])
        == d["initial_predictor_input_sha256"]
      )
      executed = torch.tensor([t["executed"] for t in d["trace"]])
      measured = torch.tensor([t["measured"] for t in d["trace"]])
      assert torch.equal(batch["candidate_command"], executed)
      assert torch.equal(batch["measured_twist"], measured)
      torch.testing.assert_close(
        executed, torch.tensor([job["candidate_command"]]).expand(n, 3)
      )
      torch.testing.assert_close(
        batch["nominal_command"], torch.tensor([plan["nominal_command"]]).expand(n, 3)
      )
      events = torch.zeros(n, 2, dtype=torch.bool)
      events[:, 0] = torch.tensor([t["obstacle_contact"] for t in d["trace"]])
      events[-1, 1] = any(
        d["termination_flags"].get(k, False)
        for k in ("fell_over", "pelvis_too_low", "nonfoot_ground_contact")
      )
      assert torch.equal(batch["events"], events) and not events[:-1].any()
      assert d["stop_reason"] in {
        "horizon",
        "robot_obstacle_contact",
        "environment_termination",
        "outside_allowed_region",
      }
      if d["stop_reason"] == "horizon":
        assert n == plan["steps"]
      for i in range(n):
        end = min(i + 50, n)
        complete = end - i == 50
        positive = events[i:end].any(0)
        expected = torch.where(positive, 1, 0 if complete else -1)
        assert torch.equal(batch["risk_labels"][i], expected)
        assert torch.equal(batch["risk_mask"][i], expected >= 0)
        assert bool(batch["tracking_mask"][i]) == complete
        assert int(batch["observed_steps"][i]) == end - i
        for label in ("nominal", "candidate"):
          target = (
            (measured[i:end] - batch[f"{label}_command"][i:end]).abs().mean(0)
            if complete
            else torch.zeros(3)
          )
          torch.testing.assert_close(
            batch[f"{label}_tracking_mae"][i], target, atol=3e-5, rtol=1e-4
          )
      group = (job["scenario"], job["reset_seed"])
      start_states[job["split"]].add(d["initial_physics_state_sha256"])
      groups[group].append(
        (d["initial_physics_state_sha256"], d["initial_predictor_input_sha256"])
      )
      t = totals[job["split"]]
      t["episodes"] += 1
      t["samples"] += n
      t["tracking_complete"] += int(batch["tracking_mask"].sum())
      for channel in range(2):
        t["event_episodes"][channel] += int(events[:, channel].any())
        if events[:, channel].any():
          hazardous_groups[job["split"]][channel].add(d["initial_physics_state_sha256"])
        for key, value in (
          ("positive_windows", 1),
          ("negative_windows", 0),
          ("unknown_windows", -1),
        ):
          t[key][channel] += int((batch["risk_labels"][:, channel] == value).sum())
      rows.append(
        {
          "id": job["id"],
          "split": job["split"],
          "samples": n,
          "candidate_vx": job["candidate_command"][0],
          "stop_reason": d["stop_reason"],
          "manifest_sha256": sha(manifest),
          "samples_sha256": d["samples_sha256"],
        }
      )
    except Exception as exc:
      frame = traceback.extract_tb(exc.__traceback__)[-1]
      issues.append(
        {
          "id": job["id"],
          "error": f"{type(exc).__name__}: {exc}",
          "failed_check": frame.line,
          "source_line": frame.lineno,
        }
      )
  expected_groups = len(plan["jobs"]) // 4
  matched = len(groups) == expected_groups and all(
    len(v) == 4 and len(set(v)) == 1 for v in groups.values()
  )
  coverage = all(
    t["tracking_complete"] > 0
    and all(
      p > 0 and neg > 0
      for p, neg in zip(t["positive_windows"], t["negative_windows"], strict=True)
    )
    for t in totals.values()
  )
  result = {
    "protocol_version": plan["protocol_version"],
    "integrity_passed": not issues and len(rows) == len(plan["jobs"]),
    "matched_starts_passed": matched,
    "split_class_coverage_passed": coverage,
    "totals": totals,
    "independent_hazardous_groups": {
      split: [len(groups) for groups in channels]
      for split, channels in hazardous_groups.items()
    },
    "unique_initial_physics_states": {
      split: len(states) for split, states in start_states.items()
    },
    "issues": issues,
    "unmatched_groups": [
      list(k) for k, v in groups.items() if len(v) != 4 or len(set(v)) != 1
    ],
    "group_checks": [
      {
        "scenario": key[0],
        "reset_seed": key[1],
        "episodes": len(values),
        "distinct_physics_states": len({v[0] for v in values}),
        "distinct_predictor_inputs": len({v[1] for v in values}),
      }
      for key, values in groups.items()
    ],
    "scope": "Baseline data readiness only; no fitting, calibrated safety or cross-scene acceptance",
  }
  split_disjoint = start_states["train"].isdisjoint(start_states["validation"])
  result["split_start_states_disjoint"] = split_disjoint
  result["baseline_data_ready"] = (
    result["integrity_passed"] and matched and split_disjoint and coverage
  )
  if reference_audit is not None:
    improved = result["unique_initial_physics_states"]["train"] > reference_audit[
      "unique_initial_physics_states"
    ]["train"] and all(
      new > old
      for new, old in zip(
        result["independent_hazardous_groups"]["train"],
        reference_audit["independent_hazardous_groups"]["train"],
        strict=True,
      )
    )
    result["training_coverage_expanded"] = improved
    result["baseline_data_ready"] &= improved
  if write_results:
    (output / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
  if rows and write_results:
    with (output / "summary.csv").open("w", newline="") as stream:
      writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
      writer.writeheader()
      writer.writerows(rows)
  return result


def main():
  if "OMP_NUM_THREADS" not in os.environ:
    torch.set_num_threads(4)
    os.environ["OMP_NUM_THREADS"] = "4"
  os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--checkpoint",
    type=Path,
    default=ROOT / "logs/rsl_rl/g1_velocity/2026-10-24_16-15-47/model_29999.pt",
  )
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--output-dir", type=Path)
  parser.add_argument("--dry-run", action="store_true")
  parser.add_argument("--audit-only", type=Path)
  parser.add_argument(
    "--protocol", choices=("baseline", "expanded-v2"), default="baseline"
  )
  parser.add_argument("--reference-bundle", type=Path)
  args = parser.parse_args()
  if args.audit_only:
    result = audit_bundle(args.audit_only.resolve())
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["baseline_data_ready"] else 1)
  checkpoint = args.checkpoint.expanduser().resolve()
  if not checkpoint.is_file():
    parser.error("Checkpoint must exist")
  reference = None
  reference_metadata = {}
  if args.protocol == "expanded-v2":
    if args.reference_bundle is None:
      parser.error("expanded-v2 requires --reference-bundle")
    reference = args.reference_bundle.expanduser().resolve()
    reference_plan = json.loads((reference / "plan.json").read_text())
    if reference_plan.get("protocol_version") != 1:
      parser.error("Reference must use the baseline protocol")
    if not audit_bundle(reference, write_results=False)["baseline_data_ready"]:
      parser.error("Reference bundle failed read-only audit")
    if (
      sha(checkpoint) != reference_plan["checkpoint_sha256"]
      or args.device != reference_plan["device"]
    ):
      parser.error("Preserve the reference checkpoint and device")
    reference_metadata = {
      "reference_bundle": str(reference),
      "reference_plan_sha256": sha(reference / "plan.json"),
      "validation_sha256": {
        job["id"]: {
          name: sha(reference / job["id"] / name)
          for name in ("manifest.json", "samples.pt")
        }
        for job in reference_plan["jobs"]
        if job["split"] == "validation"
      },
    }
  elif args.reference_bundle is not None:
    parser.error("--reference-bundle requires expanded-v2")
  if args.output_dir is None:
    parent = ROOT / "artifacts/p10-safety-data"
    parent.mkdir(parents=True, exist_ok=True)
    prefix = "expanded-outcomes-" if reference is not None else "matched-outcomes-"
    output = Path(tempfile.mkdtemp(prefix=prefix, dir=parent))
  else:
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
  plan = {
    **build_plan(args.protocol),
    **reference_metadata,
    "checkpoint": str(checkpoint),
    "checkpoint_sha256": sha(checkpoint),
    "device": args.device,
  }
  for source, destination in [
    (COLLECTOR, "collector-source.py"),
    (
      Path("scripts/benchmarks/evaluate_safe_velocity_closed_loop.py"),
      "evaluator-source.py",
    ),
    (
      Path(inspect.getfile(execution_outcome_targets)),
      "outcomes-source.py",
    ),
    (
      Path(inspect.getfile(SafeVelocitySpawnValidator)),
      "sampling-source.py",
    ),
    (Path(__file__), "protocol-source.py"),
  ]:
    shutil.copyfile(ROOT / source, output / destination)
  (output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
  train_jobs = [j for j in plan["jobs"] if j["split"] == "train"]
  print(
    f"Matched outcomes: {output}; {len(train_jobs)} train + 12 validation; test excluded",
    flush=True,
  )
  if args.dry_run:
    print("Dry run: plan only; no collection or model fitting")
    return
  errors = 0
  if reference is not None:
    for job in plan["jobs"]:
      if job["split"] == "validation":
        shutil.copytree(reference / job["id"], output / job["id"])
  collection_jobs = train_jobs if reference is not None else plan["jobs"]
  for index, job in enumerate(collection_jobs, 1):
    print(f"[{index}/{len(collection_jobs)}] {job['id']}", flush=True)
    with (output / f"{job['id']}.log").open("w") as log:
      status = subprocess.run(
        collector_command(job, plan, output),
        cwd=ROOT,
        stdout=log,
        stderr=subprocess.STDOUT,
        check=False,
      )
    errors += status.returncode != 0
    if status.returncode:
      print(
        f"Execution error: {job['id']}; retaining output and continuing", flush=True
      )
  result = audit_bundle(output)
  print(
    f"Reports: {output}; execution errors: {errors}; baseline_data_ready={result['baseline_data_ready']}. No model fitting."
  )
  raise SystemExit(0 if errors == 0 and result["baseline_data_ready"] else 1)


if __name__ == "__main__":
  main()
