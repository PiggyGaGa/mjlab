"""Freeze and audit train-only same-state candidate branches, without fitting."""

from __future__ import annotations

import argparse
import inspect
import json
import os
import shutil
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

import torch
from collect_safe_velocity_execution_data import sample_candidate
from run_matched_execution_outcomes import ROOT

from mjlab.tasks.depth_vision.branching import (
  BRANCHED_SCHEMA,
  PHYSICS_FIELDS,
  first_horizon_targets,
  tree_digest,
)
from mjlab.tasks.depth_vision.config.g1.sampling import SafeVelocitySpawnValidator
from mjlab.tasks.depth_vision.fork_state import ExecutorFork
from mjlab.tasks.depth_vision.outcomes import execution_outcome_targets
from mjlab.tasks.depth_vision.risk import file_sha256

COLLECTOR = ROOT / "scripts/benchmarks/collect_branched_execution_outcomes.py"


def branch_directory(output, job):
  return (
    output
    / f"{job['scenario']}-reset{job['seed']}-anchor{job['anchor_step']}"
    / f"candidate{job['candidate_index']}"
  )


def pilot_jobs():
  jobs = []
  for scenario in ("left_open", "both_open"):
    for anchor in (50, 150):
      for index in range(4):
        candidate_seed = 5000 + len(jobs)
        candidate, _ = sample_candidate(
          40, candidate_seed, [index * 0.175, (index + 1) * 0.175]
        )
        jobs.append(
          {
            "id": f"{scenario}-reset40-anchor{anchor}-candidate{index}",
            "scenario": scenario,
            "seed": 40,
            "anchor_step": anchor,
            "candidate_index": index,
            "candidate_seed": candidate_seed,
            "candidate_command": candidate,
          }
        )
  return jobs


def audit(output):
  plan = json.loads((output / "plan.json").read_text())
  if plan["jobs"] != pilot_jobs() or plan["schema"] != BRANCHED_SCHEMA:
    raise ValueError("Pilot jobs differ from frozen train-only protocol")
  if plan["prefix_command"] != [0.5, 0, 0] or plan["horizon_steps"] != 50:
    raise ValueError("Pilot prefix/horizon changed")
  assert file_sha256(Path(plan["checkpoint"])) == plan["checkpoint_sha256"]
  for index, (path, digest) in enumerate(plan["sources"].items()):
    assert file_sha256(output / f"source-{index}-{Path(path).name}") == digest
  issues, groups = [], defaultdict(list)
  common_identity = None
  for job in plan["jobs"]:
    try:
      directory = branch_directory(output, job)
      report = json.loads((directory / "manifest.json").read_text())
      assert report["status"] in {"complete", "unavailable"}
      assert report["collection_valid"] and not report["usable_for_training"]
      assert report["dataset_type"] == BRANCHED_SCHEMA and report["split"] == "train"
      assert report["fork_method"] == "in_place_supported_executor_v1"
      assert (
        report["seed"] == job["seed"] and report["scenario"]["id"] == job["scenario"]
      )
      assert (
        report["anchor_step"] == job["anchor_step"] and report["horizon_steps"] == 50
      )
      assert report["candidate_command"] == job["candidate_command"]
      assert report["prefix_command"] == plan["prefix_command"]
      assert report["device"] == plan["device"] and report["num_envs"] == 1
      assert not report["auto_reset"]
      assert (
        report["mode"] == "nominal"
        and report["command_source"] == "external_actor_profile"
      )
      assert report["locomotion_checkpoint"]["sha256"] == plan["checkpoint_sha256"]
      assert report["collector_sha256"] == plan["sources"][str(COLLECTOR)]
      assert (
        report["branching_sha256"]
        == plan["sources"][inspect.getfile(first_horizon_targets)]
      )
      assert report["snapshot_sha256"] == plan["sources"][inspect.getfile(ExecutorFork)]
      assert report["camera_bvh_actual_groups"] == [1, 2]
      assert report["spawn_sampling"]["validation"]["accepted"]
      identity = {
        k: report[k]
        for k in (
          "build_identity",
          "scene_sha256",
          "camera_protocol",
          "actor_command_slice",
          "splat_asset_limits",
        )
      }
      if common_identity is None:
        common_identity = identity
      assert identity == common_identity
      trace = report["trace"]
      assert all(row["step"] == index for index, row in enumerate(trace))
      assert all(
        not row["intervention"] and row["alpha"] == 1 and row["prediction"] is None
        for row in trace
      )
      assert report["stop_reason"] in {
        "horizon",
        "robot_obstacle_contact",
        "environment_termination",
        "outside_allowed_region",
      }
      for row in trace[: job["anchor_step"]]:
        torch.testing.assert_close(
          torch.tensor(row["executed"]), torch.tensor(plan["prefix_command"])
        )
      group = (job["scenario"], job["seed"], job["anchor_step"])
      if not report["branch_reached"]:
        assert len(trace) <= job["anchor_step"]
        assert (
          report["status"] == "unavailable" and not (directory / "samples.pt").exists()
        )
        groups[group].append(
          {
            "reachable": False,
            "prefix": report["prefix_input_sha256"],
            "stop": report["stop_reason"],
          }
        )
        continue
      assert report["status"] == "complete" and report["samples"] == 1
      assert file_sha256(directory / "fork.pt") == report["fork_file_sha256"]
      fork = torch.load(directory / "fork.pt", map_location="cpu", weights_only=True)
      assert set(fork) == {
        "physics",
        "visible",
        "observation_memory",
        "control",
        "contact_memory",
        "rng",
      }
      assert set(fork["physics"]) == set(PHYSICS_FIELDS)
      assert tree_digest(fork) == report["fork_sha256"]
      assert {key: tree_digest(value) for key, value in fork.items()} == report[
        "fork_components"
      ]
      assert file_sha256(directory / "samples.pt") == report["samples_sha256"]
      batch = torch.load(
        directory / "samples.pt", map_location="cpu", weights_only=True
      )
      assert batch["camera"].shape == (1, 7, 2, 48, 64)
      assert batch["proprioception"].shape == (1, 96)
      assert torch.equal(batch["camera"], fork["visible"]["camera"].half())
      assert torch.equal(batch["proprioception"], fork["visible"]["proprioception"])
      torch.testing.assert_close(
        batch["candidate_command"], torch.tensor([job["candidate_command"]])
      )
      torch.testing.assert_close(
        batch["nominal_command"], torch.tensor([plan["prefix_command"]])
      )
      suffix = trace[job["anchor_step"] :]
      assert len(suffix) == report["executed_branch_steps"] <= 50
      for row in suffix:
        torch.testing.assert_close(
          torch.tensor(row["executed"]), batch["candidate_command"][0]
        )
      if report["stop_reason"] == "horizon":
        assert len(suffix) == 50
      expected = first_horizon_targets(
        suffix, report["termination_flags"], plan["prefix_command"], 50
      )
      for key, value in expected.items():
        torch.testing.assert_close(batch[key], value)
      groups[group].append(
        {
          "reachable": True,
          "prefix": report["prefix_input_sha256"],
          "fork": report["fork_sha256"],
          "components": report["fork_components"],
          "risk_labels": batch["risk_labels"][0].tolist(),
        }
      )
    except Exception as exc:
      issues.append({"id": job["id"], "error": f"{type(exc).__name__}: {exc}"})
  summaries = []
  for key, rows in groups.items():
    reachable = all(row["reachable"] for row in rows)
    matched = (
      len(rows) == 4
      and len({r["reachable"] for r in rows}) == 1
      and len({r["prefix"] for r in rows}) == 1
    )
    matched &= len({r.get("fork", r.get("stop")) for r in rows}) == 1
    summaries.append(
      {
        "group": list(key),
        "reachable": reachable,
        "matched": matched,
        "contrasts": [
          reachable and matched and {0, 1} <= {r["risk_labels"][c] for r in rows}
          for c in range(2)
        ],
        "rows": rows,
      }
    )
  result = {
    "integrity_passed": not issues,
    "audit_implementation_sha256": file_sha256(Path(__file__)),
    "issues": issues,
    "groups": summaries,
    "reachable_groups": sum(row["reachable"] for row in summaries),
    "unavailable_groups": sum(not row["reachable"] for row in summaries),
    "matched_groups": sum(row["matched"] for row in summaries),
    "contrast_groups_per_channel": [
      sum(row["contrasts"][c] for row in summaries) for c in range(2)
    ],
    "scope": "Train-only in-place fork pilot; no fitting, test data or safety acceptance",
  }
  result["collection_proof_passed"] = (
    not issues
    and len(summaries) == 4
    and all(row["matched"] for row in summaries)
    and result["reachable_groups"] > 0
  )
  (output / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
  return result


def main():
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
  args = parser.parse_args()
  if args.audit_only:
    result = audit(args.audit_only.resolve())
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["collection_proof_passed"] else 1)
  parent = ROOT / "artifacts/p10-safety-data"
  parent.mkdir(parents=True, exist_ok=True)
  output = (
    args.output_dir.resolve()
    if args.output_dir
    else Path(tempfile.mkdtemp(prefix="branched-pilot-", dir=parent))
  )
  if args.output_dir:
    output.mkdir(parents=True, exist_ok=False)
  sources = [
    Path(__file__),
    COLLECTOR,
    ROOT / "scripts/benchmarks/evaluate_safe_velocity_closed_loop.py",
    ROOT / "scripts/benchmarks/collect_safe_velocity_execution_data.py",
    Path(inspect.getfile(first_horizon_targets)),
    Path(inspect.getfile(SafeVelocitySpawnValidator)),
    Path(inspect.getfile(execution_outcome_targets)),
    Path(inspect.getfile(ExecutorFork)),
  ]
  plan = {
    "schema": BRANCHED_SCHEMA,
    "jobs": pilot_jobs(),
    "checkpoint": str(args.checkpoint.expanduser().resolve()),
    "checkpoint_sha256": file_sha256(args.checkpoint),
    "device": args.device,
    "prefix_command": [0.5, 0, 0],
    "horizon_steps": 50,
    "sources": {str(path): file_sha256(path) for path in sources},
  }
  (output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
  for index, path in enumerate(sources):
    shutil.copyfile(path, output / f"source-{index}-{path.name}")
  print(f"Branched pilot: {output}", flush=True)
  if args.dry_run:
    print("Plan only; no simulation or fitting")
    return
  errors = 0
  for job in plan["jobs"]:
    if job["candidate_index"] != 0:
      continue
    assert all(file_sha256(Path(p)) == digest for p, digest in plan["sources"].items())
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
      str(job["seed"]),
      "--anchor-step",
      str(job["anchor_step"]),
      "--candidate-commands",
      *(
        str(v)
        for other in plan["jobs"]
        if (other["scenario"], other["anchor_step"])
        == (job["scenario"], job["anchor_step"])
        for v in other["candidate_command"]
      ),
      "--device",
      args.device,
      "--output-dir",
      str(branch_directory(output, job).parent),
    ]
    print(job["id"], flush=True)
    with (output / f"{job['id']}.log").open("w") as log:
      result = subprocess.run(
        command,
        cwd=ROOT,
        env={**os.environ, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "4")},
        stdout=log,
        stderr=subprocess.STDOUT,
      )
    errors += result.returncode != 0
  result = audit(output)
  print(
    f"Branched pilot: {output}; errors={errors}; collection_proof_passed={result['collection_proof_passed']}; contrasts={result['contrast_groups_per_channel']}"
  )
  raise SystemExit(0 if not errors and result["collection_proof_passed"] else 1)


if __name__ == "__main__":
  main()
