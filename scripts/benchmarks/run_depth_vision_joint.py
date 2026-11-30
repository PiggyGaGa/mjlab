"""Frozen nominal/Student closed-loop stage1; risk predictions have no authority."""

import argparse
import csv
import inspect
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import torch
from evaluate_safe_velocity_closed_loop import sha
from evaluate_safe_velocity_closed_loop import summarize as summarize_trace
from run_matched_execution_outcomes import ROOT

from mjlab.tasks.depth_vision.config.g1.env_cfgs import (
  unitree_g1_depth_vision_execution_env_cfg,
)
from mjlab.tasks.depth_vision.joint_evaluation import joint_checks, joint_matrix_verdict
from mjlab.tasks.depth_vision.risk import ExecutionRiskModel
from mjlab.tasks.depth_vision.student import SafeVelocityVisionStudent

SCENARIOS = ("free", "left_open", "both_open", "right_open")
EVALUATOR = ROOT / "scripts/benchmarks/evaluate_depth_vision_joint.py"


def jobs():
  return [
    {"scenario": scene, "mode": mode, "id": f"{scene}-{mode}-seed42"}
    for scene in SCENARIOS
    for mode in ("nominal", "student")
  ]


def command(plan, job, output):
  result = [
    "uv",
    "run",
    "--no-sync",
    "python",
    str(EVALUATOR),
    "--checkpoint",
    plan["weights"]["actor"]["path"],
    "--risk-model",
    plan["weights"]["risk"]["path"],
    "--mode",
    job["mode"],
    "--scenario",
    job["scenario"],
    "--seed",
    "42",
    "--steps",
    "500",
    "--device",
    plan["device"],
    "--output",
    str(output / f"{job['id']}.json"),
  ]
  if job["mode"] == "student":
    result.extend(("--student", plan["weights"]["student"]["path"]))
  return result


def summarize(output):
  plan = json.loads((output / "plan.json").read_text())
  if plan["jobs"] != jobs() or plan["criteria"] != {
    "issued_mae_limits": [0.10, 0.10, 0.20],
    "min_free_progress_ratio": 0.90,
    "min_free_mean_alpha": 0.90,
    "required_steps": 500,
  }:
    raise ValueError("Joint protocol or criteria changed")
  for index, (path, digest) in enumerate(plan["sources"].items()):
    assert sha(output / f"source-{index}-{Path(path).name}") == digest
  assert all(
    sha(Path(row["path"])) == row["sha256"] for row in plan["weights"].values()
  )
  reports, rows, shared = {}, [], None
  starts = {}
  for job in plan["jobs"]:
    report = json.loads((output / f"{job['id']}.json").read_text())
    assert report["status"] == "complete"
    assert (
      report["locomotion_checkpoint"]["sha256"] == plan["weights"]["actor"]["sha256"]
    )
    assert report["scenario"]["id"] == job["scenario"] and report["mode"] == job["mode"]
    assert report["seed"] == 42 and report["requested_steps"] == 500
    assert (
      report["device"] == plan["device"]
      and not report["auto_reset"]
      and report["num_envs"] == 1
    )
    assert report["step_dt"] == 0.02 and report["camera_bvh_actual_groups"] == [1, 2]
    if job["mode"] == "student":
      assert (
        report["student_checkpoint"]["sha256"] == plan["weights"]["student"]["sha256"]
      )
    identity = {
      k: report[k]
      for k in (
        "build_identity",
        "camera_protocol",
        "scene_sha256",
        "splat_asset_limits",
      )
    }
    if shared is None:
      shared = identity
    assert identity == shared
    if job["scenario"] not in starts:
      starts[job["scenario"]] = report["initial_root_position_w"]
    assert report["initial_root_position_w"] == starts[job["scenario"]]
    monitor = report["risk_monitor"]
    assert monitor["role"] == "passive_only_no_command_authority"
    assert monitor["checkpoint_sha256"] == plan["weights"]["risk"]["sha256"]
    trace = report["trace"]
    assert len(trace) == report["executed_control_steps"] == len(monitor["trace"])
    for i, (row, risk) in enumerate(zip(trace, monitor["trace"], strict=True)):
      assert row["step"] == risk["step"] == i
      assert all(
        torch.isfinite(torch.tensor(row[k])).all()
        for k in ("measured", "executed", "nominal", "position_w")
      )
      assert torch.isfinite(torch.tensor(risk["tracking_mae"])).all()
      assert all(0 <= p <= 1 for p in risk["risk_probability"])
      alpha = row["prediction"][2] if job["mode"] == "student" else 1.0
      assert alpha == row["alpha"]
      torch.testing.assert_close(
        torch.tensor(row["executed"]), torch.tensor(row["nominal"]) * alpha
      )
    assert joint_checks(report) == report["joint_checks"]
    assert all(
      value == report["metrics"][key]
      for key, value in summarize_trace(trace, 0.02).items()
    )
    displacement = (
      torch.tensor(trace[-1]["position_w"])[:2]
      - torch.tensor(report["initial_root_position_w"])[:2]
    ).norm()
    assert (
      abs(float(displacement) - report["metrics"]["net_planar_displacement_m"]) < 1e-6
    )
    reports[job["scenario"], job["mode"]] = report
    rows.append(
      {
        "id": job["id"],
        "steps": len(trace),
        "stop_reason": report["stop_reason"],
        **joint_checks(report),
        "nominal_mae": report["metrics"]["nominal_command_mae_vx_vy_wz"],
        "mean_alpha": report["metrics"]["mean_alpha"],
        "displacement_m": report["metrics"]["net_planar_displacement_m"],
      }
    )
  verdict = joint_matrix_verdict(reports)
  verdict.update(
    integrity_passed=True,
    report_rows=rows,
    audit_implementation_sha256=sha(Path(__file__)),
  )
  (output / "acceptance.json").write_text(json.dumps(verdict, indent=2) + "\n")
  with (output / "summary.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
  return verdict


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--output-dir", type=Path)
  parser.add_argument("--dry-run", action="store_true")
  parser.add_argument("--summarize-only", type=Path)
  args = parser.parse_args()
  if args.summarize_only:
    print(json.dumps(summarize(args.summarize_only.resolve()), indent=2))
    return
  parent = ROOT / "artifacts/p10-safety-data"
  weights = {
    "actor": ROOT / "logs/rsl_rl/g1_velocity/2026-10-24_16-15-47/model_29999.pt",
    "student": parent / "recent-dropout-baseline-1kSKB5Oh/model/best.pt",
    "risk": parent / "execution-risk-ablations-a4d8sw6s/full/best.pt",
  }
  sources = [
    Path(__file__),
    EVALUATOR,
    ROOT / "scripts/benchmarks/evaluate_safe_velocity_closed_loop.py",
    Path(inspect.getfile(joint_checks)),
    Path(inspect.getfile(ExecutionRiskModel)),
    Path(inspect.getfile(SafeVelocityVisionStudent)),
    Path(inspect.getfile(unitree_g1_depth_vision_execution_env_cfg)),
  ]
  plan = {
    "schema": "depth_vision_joint_stage1",
    "jobs": jobs(),
    "device": args.device,
    "weights": {k: {"path": str(p), "sha256": sha(p)} for k, p in weights.items()},
    "sources": {str(p): sha(p) for p in sources},
    "criteria": {
      "issued_mae_limits": [0.10, 0.10, 0.20],
      "min_free_progress_ratio": 0.90,
      "min_free_mean_alpha": 0.90,
      "required_steps": 500,
    },
  }
  parent.mkdir(parents=True, exist_ok=True)
  output = (
    args.output_dir.resolve()
    if args.output_dir
    else Path(tempfile.mkdtemp(prefix="joint-acceptance-", dir=parent))
  )
  if args.output_dir:
    output.mkdir(parents=True, exist_ok=False)
  (output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
  for i, path in enumerate(sources):
    shutil.copyfile(path, output / f"source-{i}-{path.name}")
  print(f"Joint stage1: {output}", flush=True)
  if args.dry_run:
    print("Frozen plan only; no inference or rollout")
    return
  errors = 0
  for job in plan["jobs"]:
    assert all(sha(Path(p)) == digest for p, digest in plan["sources"].items())
    print(job["id"], flush=True)
    with (output / f"{job['id']}.log").open("w") as log:
      status = subprocess.run(
        command(plan, job, output),
        cwd=ROOT,
        env={**os.environ, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "4")},
        stdout=log,
        stderr=subprocess.STDOUT,
      )
    errors += status.returncode != 0
  if errors:
    raise RuntimeError(f"Joint execution errors={errors}; logs at {output}")
  verdict = summarize(output)
  print(
    f"Joint stage1: {output}; execution_errors=0; joint_acceptance_passed={verdict['joint_acceptance_passed']}"
  )


if __name__ == "__main__":
  main()
