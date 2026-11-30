"""Retrain three frozen input ablations; never install a runtime safety gate."""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import torch
from run_matched_execution_outcomes import ROOT, audit_bundle

from mjlab.tasks.depth_vision.risk import (
  INPUT_ABLATIONS,
  ExecutionRiskDataset,
  ExecutionRiskModel,
  file_sha256,
  risk_metrics,
)

RECIPE = {
  "epochs": 30,
  "batch_size": 32,
  "learning_rate": 3e-4,
  "weight_decay": 1e-4,
  "seed": 0,
}
TRAINER = ROOT / "scripts/benchmarks/train_execution_risk.py"


def build_plan(bundle: Path, device: str) -> dict[str, Any]:
  return {
    "protocol_version": 1,
    "bundle": str(bundle.resolve()),
    "plan_sha256": file_sha256(bundle / "plan.json"),
    "audit_sha256": file_sha256(bundle / "audit.json"),
    "device": device,
    "recipe": RECIPE,
    "variants": list(INPUT_ABLATIONS),
    "selection": "minimum validation masked risk NLL; first epoch wins exact ties",
    "diagnostic_threshold": 0.5,
    "source_sha256": {
      str(path): file_sha256(path)
      for path in (
        TRAINER,
        Path(inspect.getfile(ExecutionRiskModel)),
        Path(inspect.getfile(audit_bundle)),
        Path(__file__),
      )
    },
    "scope": "Single-seed retrained input ablations; no test or runtime gate",
  }


def verify_frozen(plan):
  bundle = Path(plan["bundle"])
  if (
    file_sha256(bundle / "plan.json") != plan["plan_sha256"]
    or file_sha256(bundle / "audit.json") != plan["audit_sha256"]
    or any(
      file_sha256(Path(p)) != digest for p, digest in plan["source_sha256"].items()
    )
  ):
    raise ValueError("Frozen data plan/audit or experiment sources changed")


def trainer_command(plan, output, variant="full", preflight=False):
  command = [
    "uv",
    "run",
    "--no-sync",
    "python",
    str(TRAINER),
    "--bundle",
    plan["bundle"],
    "--output-dir",
    str(output),
    "--device",
    "cpu" if preflight else plan["device"],
    "--input-ablation",
    variant,
  ]
  for name, value in plan["recipe"].items():
    command.extend((f"--{name.replace('_', '-')}", str(value)))
  if preflight:
    command.append("--preflight-only")
  return command


def summarize(output: Path):
  plan = json.loads((output / "plan.json").read_text())
  verify_frozen(plan)
  if plan["variants"] != list(INPUT_ABLATIONS) or plan["recipe"] != RECIPE:
    raise ValueError("Matrix differs from the frozen protocol")
  bundle = Path(plan["bundle"])
  if not audit_bundle(bundle, write_results=False)["baseline_data_ready"]:
    raise ValueError("Fresh comparison data audit failed")
  validation = ExecutionRiskDataset(bundle, "validation")
  rows, reference_records, reference_targets = [], None, None
  for variant in plan["variants"]:
    run = output / variant
    status = json.loads((run / "status.json").read_text())
    config = json.loads((run / "config.json").read_text())
    assert status["status"] == "complete" and status["completed_epochs"] == 30
    assert config["input_ablation"] == variant
    assert config["bundle"] == plan["bundle"]
    assert config["plan_sha256"] == plan["plan_sha256"]
    assert config["submitted_audit_sha256"] == plan["audit_sha256"]
    assert config["selection"] == plan["selection"]
    assert config["diagnostic_threshold"] == 0.5
    assert all(config[k] == value for k, value in RECIPE.items())
    for name in ("trainer", "model", "audit"):
      path = {
        "trainer": TRAINER,
        "model": Path(inspect.getfile(ExecutionRiskModel)),
        "audit": Path(inspect.getfile(audit_bundle)),
      }[name]
      assert config["source_sha256"][name] == plan["source_sha256"][str(path)]
      assert file_sha256(run / f"{name}-source.py") == config["source_sha256"][name]
    history = json.loads((run / "metrics.json").read_text())
    assert [row["epoch"] for row in history] == list(range(1, 31))
    epoch = min(history, key=lambda row: row["validation"]["risk_nll"])["epoch"]
    saved = torch.load(
      run / "validation-best.pt", map_location="cpu", weights_only=True
    )
    checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    assert saved["epoch"] == checkpoint["epoch"] == epoch
    assert checkpoint["training_config"] == config
    assert checkpoint["model_config"] == config["model_config"]
    model = ExecutionRiskModel(**checkpoint["model_config"])
    assert model.input_ablation == variant
    model.load_state_dict(checkpoint["model"], strict=True)
    assert saved["records"] == config["records"]["validation"]
    assert saved["records"] == validation.records
    for key, value in saved["targets"].items():
      assert torch.equal(
        value, torch.cat([batch[key] for batch in validation.episodes])
      )
    if reference_records is None:
      reference_records, reference_targets = saved["records"], saved["targets"]
    else:
      assert reference_targets is not None
      assert saved["records"] == reference_records
      assert set(saved["targets"]) == set(reference_targets)
      assert all(
        torch.equal(value, reference_targets[k])
        for k, value in saved["targets"].items()
      )
    metrics = risk_metrics(saved["predictions"], saved["targets"])
    assert metrics == saved["metrics"] == checkpoint["validation"]
    assert metrics == history[epoch - 1]["validation"]
    rows.append(
      {
        "variant": variant,
        "selected_epoch": epoch,
        "risk_nll": metrics["risk_nll"],
        "risk_counts": [
          {k: channel[k] for k in ("known", "positive", "negative", "unknown")}
          for channel in metrics["risk"]
        ],
        "collision_misses": metrics["risk"][0]["misses"],
        "collision_false_alarms": metrics["risk"][0]["false_alarms"],
        "collision_brier": metrics["risk"][0]["brier"],
        "instability_misses": metrics["risk"][1]["misses"],
        "instability_false_alarms": metrics["risk"][1]["false_alarms"],
        "instability_brier": metrics["risk"][1]["brier"],
        "tracking_prediction_mae": metrics[
          "tracking_prediction_mae_candidate_nominal_vx_vy_wz"
        ],
        "best_sha256": file_sha256(run / "best.pt"),
      }
    )
  (output / "comparison.json").write_text(
    json.dumps(
      {
        "results": rows,
        "identical_validation_targets": True,
        "scope": "Single seed; assess input information, not safety or transfer acceptance",
      },
      indent=2,
    )
    + "\n"
  )
  with (output / "comparison.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
  return rows


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--bundle", type=Path)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--output-dir", type=Path)
  parser.add_argument("--dry-run", action="store_true")
  parser.add_argument("--summarize-only", type=Path)
  args = parser.parse_args()
  if args.summarize_only:
    print(json.dumps(summarize(args.summarize_only.resolve()), indent=2))
    return
  if args.bundle is None:
    parser.error("--bundle is required")
  bundle = args.bundle.expanduser().resolve()
  plan = build_plan(bundle, args.device)
  parent = ROOT / "artifacts/p10-safety-data"
  parent.mkdir(parents=True, exist_ok=True)
  output = (
    args.output_dir.resolve()
    if args.output_dir
    else Path(tempfile.mkdtemp(prefix="execution-risk-ablations-", dir=parent))
  )
  if args.output_dir:
    output.mkdir(parents=True, exist_ok=False)
  (output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
  for index, source in enumerate(plan["source_sha256"]):
    shutil.copyfile(source, output / f"source-{index}-{Path(source).name}")
  environment = {**os.environ}
  environment.setdefault("OMP_NUM_THREADS", "4")
  # Every matrix, including dry-run, first audits real data without making a model.
  with (output / "preflight.log").open("w") as log:
    result = subprocess.run(
      trainer_command(plan, output / "preflight", preflight=True),
      cwd=ROOT,
      env=environment,
      stdout=log,
      stderr=subprocess.STDOUT,
    )
  if result.returncode:
    raise RuntimeError(f"Data preflight failed; inspect {output / 'preflight.log'}")
  verify_frozen(plan)
  print(f"Input ablation matrix: {output}", flush=True)
  if args.dry_run:
    print("Preflight and frozen plan complete; no model fitting")
    return
  errors = []
  for variant in plan["variants"]:
    verify_frozen(plan)
    print(f"Training from scratch: {variant}", flush=True)
    with (output / f"{variant}.log").open("w") as log:
      result = subprocess.run(
        trainer_command(plan, output / variant, variant),
        cwd=ROOT,
        env=environment,
        stdout=log,
        stderr=subprocess.STDOUT,
      )
    if result.returncode:
      errors.append(variant)
  if errors:
    raise RuntimeError(f"Failed variants: {errors}; logs preserved at {output}")
  summarize(output)
  print(f"Input ablations complete: {output}; no runtime gate or test inference")


if __name__ == "__main__":
  main()
