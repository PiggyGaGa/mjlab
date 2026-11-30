"""Run Student/nominal control with a strictly passive execution-risk monitor."""

import argparse
import json
from pathlib import Path

import torch
from evaluate_safe_velocity_closed_loop import rollout, run, sha

from mjlab.tasks.depth_vision.joint_evaluation import PassiveRiskMonitor, joint_checks
from mjlab.tasks.depth_vision.risk import (
  EXECUTION_RISK_MODEL_TYPE,
  EXECUTION_RISK_MODEL_VERSION,
  ExecutionRiskModel,
)
from mjlab.tasks.velocity.config.g1.safe_velocity_scenarios import (
  SAFE_VELOCITY_SCENARIO_CATALOG,
)


def evaluate(args, report):
  if SAFE_VELOCITY_SCENARIO_CATALOG.scenario(args.scenario).split == "test":
    raise ValueError("Stage1 excludes held-out test scenarios")
  saved = torch.load(args.risk_model, map_location=args.device, weights_only=True)
  if (
    saved["model_type"] != EXECUTION_RISK_MODEL_TYPE
    or saved["model_version"] != EXECUTION_RISK_MODEL_VERSION
  ):
    raise ValueError("Unexpected risk monitor checkpoint")
  risk = ExecutionRiskModel(**saved["model_config"])
  if risk.input_ablation != "full":
    raise ValueError("Stage1 freezes the full-input risk monitor")
  risk.load_state_dict(saved["model"], strict=True)
  risk.to(args.device).eval()
  monitor = PassiveRiskMonitor(risk)
  digest = sha(args.risk_model)

  def driver(env, wrapped, policy, mode, student, rule, steps, result, **kwargs):
    def observe(step, obs, executed, location):
      monitor.observe(
        step, obs, env.command_manager.get_command("twist"), executed, location
      )

    kwargs["transition_observer"] = observe
    rollout(env, wrapped, policy, mode, student, rule, steps, result, **kwargs)
    result["risk_monitor"] = {
      **monitor.finish(len(result["trace"])),
      "checkpoint_sha256": digest,
      "epoch": saved["epoch"],
    }

  run(args, report, rollout_driver=driver)
  if sha(args.risk_model) != digest:
    raise RuntimeError("Risk monitor weights changed during rollout")
  report["joint_checks"] = joint_checks(report)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", type=Path, required=True)
  parser.add_argument("--student", type=Path)
  parser.add_argument("--risk-model", type=Path, required=True)
  parser.add_argument("--mode", choices=("nominal", "student"), required=True)
  parser.add_argument(
    "--scenario",
    choices=("free", "left_open", "both_open", "right_open"),
    required=True,
  )
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--steps", type=int, default=500)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args()
  if (
    args.steps < 1
    or args.output.exists()
    or ((args.mode == "student") != (args.student is not None))
  ):
    parser.error(
      "Positive steps, fresh output and Student weights only in Student mode required"
    )
  for name in ("checkpoint", "risk_model", "student"):
    path = getattr(args, name)
    if path is not None:
      path = path.expanduser().resolve()
      if not path.is_file():
        parser.error(f"Missing {name}: {path}")
      setattr(args, name, path)
  args.output.parent.mkdir(parents=True, exist_ok=True)
  report = {
    "status": "running",
    "scope": "Joint stage1; Student controls, risk model monitors",
  }
  try:
    evaluate(args, report)
    report["status"] = "complete"
  except Exception as exc:
    report.update(status="error", error=f"{type(exc).__name__}: {exc}")
    raise
  finally:
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
  print(
    f"Joint report: {args.output}; stop={report['stop_reason']}; checks={report['joint_checks']}"
  )


if __name__ == "__main__":
  main()
