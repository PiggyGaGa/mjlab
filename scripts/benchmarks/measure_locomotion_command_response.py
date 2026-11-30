"""Profile frozen locomotion response without a learned/handwritten safety gate."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np
import torch
from evaluate_safe_velocity_closed_loop import build_config, run, sha, summarize


def configure_support_control(cfg, support: str, record: dict) -> None:
  """Compose an experiment-only ground edit through the existing scene hook."""
  if support not in {"scene", "plane"}:
    raise ValueError("Unknown support control")
  record.update(mode=support, geom_name="ground", applied=False)
  previous = cfg.scene.spec_fn

  def edit_support(spec: mujoco.MjSpec) -> None:
    if previous is not None:
      previous(spec)
    ground = spec.geom("ground")
    if ground is None:
      raise ValueError("Support control requires the scene's named ground geom")

    def snapshot():
      return {
        "type": int(ground.type),
        **{
          name: np.asarray(getattr(ground, name)).tolist()
          for name in ("pos", "quat", "size", "friction", "solref", "solimp")
        },
        "condim": ground.condim,
        "contype": ground.contype,
        "conaffinity": ground.conaffinity,
      }

    record["before"] = snapshot()
    if support == "plane":
      if (
        ground.type != mujoco.mjtGeom.mjGEOM_BOX
        or ground.alt.type != mujoco.mjtOrientation.mjORIENTATION_QUAT
        or not np.allclose(np.abs(ground.quat), [1, 0, 0, 0], rtol=0, atol=1e-12)
      ):
        raise ValueError("Plane control requires an axis-aligned support box")
      # Keep the box's top surface and all material/contact parameters. A plane
      # is infinite: the original scenario bounds still censor the rollout.
      position = np.array(ground.pos, copy=True)
      position[2] += ground.size[2]
      ground.type = mujoco.mjtGeom.mjGEOM_PLANE
      ground.pos = position
      ground.size[:] = (0, 0, 0.01)
      record["applied"] = True
    record["after"] = snapshot()

  cfg.scene.spec_fn = edit_support


def build_profile(kind: str, command: tuple[float, float, float], dt: float):
  if len(command) != 3 or not all(math.isfinite(v) for v in command):
    raise ValueError("Command must contain three finite values")
  if not math.isfinite(dt) or dt <= 0:
    raise ValueError("Control timestep must be positive and finite")
  if kind == "constant":
    specification = [("hold", 4.0, command)]
  elif kind == "brake":
    specification = [
      ("moving", 2.0, (0.5, 0.0, 0.0)),
      ("target", 3.0, command),
      ("zero", 2.0, (0.0, 0.0, 0.0)),
    ]
  else:
    raise ValueError("Unknown response profile")
  phases = []
  start = 0
  for name, duration, target in specification:
    steps = round(duration / dt)
    if steps < 1 or not math.isclose(steps * dt, duration, abs_tol=1e-9):
      raise ValueError("Phase duration must be an integer number of control steps")
    phases.append(
      {
        "name": name,
        "command": list(target),
        "start_step": start,
        "end_step": start + steps,
        "steps": steps,
        "duration_s": duration,
      }
    )
    start += steps
  return phases


def profile_command(phases, step: int, reference: torch.Tensor) -> torch.Tensor:
  for phase in phases:
    if phase["start_step"] <= step < phase["end_step"]:
      return reference.new_tensor([phase["command"]])
  raise ValueError("Command step outside the requested profile")


def phase_metrics(trace, phases, dt: float, window_s: float = 1.0):
  window = round(window_s / dt)
  if window < 1 or not math.isclose(window * dt, window_s, abs_tol=1e-9):
    raise ValueError("Final analysis window must contain integer control steps")
  rows = []
  for phase in phases:
    samples = [r for r in trace if phase["start_step"] <= r["step"] < phase["end_step"]]
    tail_start = max(phase["start_step"], phase["end_step"] - window)
    tail = [r for r in samples if r["step"] >= tail_start]
    tail_complete = len(tail) == phase["end_step"] - tail_start
    row = {
      **phase,
      "observed_steps": len(samples),
      "phase_completed": len(samples) == phase["steps"],
      "final_window_observed": tail_complete,
      "metrics": summarize(samples, dt),
      "final_window": None,
    }
    if tail_complete:
      measured = torch.tensor([r["measured"] for r in tail], dtype=torch.float64)
      executed = torch.tensor([r["executed"] for r in tail], dtype=torch.float64)
      row["final_window"] = {
        "duration_s": len(tail) * dt,
        "command_mean_vx_vy_wz": executed.mean(0).tolist(),
        "measured_mean_vx_vy_wz": measured.mean(0).tolist(),
        "measured_std_vx_vy_wz": measured.std(0, unbiased=False).tolist(),
        "mae_vx_vy_wz": (measured - executed).abs().mean(0).tolist(),
      }
    rows.append(row)
  return rows


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", type=Path, required=True)
  parser.add_argument("--profile", choices=("constant", "brake"), required=True)
  parser.add_argument("--support", choices=("scene", "plane"), default="scene")
  parser.add_argument("--command", type=float, nargs=3, required=True)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args()
  args.checkpoint = args.checkpoint.expanduser().resolve()
  if not args.checkpoint.is_file() or args.output.exists():
    parser.error("Checkpoint must exist and output must be new")
  cfg = build_config("free", args.seed)
  dt = cfg.decimation * cfg.sim.mujoco.timestep
  try:
    phases = build_profile(args.profile, tuple(args.command), dt)
  except ValueError as exc:
    parser.error(str(exc))
  # The same frozen-actor observation boundary is used as the closed-loop gate.
  # Only its explicit command changes; other current G1 actor terms are proprio.
  args.scenario, args.mode, args.student = "free", "nominal", None
  args.steps = phases[-1]["end_step"]
  args.output.parent.mkdir(parents=True, exist_ok=True)
  report = {
    "scope": "Frozen low-level command response; no safety gate or fitted cutoff",
    "profile": args.profile,
    "phases": phases,
    "analysis_window_s": 1.0,
    "response_script_sha256": sha(Path(__file__)),
    "evaluator_sha256": sha(
      Path(__file__).with_name("evaluate_safe_velocity_closed_loop.py")
    ),
    "command_reference_note": "Env manager retains catalog command; actor command is replaced by profile before normalization",
    "status": "running",
    "support_control": {},
  }
  configure_support_control(cfg, args.support, report["support_control"])
  try:
    run(
      args,
      report,
      command_provider=lambda i, ref: profile_command(phases, i, ref),
      config=cfg,
    )
    report["status"] = "complete"
  except (Exception, KeyboardInterrupt) as exc:
    report.update(status="error", error=f"{type(exc).__name__}: {exc}")
    raise
  finally:
    report["phase_metrics"] = phase_metrics(report.get("trace", []), phases, dt)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
  print(f"Command response: {args.output}; stop={report['stop_reason']}")


if __name__ == "__main__":
  main()
