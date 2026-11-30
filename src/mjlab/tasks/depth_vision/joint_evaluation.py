"""Observational risk monitoring and fixed closed-loop engineering checks."""

from __future__ import annotations

from typing import Any

import torch


class PassiveRiskMonitor:
  """Read cloned visible inputs; never supply commands to the frozen actor."""

  def __init__(self, model):
    self.model = model.eval()
    self.rows: list[dict[str, Any]] = []

  @torch.no_grad()
  def observe(self, step, observations, nominal, executed, location):
    if step != len(self.rows):
      raise ValueError("Monitor steps must be consecutive")
    actor = observations["actor"]
    proprio = torch.cat((actor[:, : location.start], actor[:, location.stop :]), -1)
    prediction = self.model(
      observations["camera"].float().clone(),
      proprio.float().clone(),
      nominal.float().clone(),
      executed.float().clone(),
    )
    if not all(torch.isfinite(value).all() for value in prediction.values()):
      raise RuntimeError("Nonfinite passive risk prediction")
    self.rows.append(
      {
        "step": step,
        "risk_probability": prediction["risk_logits"][0].sigmoid().cpu().tolist(),
        "tracking_mae": prediction["tracking_mae"][0].cpu().tolist(),
      }
    )

  def finish(self, executed_steps):
    if executed_steps > len(self.rows):
      raise ValueError("Missing pre-action monitor inputs")
    return {
      "role": "passive_only_no_command_authority",
      "scope": "Held-candidate estimates along changing commands; no accuracy/calibration claim",
      "captured_but_unexecuted": len(self.rows) - executed_steps,
      "trace": self.rows[:executed_steps],
    }


def joint_checks(report):
  """Fixed before the matrix: checks do not alter commands or select weights."""
  trace = report.get("trace", [])
  if not trace:
    return {"complete": False, "healthy": False, "issued_tracking": False}
  measured = torch.tensor([row["measured"] for row in trace], dtype=torch.float64)
  executed = torch.tensor([row["executed"] for row in trace], dtype=torch.float64)
  finite = bool(torch.isfinite(measured).all() and torch.isfinite(executed).all())
  mae = (measured - executed).abs().mean(0)
  unhealthy = any(
    report.get("termination_flags", {}).get(key, False)
    for key in ("fell_over", "pelvis_too_low", "nonfoot_ground_contact")
  )
  return {
    "complete": report["stop_reason"] == "horizon"
    and len(trace) == report["requested_steps"],
    "healthy": finite
    and not unhealthy
    and not any(row["obstacle_contact"] for row in trace),
    "issued_tracking": finite
    and bool((mae <= mae.new_tensor([0.10, 0.10, 0.20])).all()),
    "issued_command_mae_vx_vy_wz": mae.tolist(),
  }


def joint_matrix_verdict(reports):
  """Require healthy tracking and free-space progress, not zero contacts alone."""
  students = {
    name: reports[(name, "student")]
    for name in ("free", "left_open", "both_open", "right_open")
  }
  nominal = reports[("free", "nominal")]
  reference = nominal["metrics"]["net_planar_displacement_m"]
  free = students["free"]
  ratio = (
    free["metrics"]["net_planar_displacement_m"] / reference if reference > 0 else None
  )
  checks = {name: joint_checks(report) for name, report in students.items()}
  nominal_checks = joint_checks(nominal)
  reference_valid = (
    all(nominal_checks[key] for key in ("complete", "healthy", "issued_tracking"))
    and reference > 0
  )
  free_progress = (
    ratio is not None and ratio >= 0.90 and free["metrics"]["mean_alpha"] >= 0.90
  )
  return {
    "student_checks": checks,
    "free_nominal_reference_valid": reference_valid,
    "free_displacement_ratio": ratio,
    "free_progress_and_command_retention": free_progress,
    "joint_acceptance_passed": reference_valid
    and free_progress
    and all(
      all(row[key] for key in ("complete", "healthy", "issued_tracking"))
      for row in checks.values()
    ),
    "scope": "Seed42 same-scene stage1 engineering acceptance; not transfer/calibration",
  }
