"""Collect actual candidate-command outcomes, without a distance-rule teacher."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
from pathlib import Path

import torch
from evaluate_safe_velocity_closed_loop import build_config, run, sha

from mjlab.tasks.depth_vision.config.g1.sampling import (
  SafeVelocitySpawnSamplingCfg,
  accept_randomized_spawn,
)
from mjlab.tasks.depth_vision.outcomes import (
  EXECUTION_OUTCOME_SCHEMA_VERSION,
  execution_outcome_targets,
)
from mjlab.tasks.velocity.config.g1.safe_velocity_scenarios import (
  SAFE_VELOCITY_SCENARIO_CATALOG,
)


class ExecutionSamples:
  """Copy pre-action visible inputs; privileged targets are assembled separately."""

  def __init__(self):
    self.camera = []
    self.proprioception = []
    self.candidate = []

  def observe(self, step, observations, command, location):
    if step != len(self.camera):
      raise ValueError("Execution samples must stay in one consecutive episode")
    actor = observations["actor"]
    proprio = torch.cat((actor[:, : location.start], actor[:, location.stop :]), -1)
    self.camera.append(observations["camera"][0].detach().cpu().half().clone())
    self.proprioception.append(proprio[0].detach().cpu().float().clone())
    self.candidate.append(command[0].detach().cpu().float().clone())

  def assemble(self, report, nominal, horizon_steps):
    trace = report.get("trace", [])
    n = len(trace)
    if n < 1 or n > len(self.camera):
      raise ValueError("No aligned executed transitions to label")
    candidate = torch.stack(self.candidate[:n])
    executed = torch.tensor([t["executed"] for t in trace])
    if not torch.equal(candidate, executed):
      raise ValueError("Captured candidate differs from executed actor command")
    desired = torch.tensor(nominal).expand(n, 3).clone()
    measured = torch.tensor([t["measured"] for t in trace])
    events = torch.zeros(n, 2, dtype=torch.bool)
    events[:, 0] = torch.tensor([t["obstacle_contact"] for t in trace])
    # These task terms describe physical instability. Other stops are censoring,
    # including bounds, timeouts and unclassified termination names.
    events[-1, 1] = any(
      report.get("termination_flags", {}).get(name, False)
      for name in ("fell_over", "pelvis_too_low", "nonfoot_ground_contact")
    )
    return {
      "camera": torch.stack(self.camera[:n]),
      "proprioception": torch.stack(self.proprioception[:n]),
      "nominal_command": desired,
      "candidate_command": candidate,
      "measured_twist": measured,
      "events": events,
      **execution_outcome_targets(candidate, desired, measured, events, horizon_steps),
    }


def input_fingerprint(*tensors: torch.Tensor) -> str:
  """Fingerprint captured values for matched-start auditing, not model inputs."""
  digest = hashlib.sha256()
  for tensor in tensors:
    value = tensor.detach().cpu().contiguous()
    digest.update(str((str(value.dtype), tuple(value.shape))).encode())
    digest.update(value.numpy().tobytes())
  return digest.hexdigest()


def sample_candidate(
  reset_seed, candidate_seed=None, vx_range=(0.0, 0.7), explicit=None
):
  """Use a local generator so candidate sampling never advances reset/camera RNG."""
  if (
    len(vx_range) != 2
    or not all(math.isfinite(v) for v in vx_range)
    or vx_range[0] >= vx_range[1]
  ):
    raise ValueError("Candidate vx range must be finite and increasing")
  if explicit is not None:
    if candidate_seed is not None or tuple(vx_range) != (0.0, 0.7):
      raise ValueError("Explicit candidates cannot also specify sampling options")
    if len(explicit) != 3 or not all(math.isfinite(v) for v in explicit):
      raise ValueError("Candidate command must contain three finite values")
    return list(explicit), {"mode": "explicit", "seed": None, "vx_range": None}
  seed = reset_seed if candidate_seed is None else candidate_seed
  generator = torch.Generator().manual_seed(seed)
  vx = vx_range[0] + float(torch.rand((), generator=generator)) * (
    vx_range[1] - vx_range[0]
  )
  return [vx, 0.0, 0.0], {
    "mode": "uniform_forward",
    "seed": seed,
    "vx_range": list(vx_range),
    "seed_source": "legacy_reset_seed" if candidate_seed is None else "candidate_seed",
  }


def collect(args, report):
  scenario = SAFE_VELOCITY_SCENARIO_CATALOG.scenario(args.scenario)
  if scenario.split != "train" and not (
    scenario.split == "validation" and getattr(args, "allow_validation_scenario", False)
  ):
    raise ValueError(
      "Require train scenarios or explicit validation opt-in; test is excluded"
    )
  cfg = build_config(args.scenario, args.seed)
  dt = cfg.decimation * cfg.sim.mujoco.timestep
  horizon = round(args.horizon_s / dt)
  if horizon < 1 or not math.isclose(horizon * dt, args.horizon_s, abs_tol=1e-9):
    raise ValueError("Outcome horizon must be an integer number of control steps")
  candidate, sampling_details = sample_candidate(
    args.seed,
    getattr(args, "candidate_seed", None),
    getattr(args, "candidate_vx_range", (0.0, 0.7)),
    args.candidate_command,
  )
  if not all(math.isfinite(v) for v in [*candidate, *args.nominal_command]):
    raise ValueError("Candidate and desired commands must be finite")
  sampling = None if args.fixed_spawn else SafeVelocitySpawnSamplingCfg()
  if sampling is not None:
    cfg.events["reset_base"].params["pose_range"] = sampling.pose_range
  report.update(
    schema_version=EXECUTION_OUTCOME_SCHEMA_VERSION,
    dataset_type="command_conditioned_execution_outcomes",
    scope="Actual execution outcomes; no distance/alpha teacher or fitted rule",
    horizon_steps=horizon,
    horizon_s=args.horizon_s,
    desired_nominal_command=args.nominal_command,
    candidate_command=candidate,
    candidate_sampling_details=sampling_details,
    collection_split=scenario.split,
    candidate_sampling="explicit"
    if args.candidate_command
    else (
      f"seeded uniform vx[{sampling_details['vx_range'][0]:g},"
      f"{sampling_details['vx_range'][1]:g}]"
    ),
    predictor_inputs=[
      "camera",
      "proprioception",
      "nominal_command",
      "candidate_command",
    ],
    supervision_only=[
      "measured_twist",
      "events",
      "risk_labels",
      "candidate_tracking_mae",
      "nominal_tracking_mae",
    ],
    risk_channels=["robot_obstacle_contact", "instability"],
    unknown_risk_label=-1,
    usable_for_training=False,
    collector_sha256=sha(Path(__file__)),
    evaluator_sha256=sha(
      Path(__file__).with_name("evaluate_safe_velocity_closed_loop.py")
    ),
    outcome_source_sha256=sha(Path(inspect.getfile(execution_outcome_targets))),
  )
  samples = ExecutionSamples()

  def on_reset(env):
    if sampling is not None:
      report["spawn_sampling"] = accept_randomized_spawn(
        env, sampling, scenario.allowed_region_xy
      )
    report["initial_physics_state_sha256"] = input_fingerprint(
      env.sim.data.qpos, env.sim.data.qvel
    )
    manager = env.observation_manager
    report["actor_layout"] = {
      "terms": manager.active_terms["actor"],
      "shapes": manager.group_obs_term_dim["actor"],
      "proprioception": "actor terms in order with command removed; no world pose",
    }

  run(
    args,
    report,
    command_provider=lambda i, ref: ref.new_tensor([candidate]),
    config=cfg,
    transition_observer=samples.observe,
    reset_observer=on_reset,
  )
  batch = samples.assemble(report, args.nominal_command, horizon)
  temporary = args.output_dir / "samples.pt.tmp"
  torch.save(batch, temporary)
  temporary.replace(args.output_dir / "samples.pt")
  report.update(
    samples=len(batch["camera"]),
    samples_sha256=sha(args.output_dir / "samples.pt"),
    captured_but_unexecuted=len(samples.camera) - len(batch["camera"]),
    risk_positive_per_channel=(batch["risk_labels"] == 1).sum(0).tolist(),
    risk_unknown_per_channel=(batch["risk_labels"] == -1).sum(0).tolist(),
    tracking_complete_windows=int(batch["tracking_mask"].sum()),
    initial_predictor_input_sha256=input_fingerprint(
      batch["camera"][0], batch["proprioception"][0]
    ),
    collection_valid=True,
    usable_for_training=scenario.split == "train",
    usable_for_evaluation=scenario.split == "validation",
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", type=Path, required=True)
  parser.add_argument("--scenario", required=True)
  parser.add_argument("--candidate-command", type=float, nargs=3)
  parser.add_argument("--candidate-seed", type=int)
  parser.add_argument("--candidate-vx-range", type=float, nargs=2, default=[0.0, 0.7])
  parser.add_argument("--allow-validation-scenario", action="store_true")
  parser.add_argument("--nominal-command", type=float, nargs=3, default=[0.5, 0, 0])
  parser.add_argument("--horizon-s", type=float, default=1.0)
  parser.add_argument("--steps", type=int, default=300)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--fixed-spawn", action="store_true")
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--output-dir", type=Path, required=True)
  args = parser.parse_args()
  args.checkpoint = args.checkpoint.expanduser().resolve()
  if (
    not args.checkpoint.is_file()
    or args.output_dir.exists()
    or args.steps < 1
    or not math.isfinite(args.horizon_s)
    or args.horizon_s <= 0
  ):
    parser.error("Existing checkpoint, new output, positive steps/horizon required")
  args.output_dir.mkdir(parents=True)
  args.mode, args.student = "nominal", None
  report = {"status": "running", "usable_for_training": False}
  try:
    collect(args, report)
    report["status"] = "complete"
  except (Exception, KeyboardInterrupt) as exc:
    report.update(status="error", error=f"{type(exc).__name__}: {exc}")
    raise
  finally:
    (args.output_dir / "manifest.json").write_text(
      json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
  print(f"Execution outcomes: {args.output_dir}; stop={report['stop_reason']}")


if __name__ == "__main__":
  main()
