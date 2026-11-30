"""Execute one actual candidate after a seeded prefix; save exact replay evidence."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path

import torch
from collect_safe_velocity_execution_data import ExecutionSamples, input_fingerprint
from evaluate_safe_velocity_closed_loop import (
  build_config,
  command_slice,
  rollout,
  run,
  sha,
)

from mjlab.rl.config import RslRlOnPolicyRunnerCfg
from mjlab.tasks.depth_vision.branching import (
  BRANCHED_SCHEMA,
  executor_evidence,
  first_horizon_targets,
  tree_digest,
)
from mjlab.tasks.depth_vision.config.g1.sampling import (
  SafeVelocitySpawnSamplingCfg,
  accept_randomized_spawn,
)
from mjlab.tasks.depth_vision.fork_state import ExecutorFork
from mjlab.tasks.registry import load_rl_cfg
from mjlab.tasks.velocity.config.g1.safe_velocity import (
  SAFE_VELOCITY_DEPTH_STOP_TASK_ID,
)
from mjlab.tasks.velocity.config.g1.safe_velocity_scenarios import (
  SAFE_VELOCITY_SCENARIO_CATALOG,
)


def collect(args, report):
  scenario = SAFE_VELOCITY_SCENARIO_CATALOG.scenario(args.scenario)
  if scenario.split != "train":
    raise ValueError(
      "Branched pilot requires train scenarios; validation/test excluded"
    )
  agent = load_rl_cfg(SAFE_VELOCITY_DEPTH_STOP_TASK_ID)
  if (
    not isinstance(agent, RslRlOnPolicyRunnerCfg)
    or agent.actor.class_name != "MLPModel"
  ):
    raise ValueError("Replay requires the supported stateless MLP actor")
  cfg = build_config(args.scenario, args.seed)
  if any(event.mode not in {"reset", "startup"} for event in cfg.events.values()):
    raise ValueError("State forks require a fixed model: no interval events")
  sampling = SafeVelocitySpawnSamplingCfg()
  cfg.events["reset_base"].params["pose_range"] = sampling.pose_range
  args.steps = args.anchor_step + args.horizon_steps
  args.mode, args.student = "nominal", None
  report.update(
    dataset_type=BRANCHED_SCHEMA,
    split="train",
    anchor_step=args.anchor_step,
    horizon_steps=args.horizon_steps,
    prefix_command=args.prefix_command,
    candidate_command=args.candidate_command,
    nominal_command=args.prefix_command,
    usable_for_training=False,
    collector_sha256=sha(Path(__file__)),
    branching_sha256=sha(Path(inspect.getfile(executor_evidence))),
    fork_method="in_place_supported_executor_v1",
  )
  prefix = hashlib.sha256()
  environment = None

  def reset(env):
    nonlocal environment
    environment = env
    report["spawn_sampling"] = accept_randomized_spawn(
      env, sampling, scenario.allowed_region_xy
    )

  def observe(step, obs, command, location):
    assert environment is not None
    if step < args.anchor_step:
      prefix.update(
        input_fingerprint(
          environment.sim.data.qpos,
          environment.sim.data.qvel,
          obs["actor"],
          obs["camera"],
        ).encode()
      )

  def driver(env, wrapped, policy, mode, student, rule, steps, base, **kwargs):
    del steps, kwargs
    rollout(
      env,
      wrapped,
      policy,
      mode,
      student,
      rule,
      args.anchor_step,
      base,
      command_provider=lambda i, ref: ref.new_tensor([args.prefix_command]),
      transition_observer=observe,
    )
    prefix_trace = list(base["trace"])
    reached = len(prefix_trace) == args.anchor_step and base["stop_reason"] == "horizon"
    base["prefix_input_sha256"] = prefix.hexdigest()
    base["branch_reached"] = reached
    snapshot = None
    initial = None
    if reached:
      initial = executor_evidence(
        env, wrapped.get_observations(), command_slice(env.observation_manager)
      )
      snapshot = ExecutorFork.capture(env)
    statuses = []
    for index, candidate in enumerate(args.candidate_commands):
      directory = args.output_dir / f"candidate{index}"
      directory.mkdir()
      branch = {
        **base,
        "candidate_command": candidate,
        "collector_sha256": sha(Path(__file__)),
        "snapshot_sha256": sha(Path(inspect.getfile(ExecutorFork))),
      }
      if not reached:
        branch.update(status="unavailable", collection_valid=True)
      else:
        assert snapshot is not None and initial is not None
        snapshot.restore()
        restored = executor_evidence(
          env, wrapped.get_observations(), command_slice(env.observation_manager)
        )
        if tree_digest(restored) != tree_digest(initial):
          differences = [
            key
            for key in initial
            if tree_digest(initial[key]) != tree_digest(restored[key])
          ]
          raise RuntimeError(f"Fork restore mismatch: {differences}")
        torch.save(restored, directory / "fork.pt")
        samples = ExecutionSamples()

        def record(step, obs, command, location, collector=samples):
          if step == 0:
            collector.observe(0, obs, command, location)

        rollout(
          env,
          wrapped,
          policy,
          mode,
          student,
          rule,
          args.horizon_steps,
          branch,
          command_provider=lambda i, ref, value=candidate: ref.new_tensor([value]),
          transition_observer=record,
        )
        if branch["stop_reason"] not in {
          "horizon",
          "robot_obstacle_contact",
          "environment_termination",
          "outside_allowed_region",
        }:
          raise RuntimeError(f"Invalid branch: {branch['stop_reason']}")
        suffix = branch["trace"]
        batch = {
          "camera": torch.stack(samples.camera),
          "proprioception": torch.stack(samples.proprioception),
          "nominal_command": torch.tensor([args.prefix_command]),
          "candidate_command": torch.tensor([candidate]),
          **first_horizon_targets(
            suffix, branch["termination_flags"], args.prefix_command, args.horizon_steps
          ),
        }
        torch.save(batch, directory / "samples.pt")
        branch.update(
          status="complete",
          collection_valid=True,
          samples=1,
          samples_sha256=sha(directory / "samples.pt"),
          executed_branch_steps=len(suffix),
          fork_sha256=tree_digest(restored),
          fork_file_sha256=sha(directory / "fork.pt"),
          fork_components={k: tree_digest(v) for k, v in restored.items()},
          trace=prefix_trace
          + [{**row, "step": row["step"] + args.anchor_step} for row in suffix],
        )
      (directory / "manifest.json").write_text(json.dumps(branch, indent=2) + "\n")
      statuses.append(branch["status"])
    base.update(
      status="complete" if reached else "unavailable",
      branch_statuses=statuses,
      collection_valid=True,
    )

  run(
    args,
    report,
    config=cfg,
    reset_observer=reset,
    rollout_driver=driver,
    command_provider=lambda step, ref: ref.new_tensor(
      [args.prefix_command if step < args.anchor_step else args.candidate_command]
    ),
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", type=Path, required=True)
  parser.add_argument("--scenario", required=True)
  parser.add_argument("--seed", type=int, required=True)
  parser.add_argument("--anchor-step", type=int, required=True)
  parser.add_argument("--horizon-steps", type=int, default=50)
  parser.add_argument("--prefix-command", type=float, nargs=3, default=[0.5, 0, 0])
  parser.add_argument("--candidate-commands", type=float, nargs=12, required=True)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--output-dir", type=Path, required=True)
  args = parser.parse_args()
  args.checkpoint = args.checkpoint.expanduser().resolve()
  if not args.checkpoint.is_file() or args.anchor_step < 1 or args.horizon_steps < 1:
    parser.error("Existing checkpoint and positive anchor/horizon required")
  args.candidate_commands = [
    args.candidate_commands[i : i + 3] for i in range(0, 12, 3)
  ]
  args.candidate_command = args.candidate_commands[0]
  if not torch.isfinite(
    torch.tensor([args.prefix_command, *args.candidate_commands])
  ).all():
    parser.error("Commands must be finite")
  args.output_dir = args.output_dir.resolve()
  args.output_dir.mkdir(parents=True, exist_ok=False)
  report = {"status": "running", "usable_for_training": False}
  try:
    collect(args, report)
  except Exception as exc:
    report.update(status="error", error=f"{type(exc).__name__}: {exc}")
    raise
  finally:
    (args.output_dir / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
  print(f"Branch result: {args.output_dir}; status={report['status']}")


if __name__ == "__main__":
  main()
