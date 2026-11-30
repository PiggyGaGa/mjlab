"""Train a continuous upper command policy with a frozen locomotion executor."""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from evaluate_safe_velocity_closed_loop import (
  command_slice,
  rollout,
  run,
  summarize,
)
from run_matched_execution_outcomes import ROOT

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.depth_vision.branching import tree_digest
from mjlab.tasks.depth_vision.command_control import (
  COMMAND_POLICY_SCHEMA,
  FrozenCommandEnv,
  scale_command,
)
from mjlab.tasks.depth_vision.config.g1.command_cfg import (
  TRAIN_SCENARIOS,
  command_training_env_cfg,
  command_training_rl_cfg,
)
from mjlab.tasks.depth_vision.joint_evaluation import joint_checks, joint_matrix_verdict
from mjlab.tasks.depth_vision.risk import file_sha256
from mjlab.tasks.registry import load_rl_cfg
from mjlab.tasks.velocity.config.g1.safe_velocity import (
  SAFE_VELOCITY_DEPTH_STOP_TASK_ID,
)


class CommandRunner(MjlabOnPolicyRunner):
  """Attach the action-space/frozen-weight contract to every saved checkpoint."""

  command_contract: dict[str, Any]

  def save(self, path, infos=None):
    super().save(path, {**(infos or {}), "command_contract": self.command_contract})


def evaluate_final(policy, actor, output, device, checkpoint):
  reports = {}
  for scene in ("free", "left_open", "both_open", "right_open"):
    for mode in ("nominal", "command_policy"):
      args = SimpleNamespace(
        checkpoint=actor,
        student=None,
        mode="nominal",
        scenario=scene,
        seed=42,
        steps=500,
        device=device,
      )
      report: dict[str, Any] = {
        "status": "running",
        "controller": mode,
        "scope": "Final fixed-iteration pilot; not validation-selected",
      }

      def driver(
        env, wrapped, low_policy, raw_mode, student, rule, steps, result, **kwargs
      ):
        requests = []

        def provide(step, nominal):
          obs = wrapped.get_observations()
          logits = policy(obs)
          issued, alpha = scale_command(logits, nominal)
          requests.append(
            (nominal[0].cpu().tolist(), float(alpha[0, 0]), float(logits[0, 0]))
          )
          return issued

        kwargs["command_provider"] = provide
        rollout(
          env, wrapped, low_policy, raw_mode, student, rule, steps, result, **kwargs
        )
        for row, (nominal, alpha, logit) in zip(
          result["trace"], requests, strict=False
        ):
          # Physical transition data is untouched. Restore the original goal
          # metadata because the generic external-profile path labels it issued.
          row.update(
            nominal=nominal,
            alpha=alpha,
            controller_logit=logit,
            intervention=not bool(
              torch.isclose(torch.tensor(row["executed"]), torch.tensor(nominal)).all()
            ),
          )
        displacement = {
          k: v
          for k, v in result["metrics"].items()
          if k.startswith("net_planar_displacement")
        }
        result["metrics"] = {**summarize(result["trace"], env.step_dt), **displacement}

      run(args, report, rollout_driver=driver if mode == "command_policy" else None)
      report.update(
        status="complete",
        control_schema=COMMAND_POLICY_SCHEMA if mode == "command_policy" else None,
        command_source="learned_nominal_scale"
        if mode == "command_policy"
        else "scenario_twist",
        upper_checkpoint={"path": str(checkpoint), "sha256": file_sha256(checkpoint)}
        if mode == "command_policy"
        else None,
      )
      report["joint_checks"] = joint_checks(report)
      (output / f"{scene}-{mode}.json").write_text(json.dumps(report, indent=2) + "\n")
      reports[scene, "student" if mode == "command_policy" else "nominal"] = report
      gc.collect()
      if torch.cuda.is_available():
        torch.cuda.empty_cache()
  verdict = joint_matrix_verdict(reports)
  verdict["command_policy_checks"] = verdict.pop("student_checks")
  verdict["controller"] = COMMAND_POLICY_SCHEMA
  (output / "acceptance.json").write_text(json.dumps(verdict, indent=2) + "\n")
  return verdict


def evaluate_saved(args, output):
  """Resume final-checkpoint evaluation without any optimizer updates."""
  checkpoint = args.evaluate_checkpoint.resolve()
  state = torch.load(checkpoint, map_location=args.device, weights_only=True)
  contract = state["infos"]["command_contract"]
  if contract["schema"] != COMMAND_POLICY_SCHEMA or contract["action_dim"] != 1:
    raise ValueError("Expected a one-action frozen-executor command checkpoint")
  actor = Path(contract["frozen_actor"])
  if file_sha256(actor) != contract["frozen_actor_sha256"]:
    raise ValueError("Frozen locomotion checkpoint identity mismatch")
  original_plan = checkpoint.parent / "plan.json"
  plan = json.loads(original_plan.read_text())
  if state["iter"] + 1 != plan["updates"]:
    raise ValueError("Evaluation must use the originally planned final iteration")
  for name in ("actor_state_dict", "critic_state_dict"):
    if not all(torch.isfinite(value).all() for value in state[name].values()):
      raise ValueError("Nonfinite saved command checkpoint")
  sources = [Path(__file__), Path(inspect.getfile(FrozenCommandEnv))]
  source_hashes = {str(path): file_sha256(path) for path in sources}
  for index, path in enumerate(sources):
    shutil.copyfile(path, output / f"source-{index}-{path.name}")
  (output / "plan.json").write_text(
    json.dumps(
      {
        **plan,
        "evaluation_only": True,
        "original_training_plan": str(original_plan),
        "original_training_plan_sha256": file_sha256(original_plan),
        "upper_checkpoint": str(checkpoint),
        "upper_checkpoint_sha256": file_sha256(checkpoint),
        "sources": source_hashes,
      },
      indent=2,
    )
    + "\n"
  )
  env = ManagerBasedRlEnv(command_training_env_cfg(1, plan["seed"]), device=args.device)
  try:
    inner = RslRlVecEnvWrapper(env)
    low_runner = MjlabOnPolicyRunner(
      inner, asdict(load_rl_cfg(SAFE_VELOCITY_DEPTH_STOP_TASK_ID)), device=args.device
    )
    low_runner.load(str(actor), load_cfg={"actor": True}, strict=True)
    wrapped = FrozenCommandEnv(
      inner,
      low_runner.get_inference_policy(args.device),
      command_slice(env.observation_manager),
      contract,
    )
    runner = CommandRunner(wrapped, plan["rl_cfg"], device=args.device)
    policy = runner.get_inference_policy(args.device)
    policy.load_state_dict(state["actor_state_dict"], strict=True)
    policy.requires_grad_(False)
    before = tree_digest(policy.state_dict())
  finally:
    env.close()
  del runner, wrapped, inner, low_runner, env, state
  gc.collect()
  if torch.cuda.is_available():
    torch.cuda.empty_cache()
  verdict = evaluate_final(policy, actor, output, args.device, checkpoint)
  assert tree_digest(policy.state_dict()) == before
  assert file_sha256(actor) == contract["frozen_actor_sha256"]
  assert (
    file_sha256(checkpoint)
    == json.loads((output / "plan.json").read_text())["upper_checkpoint_sha256"]
  )
  assert all(
    file_sha256(Path(path)) == digest for path, digest in source_hashes.items()
  )
  return {
    "status": "complete",
    "formal_training_started": False,
    "evaluation_only": True,
    "checkpoint_strict_reload": True,
    "joint_acceptance": verdict,
  }


def train(args, output):
  actor = args.checkpoint.expanduser().resolve()
  actor_sha = file_sha256(actor)
  env_cfg = command_training_env_cfg(args.num_envs, args.seed)
  rl_cfg = command_training_rl_cfg()
  rl_cfg.seed = args.seed
  rl_cfg.max_iterations = args.updates
  contract = {
    "schema": COMMAND_POLICY_SCHEMA,
    "frozen_actor": str(actor),
    "frozen_actor_sha256": actor_sha,
    "action_dim": 1,
    "mapping": "sigmoid(logit) * original nominal twist; no speed thresholds",
    "train_scenarios": list(TRAIN_SCENARIOS),
    "reward_consistency_weight": -2.0,
    "obstacle_contact_weight": -100.0,
    "selected_iteration": "final; no validation selection",
  }
  sources = [
    Path(__file__),
    Path(inspect.getfile(FrozenCommandEnv)),
    Path(inspect.getfile(command_training_env_cfg)),
    Path(inspect.getfile(command_training_rl_cfg)),
    ROOT / "scripts/benchmarks/evaluate_safe_velocity_closed_loop.py",
  ]
  source_hashes = {str(path): file_sha256(path) for path in sources}
  for index, path in enumerate(sources):
    shutil.copyfile(path, output / f"source-{index}-{path.name}")
  (output / "plan.json").write_text(
    json.dumps(
      {
        "contract": contract,
        "updates": args.updates,
        "worlds": args.num_envs,
        "seed": args.seed,
        "rl_cfg": asdict(rl_cfg),
        "sources": source_hashes,
        "evaluate_final": not args.skip_evaluation,
        "criteria": {"issued_mae": [0.10, 0.10, 0.20], "free_retention": 0.90},
      },
      indent=2,
    )
    + "\n"
  )
  if args.preflight_only:
    return {"status": "preflight_complete", "formal_training_started": False}
  env = ManagerBasedRlEnv(env_cfg, device=args.device)
  upper = None
  try:
    context = env.scene.sensor_context
    if context is None or not context.has_cameras or context.has_raycasts:
      raise RuntimeError(
        "Command training requires visible-only cameras, no teacher rays"
      )
    inner = RslRlVecEnvWrapper(env)
    low_cfg = load_rl_cfg(SAFE_VELOCITY_DEPTH_STOP_TASK_ID)
    low_runner = MjlabOnPolicyRunner(inner, asdict(low_cfg), device=args.device)
    low_runner.load(
      str(actor), load_cfg={"actor": True}, strict=True, map_location=args.device
    )
    low = low_runner.get_inference_policy(device=args.device)
    low_before = tree_digest(low.state_dict())
    wrapped = FrozenCommandEnv(
      inner, low, command_slice(env.observation_manager), contract
    )
    upper = CommandRunner(
      wrapped, asdict(rl_cfg), log_dir=str(output / "training"), device=args.device
    )
    upper.command_contract = contract
    upper.learn(args.updates, init_at_random_ep_len=False)
    spawn_counts = getattr(env, "depth_vision_spawn_counts").cpu().tolist()  # noqa: B009
    upper.save(str(output / "command_policy.pt"))
    assert tree_digest(low.state_dict()) == low_before
    assert all(
      not param.requires_grad and param.grad is None for param in low.parameters()
    )
    assert file_sha256(actor) == actor_sha
    state = torch.load(
      output / "command_policy.pt", map_location=args.device, weights_only=True
    )
    assert state["infos"]["command_contract"] == contract
    assert all(
      torch.isfinite(value).all()
      for key in ("actor_state_dict", "critic_state_dict")
      for value in state[key].values()
    )
    policy = upper.get_inference_policy(device=args.device)
    policy.load_state_dict(state["actor_state_dict"], strict=True)
    assert all(torch.isfinite(value).all() for value in policy.state_dict().values())
    policy.requires_grad_(False)
    policy_before = tree_digest(policy.state_dict())
    training_result = {
      "status": "complete",
      "formal_training_started": True,
      "updates": args.updates,
      "frozen_executor_unchanged": True,
      "frozen_executor_state_sha256": low_before,
      "train_spawn_counts": spawn_counts,
      "checkpoint_strict_reload": True,
      "upper_checkpoint_sha256": file_sha256(output / "command_policy.pt"),
    }
    (output / "training-complete.json").write_text(
      json.dumps(training_result, indent=2) + "\n"
    )
  finally:
    env.close()
  assert upper is not None
  # Release training simulation resources before independent one-world evals.
  del upper, wrapped, inner, low_runner, low, env
  gc.collect()
  if torch.cuda.is_available():
    torch.cuda.empty_cache()
  verdict = (
    None
    if args.skip_evaluation
    else evaluate_final(
      policy, actor, output, args.device, output / "command_policy.pt"
    )
  )
  assert tree_digest(policy.state_dict()) == policy_before
  assert all(
    file_sha256(Path(path)) == digest for path, digest in source_hashes.items()
  )
  return {**training_result, "joint_acceptance": verdict}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--checkpoint",
    type=Path,
    default=ROOT / "logs/rsl_rl/g1_velocity/2026-10-24_16-15-47/model_29999.pt",
  )
  parser.add_argument("--updates", type=int, default=100)
  parser.add_argument("--num-envs", type=int, default=3)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--output-dir", type=Path)
  parser.add_argument("--preflight-only", action="store_true")
  parser.add_argument("--skip-evaluation", action="store_true")
  parser.add_argument("--evaluate-checkpoint", type=Path)
  args = parser.parse_args()
  if args.updates < 1 or args.num_envs < 1 or args.num_envs * 24 < 3:
    parser.error("Positive updates/worlds and enough PPO samples required")
  parent = ROOT / "artifacts/p10-safety-data"
  parent.mkdir(parents=True, exist_ok=True)
  output = (
    args.output_dir.resolve()
    if args.output_dir
    else Path(tempfile.mkdtemp(prefix="command-ppo-", dir=parent))
  )
  if args.output_dir:
    output.mkdir(parents=True, exist_ok=False)
  print(f"Command PPO: {output}", flush=True)
  status = {"status": "running"}
  try:
    status = (
      evaluate_saved(args, output) if args.evaluate_checkpoint else train(args, output)
    )
  except Exception as exc:
    status = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
    raise
  finally:
    (output / "status.json").write_text(json.dumps(status, indent=2) + "\n")
  print(json.dumps(status, indent=2))


if __name__ == "__main__":
  main()
