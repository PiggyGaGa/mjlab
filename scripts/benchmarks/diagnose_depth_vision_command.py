"""Train-only frozen command-policy diagnostics; no fitting or acceptance."""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from evaluate_safe_velocity_closed_loop import rollout, run, summarize
from rsl_rl.utils import resolve_class
from train_depth_vision_command import ROOT

from mjlab.envs import mdp
from mjlab.managers.event_manager import EventTermCfg
from mjlab.tasks.depth_vision.branching import tree_digest
from mjlab.tasks.depth_vision.command_control import scale_command
from mjlab.tasks.depth_vision.config.g1.command_cfg import (
  TRAIN_SCENARIOS,
  command_training_env_cfg,
)
from mjlab.tasks.depth_vision.risk import file_sha256


def load_policy(state, plan, observations, device):
  cfg = dict(plan["rl_cfg"]["actor"])
  if cfg.get("rnn_type") is not None:
    raise ValueError("Diagnostic requires the feed-forward command baseline")
  cfg = {k: v for k, v in cfg.items() if v is not None and not k.startswith("rnn_")}
  model_cls, kwargs = resolve_class(cfg)
  policy = model_cls(observations, plan["rl_cfg"]["obs_groups"], "actor", 1, **kwargs)
  policy.to(device).load_state_dict(state["actor_state_dict"], strict=True)
  return policy.eval().requires_grad_(False)


def restore_goal_metadata(report, requests, step_dt):
  """Keep original goals distinct from issued external-profile commands."""
  for row, command in zip(report["trace"], requests, strict=False):
    row.update(
      nominal=command["nominal"],
      alpha=command["alpha"],
      controller_logit=command["logit"],
      intervention=not bool(
        torch.isclose(
          torch.tensor(row["executed"]), torch.tensor(command["nominal"])
        ).all()
      ),
    )
  displacement = {
    k: v
    for k, v in report["metrics"].items()
    if k.startswith("net_planar_displacement")
  }
  report["metrics"] = {**summarize(report["trace"], step_dt), **displacement}
  report["command_source"] = "learned_nominal_scale"


def diagnose(checkpoint, output, steps, device):
  state = torch.load(checkpoint, weights_only=True, map_location=device)
  contract = state["infos"]["command_contract"]
  plan = json.loads((checkpoint.parent / "plan.json").read_text())
  actor = Path(contract["frozen_actor"])
  if file_sha256(actor) != contract["frozen_actor_sha256"]:
    raise ValueError("Frozen executor identity mismatch")
  sources = [Path(__file__), Path(inspect.getfile(command_training_env_cfg))]
  identities = {str(p): file_sha256(p) for p in (*sources, checkpoint, actor)}
  for index, path in enumerate(sources):
    shutil.copyfile(path, output / f"source-{index}-{path.name}")
  (output / "plan.json").write_text(
    json.dumps(
      {
        "scope": "Train-only descriptive diagnostics, not joint acceptance",
        "sources_and_checkpoints": identities,
        "scenarios": TRAIN_SCENARIOS,
        "seed": 0,
        "steps": steps,
        "modes": ["deterministic", "stochastic"],
        "probes": "Zero camera/history reversal: sensitivity only, possibly OOD",
        "fit": False,
        "matched_physical_states": False,
      },
      indent=2,
    )
    + "\n"
  )
  summary = []
  for index, scene in enumerate(TRAIN_SCENARIOS):
    for mode in ("deterministic", "stochastic"):
      cfg = command_training_env_cfg(1, 0)
      pose = cfg.events["reset_base"].params["poses"][index]
      cfg.events["reset_base"] = EventTermCfg(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={"pose_range": pose, "velocity_range": {}},
      )
      cfg.auto_reset = False
      report: dict[str, Any] = {"scope": "train_only", "upper_mode": mode}
      args = SimpleNamespace(
        checkpoint=actor,
        student=None,
        mode="nominal",
        scenario=scene,
        seed=0,
        steps=steps,
        device=device,
      )

      def driver(
        env,
        wrapped,
        low,
        raw_mode,
        student,
        rule,
        horizon,
        result,
        upper_mode=mode,
        **kw,
      ):
        observations = wrapped.get_observations()
        policy = load_policy(state, plan, observations, device)
        before = tree_digest(policy.state_dict())
        rewards, probes, requests, reward_errors = [], [], [], []

        @torch.no_grad()
        def provide(step, nominal):
          obs = wrapped.get_observations()
          mean = policy(obs)
          logit = (
            policy(obs, stochastic_output=True) if upper_mode == "stochastic" else mean
          )
          issued, alpha = scale_command(logit, nominal)
          env.depth_vision_issued_command = issued.clone()
          requests.append(
            {
              "nominal": nominal[0].tolist(),
              "alpha": alpha.item(),
              "mean_alpha": mean.sigmoid().item(),
              "logit": logit.item(),
            }
          )
          if step % 25 == 0:
            zero, reverse = obs.clone(), obs.clone()
            zero["camera"] = torch.zeros_like(obs["camera"])
            reverse["camera"] = obs["camera"].flip(1)
            probes.append(
              {
                "step": step,
                "zero_camera_alpha_delta": (
                  policy(zero).sigmoid() - mean.sigmoid()
                ).item(),
                "reverse_history_alpha_delta": (
                  policy(reverse).sigmoid() - mean.sigmoid()
                ).item(),
              }
            )
          if step:
            rewards.append(env.reward_manager.term_rewards[0].cpu().tolist())
            reward_errors.append(env.depth_vision_execution_error[0].cpu().tolist())
          return issued

        kw["command_provider"] = provide
        rollout(env, wrapped, low, raw_mode, student, rule, horizon, result, **kw)
        if result["executed_control_steps"]:
          rewards.append(env.reward_manager.term_rewards[0].cpu().tolist())
          reward_errors.append(env.depth_vision_execution_error[0].cpu().tolist())
        result["upper_commands"] = requests[: len(result["trace"])]
        result["input_probes"] = probes
        result["reward_terms"] = env.reward_manager.active_terms
        result["physical_step_rewards"] = rewards
        result["reward_phase_execution_errors"] = reward_errors
        result["reward_phase_note"] = (
          "Reward manager reads derived velocities one physics substep before "
          "the final forward; trace.measured is post-forward. Compare each "
          "reward with its cached execution error, not trace.measured."
        )
        restore_goal_metadata(result, requests, env.step_dt)
        assert tree_digest(policy.state_dict()) == before

      run(args, report, config=cfg, rollout_driver=driver)
      report["status"] = "complete"
      (output / f"{scene}-{mode}.json").write_text(json.dumps(report, indent=2) + "\n")
      commands = report["upper_commands"]
      summary.append(
        {
          "scene": scene,
          "mode": mode,
          "stop": report["stop_reason"],
          "steps": len(report["trace"]),
          "mean_alpha": sum(r["alpha"] for r in commands) / len(commands),
          "mean_forward_speed": sum(r["measured"][0] for r in report["trace"])
          / len(commands),
          "mean_absolute_alpha_change": sum(
            abs(b["alpha"] - a["alpha"])
            for a, b in zip(commands, commands[1:], strict=False)
          )
          / max(1, len(commands) - 1),
          "reward_sum": torch.tensor(report["physical_step_rewards"]).sum(0).tolist(),
          "reward_terms": report["reward_terms"],
          "mean_absolute_zero_camera_alpha_delta": sum(
            abs(r["zero_camera_alpha_delta"]) for r in report["input_probes"]
          )
          / len(report["input_probes"]),
        }
      )
      gc.collect()
      if torch.cuda.is_available():
        torch.cuda.empty_cache()
      print(f"Recorded {scene}/{mode}", flush=True)
  assert all(file_sha256(Path(p)) == h for p, h in identities.items())
  (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", type=Path, required=True)
  parser.add_argument("--steps", type=int, default=500)
  parser.add_argument("--device", default="cuda:0")
  args = parser.parse_args()
  if args.steps < 1:
    parser.error("steps must be positive")
  output = Path(
    tempfile.mkdtemp(
      prefix="command-diagnostic-", dir=ROOT / "artifacts/p10-safety-data"
    )
  )
  print(f"Diagnostics: {output}", flush=True)
  diagnose(args.checkpoint.resolve(), output, args.steps, args.device)


if __name__ == "__main__":
  main()
