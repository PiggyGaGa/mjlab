"""Monitored frozen-policy 3DGS safe-velocity rollout throughput, not PPO training."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from dataclasses import asdict
from pathlib import Path

import torch
from gaussian_build_identity import installed_build_identity
from tensordict import TensorDict

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.scene import load_scene_manifest
from mjlab.sensor import ContactSensor
from mjlab.tasks.g1_3dgs import G1_3DGS_DEPTH_SENSOR
from mjlab.tasks.registry import load_rl_cfg
from mjlab.tasks.velocity.config.g1.safe_velocity import (
  SAFE_VELOCITY_DEPTH_STOP_TASK_ID,
  unitree_g1_safe_velocity_depth_stop_3dgs_env_cfg,
)
from mjlab.tasks.velocity.config.g1.safe_velocity_baseline import (
  SafeVelocityAdapterMode,
  adapted_velocity_command,
)
from mjlab.tasks.velocity.config.g1.safe_velocity_scenarios import (
  SAFE_VELOCITY_SCENARIO_CATALOG,
)
from mjlab.utils.torch import configure_torch_backends


def build_config(scenario: str, worlds: int, seed: int):
  if worlds < 1:
    raise ValueError("World count must be positive")
  cfg = unitree_g1_safe_velocity_depth_stop_3dgs_env_cfg(
    play=True, scenario_id=scenario
  )
  cfg.scene.num_envs = worlds
  cfg.seed = seed
  cfg.auto_reset = False
  cfg.observations["actor"].terms["command"].params["debug_print"] = False
  return cfg


def base_contact_mask(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Evaluation-only, using the existing found/history contact convention."""
  contact = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  names = env.cfg.rewards["base_obstacle_collision"].params["sensor_names"]
  if not names:
    raise RuntimeError("Base-obstacle contact diagnostics require configured sensors")
  # Scene also registers the ContactSensor's internal builtin fields, whose names
  # share its prefix. Resolve the task's aggregate sensors exactly, once each.
  for name in dict.fromkeys(names):
    sensor = env.scene[name]
    if not isinstance(sensor, ContactSensor):
      raise TypeError(
        f"Expected aggregate ContactSensor for {name!r}, got {type(sensor).__name__}"
      )
    data = sensor.data
    if data.found is not None:
      contact |= (data.found.reshape(env.num_envs, -1) > 0).any(dim=1)
    force = data.force_history if data.force_history is not None else data.force
    if force is not None:
      contact |= (force.reshape(env.num_envs, -1) != 0).any(dim=1)
  return contact


class RolloutMetrics:
  def __init__(self, worlds: int, device):
    self.count = 0
    self.tracking_count = 0
    self.failure_code = 0
    self.safe_error = torch.zeros((worlds, 3), device=device)
    self.nominal_error = torch.zeros_like(self.safe_error)
    self.interventions = torch.zeros(worlds, dtype=torch.long, device=device)
    self.contacts = torch.zeros_like(self.interventions)
    self.modes = torch.zeros(
      (worlds, len(SafeVelocityAdapterMode)), dtype=torch.long, device=device
    )

  def observe(
    self, safe, nominal, measured, intervention, mode, contact, *, finite: bool = True
  ):
    self.count += 1
    if finite:
      self.tracking_count += 1
      self.safe_error += (measured - safe).abs()
      self.nominal_error += (measured - nominal).abs()
    self.interventions += intervention.long()
    self.contacts += contact.long()
    self.modes += torch.nn.functional.one_hot(mode.long(), self.modes.shape[1])

  def report(self):
    denominator = max(self.tracking_count, 1)
    return {
      "samples_per_world": self.count,
      "tracking_samples_per_world": self.tracking_count,
      "failure_code_terminal_1_nonfinite_2_overflow_4": self.failure_code,
      "safe_command_mae_vx_vy_wz": (self.safe_error / denominator).cpu().tolist()
      if self.tracking_count
      else None,
      "nominal_command_mae_vx_vy_wz": (self.nominal_error / denominator).cpu().tolist()
      if self.tracking_count
      else None,
      "intervention_steps_per_world": self.interventions.cpu().tolist(),
      "base_contact_steps_per_world": self.contacts.cpu().tolist(),
      "mode_names": [mode.name.lower() for mode in SafeVelocityAdapterMode],
      "mode_counts_per_world": self.modes.cpu().tolist(),
    }


@torch.no_grad()
def rollout(
  env, wrapped, policy, steps: int, initial_observations=None
) -> tuple[int, RolloutMetrics, bool]:
  metrics = RolloutMetrics(env.num_envs, env.device)
  term = env.observation_manager.get_term_cfg("actor", "command").func
  assert isinstance(term, adapted_velocity_command)
  obs = (
    initial_observations
    if initial_observations is not None
    else wrapped.get_observations()
  )
  robot = env.scene["robot"]
  healthy = True
  for _ in range(steps):
    output = term.last_output
    if output is None:
      raise RuntimeError("Depth safety gate did not produce a command")
    # Capture the gate that generated this action before the next observation.
    safe = output.command.clone()
    nominal = env.command_manager.get_command("twist").clone()
    mode, intervention = output.mode.clone(), output.intervention.clone()
    actions = policy(obs)
    obs, _, dones, _ = wrapped.step(actions)
    reset = getattr(policy, "reset", None)
    if reset is not None:
      reset(dones)
    measured = torch.cat(
      (robot.data.root_link_lin_vel_b[:, :2], robot.data.root_link_ang_vel_b[:, 2:3]),
      dim=1,
    )
    finite = (
      torch.isfinite(actions).all()
      & torch.isfinite(safe).all()
      & torch.isfinite(nominal).all()
      & torch.isfinite(measured).all()
      & torch.isfinite(env.sim.data.qpos).all()
      & torch.isfinite(env.sim.data.qvel).all()
    )
    failure = (
      dones.bool().any().long()
      + (~finite).long() * 2
      + (env.sim.data.overflow != 0).any().long() * 4
    )
    # One host health decision per control step; included in measured cost.
    code = int(failure.item())
    metrics.observe(
      safe,
      nominal,
      measured,
      intervention,
      mode,
      base_contact_mask(env),
      finite=not bool(code & 2),
    )
    if code:
      metrics.failure_code = code
      healthy = False
      break
  return metrics.count, metrics, healthy


def sha(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args, report):
  if not torch.cuda.is_available():
    raise RuntimeError("Desktop CUDA execution is required for this resource profile")
  configure_torch_backends()
  cfg = build_config(args.scenario, args.num_envs, args.seed)
  assert cfg.scene.gaussian_splats is not None
  scenario = SAFE_VELOCITY_SCENARIO_CATALOG.scenario(args.scenario)
  manifest = load_scene_manifest(SAFE_VELOCITY_SCENARIO_CATALOG.scene_manifest)
  report.update(
    task_id=SAFE_VELOCITY_DEPTH_STOP_TASK_ID,
    scenario=asdict(scenario),
    build_identity=installed_build_identity(),
    gpu=torch.cuda.get_device_name(args.device),
    torch=torch.__version__,
    checkpoint_sha256=sha(args.checkpoint),
    provenance={
      str(p): sha(p)
      for p in (
        manifest.source_path,
        manifest.visual.path,
        manifest.collision.path,
        *(asset.path for asset in manifest.collision.dependencies),
      )
    },
    configured_splats=asdict(cfg.scene.gaussian_splats),
    adapter_cfg=asdict(
      cfg.observations["actor"].terms["command"].params["adapter_cfg"]
    ),
  )
  started = time.perf_counter()
  env = ManagerBasedRlEnv(cfg, device=args.device)
  try:
    torch.cuda.synchronize(args.device)
    report["initialization_seconds"] = time.perf_counter() - started
    context = env.scene.sensor_context
    if context is None or not context.has_cameras or context.has_raycasts:
      raise RuntimeError("Expected a visible-only camera context without teacher rays")
    groups = sorted(
      set(
        env.sim.mj_model.geom_group[
          context.render_context.enabled_geom_ids.numpy()
        ].tolist()
      )
    )
    if not set(groups) <= {1, 2}:
      raise RuntimeError(f"Collision-only geometry leaked into camera: groups={groups}")
    sensor = env.scene[G1_3DGS_DEPTH_SENSOR]
    report["camera"] = {
      "width": sensor.cfg.width,
      "height": sensor.cfg.height,
      "data_types": list(sensor.cfg.data_types),
      "geom_groups": groups,
    }
    assert context.splat_data is not None
    report["loaded_splats"] = len(context.splat_data.position)
    agent = load_rl_cfg(SAFE_VELOCITY_DEPTH_STOP_TASK_ID)
    agent.seed = args.seed
    agent.upload_model = False
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner = MjlabOnPolicyRunner(wrapped, asdict(agent), device=args.device)
    runner.load(
      str(args.checkpoint),
      load_cfg={"actor": True},
      strict=True,
      map_location=args.device,
    )
    policy = runner.get_inference_policy(device=args.device)
    report["samples"] = samples = []
    report["warmups"] = []
    for repeat in range(args.repeats):
      observations, _ = env.reset(seed=args.seed)
      reset = getattr(policy, "reset", None)
      if reset is not None:
        reset(torch.ones(args.num_envs, dtype=torch.bool, device=env.device))
      _, warmup_metrics, warmup_healthy = rollout(
        env,
        wrapped,
        policy,
        args.warmup_steps,
        TensorDict(observations, batch_size=[env.num_envs]),
      )
      report["warmups"].append(warmup_metrics.report())
      if not warmup_healthy:
        raise RuntimeError("Warmup terminated or produced invalid state/overflow")
      observations, _ = env.reset(seed=args.seed)
      reset = getattr(policy, "reset", None)
      if reset is not None:
        reset(torch.ones(args.num_envs, dtype=torch.bool, device=env.device))
      torch.cuda.synchronize(args.device)
      torch.cuda.reset_peak_memory_stats(args.device)
      free_before, total = torch.cuda.mem_get_info(args.device)
      started = time.perf_counter()
      count, metrics, healthy = rollout(
        env,
        wrapped,
        policy,
        args.steps,
        TensorDict(observations, batch_size=[env.num_envs]),
      )
      torch.cuda.synchronize(args.device)
      seconds = time.perf_counter() - started
      free_after, _ = torch.cuda.mem_get_info(args.device)
      sample = {
        "repeat": repeat,
        "completed_steps": count,
        "seconds": seconds,
        "env_steps_per_second": count * args.num_envs / seconds,
        "completed_without_terminal_nonfinite_overflow": healthy,
        "diagnostics": metrics.report(),
        "termination_counts": {
          name: int(env.termination_manager.get_term(name).sum().item())
          for name in env.termination_manager.active_terms
        },
        "overflow_at_end": env.sim.data.overflow.cpu().tolist(),
        "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(args.device),
        "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved(args.device),
        "device_total_bytes": total,
        "device_used_before_bytes": total - free_before,
        "device_used_after_bytes": total - free_after,
      }
      samples.append(sample)
      print(
        f"repeat={repeat} steps={count}/{args.steps} SPS={sample['env_steps_per_second']:.2f} healthy={healthy}",
        flush=True,
      )
      if not healthy:
        raise RuntimeError(
          "Measured rollout ended early; exclude from resource recommendations"
        )
    report["median_env_steps_per_second"] = statistics.median(
      sample["env_steps_per_second"] for sample in samples
    )
    report["any_base_contact_observed"] = any(
      any(sample["diagnostics"]["base_contact_steps_per_world"]) for sample in samples
    )
    if sha(args.checkpoint) != report["checkpoint_sha256"]:
      raise RuntimeError("Checkpoint changed during the experiment")
  finally:
    env.close()


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", type=Path, required=True)
  parser.add_argument("--scenario", choices=("free", "both_open"), default="free")
  parser.add_argument("--num-envs", type=int, default=1)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--steps", type=int, default=500)
  parser.add_argument("--warmup-steps", type=int, default=50)
  parser.add_argument("--repeats", type=int, default=3)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args()
  args.checkpoint = args.checkpoint.expanduser().resolve()
  if min(args.num_envs, args.steps, args.warmup_steps, args.repeats) < 1:
    parser.error("Worlds, steps, warmup and repeats must be positive")
  if not args.checkpoint.is_file() or args.output.exists():
    parser.error("Checkpoint must exist and output must not already exist")
  if torch.device(args.device).type != "cuda":
    parser.error("This benchmark requires a CUDA device")
  args.output.parent.mkdir(parents=True, exist_ok=True)
  report = {
    "scope": "Monitored frozen-policy safe-velocity rollout, not PPO training or safety acceptance",
    "arguments": {
      k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
    },
    "benchmark_sha256": sha(Path(__file__)),
  }
  try:
    run(args, report)
    report["status"] = "completed_resource_measurement_not_safety_acceptance"
  except Exception as error:
    report.update(status="failed", error=repr(error))
    raise
  finally:
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
  main()
