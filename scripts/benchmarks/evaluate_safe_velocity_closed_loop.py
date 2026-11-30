"""Joint closed-loop safety/tracking diagnostics for frozen visual gates."""

from __future__ import annotations

import argparse
import inspect
import json
import math
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from gaussian_build_identity import installed_build_identity
from measure_safe_velocity_throughput import base_contact_mask, sha
from tensordict import TensorDict

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.scene import load_scene_manifest
from mjlab.sensor import CameraSensorCfg
from mjlab.tasks.depth_vision.config.g1.env_cfgs import (
  unitree_g1_depth_vision_execution_env_cfg,
)
from mjlab.tasks.depth_vision.student import (
  SAFE_VELOCITY_STUDENT_MODEL_VERSION,
  SafeVelocityVisionStudent,
  decode_safe_velocity_student,
)
from mjlab.tasks.registry import load_rl_cfg
from mjlab.tasks.velocity.config.g1.safe_velocity import (
  SAFE_VELOCITY_DEPTH_STOP_TASK_ID,
  unitree_g1_safe_velocity_depth_stop_3dgs_env_cfg,
)
from mjlab.tasks.velocity.config.g1.safe_velocity_baseline import (
  SafeVelocityDepthAdapter,
)
from mjlab.tasks.velocity.config.g1.safe_velocity_scenarios import (
  SAFE_VELOCITY_SCENARIO_CATALOG,
)
from mjlab.utils.torch import configure_torch_backends


def build_config(scenario_id: str, seed: int):
  """Compatibility entry for the task-owned frozen-executor profile."""
  return unitree_g1_depth_vision_execution_env_cfg(scenario_id, seed)


def command_slice(manager) -> slice:
  """Use public observation layout metadata; reject transformed command terms."""
  if not manager.group_obs_concatenate["actor"]:
    raise ValueError("Expected concatenated actor observations")
  width = sum(math.prod(shape) for shape in manager.group_obs_term_dim["actor"])
  if manager.group_obs_dim["actor"] != (width,):
    raise ValueError("Command injection requires a flat actor without group history")
  term = manager.get_term_cfg("actor", "command")
  if (
    term.scale is not None
    or term.clip is not None
    or term.noise is not None
    or term.history_length
    or term.delay_max_lag
  ):
    raise ValueError("Command injection requires an untransformed command term")
  offset = 0
  for name, shape in zip(
    manager.active_terms["actor"], manager.group_obs_term_dim["actor"], strict=True
  ):
    length = math.prod(shape)
    if name == "command":
      if shape != (3,):
        raise ValueError("Expected one three-dimensional command")
      return slice(offset, offset + length)
    offset += length
  raise ValueError("Missing actor command")


def actor_input(observations, command: torch.Tensor, location: slice) -> TensorDict:
  actor = observations["actor"].clone()
  if actor.ndim != 2 or command.shape != (actor.shape[0], 3):
    raise ValueError("Invalid actor/command dimensions")
  actor[:, location] = command
  # The frozen MLP consumes only actor proprioception and the executed command.
  return TensorDict({"actor": actor}, batch_size=[actor.shape[0]])


def student_command(model, camera, nominal):
  predictions = decode_safe_velocity_student(model(camera.float(), nominal))
  if not bool(torch.isfinite(predictions).all().item()):
    raise RuntimeError("Nonfinite Student prediction")
  return nominal * predictions[:, 2:3], predictions


def load_student(path: Path, device: str):
  checkpoint = torch.load(path, map_location=device, weights_only=True)
  if checkpoint.get("model_version") != SAFE_VELOCITY_STUDENT_MODEL_VERSION:
    raise ValueError("Unsupported Student checkpoint version")
  model = SafeVelocityVisionStudent(history_length=checkpoint["history_length"]).to(
    device
  )
  model.load_state_dict(checkpoint["model"], strict=True)
  return model.eval(), {
    "path": str(path),
    "sha256": sha(path),
    "epoch": checkpoint["epoch"],
    "model_version": checkpoint["model_version"],
    "training_augmentation": checkpoint.get("training_augmentation"),
    "implementation_sha256": sha(Path(inspect.getfile(SafeVelocityVisionStudent))),
  }


def summarize(trace: list[dict[str, Any]], dt: float) -> dict[str, Any]:
  if not trace:
    return {"steps": 0, "duration_s": 0.0}
  nominal = torch.tensor([r["nominal"] for r in trace], dtype=torch.float64)
  executed = torch.tensor([r["executed"] for r in trace], dtype=torch.float64)
  measured = torch.tensor([r["measured"] for r in trace], dtype=torch.float64)
  positions = torch.tensor([r["position_w"] for r in trace], dtype=torch.float64)
  alpha = torch.tensor([r["alpha"] for r in trace])
  stop_requests = alpha <= 0.1
  speed = measured[:, :2].norm(dim=1)
  return {
    "steps": len(trace),
    "duration_s": len(trace) * dt,
    "executed_command_mae_vx_vy_wz": (measured - executed).abs().mean(0).tolist(),
    "nominal_command_mae_vx_vy_wz": (measured - nominal).abs().mean(0).tolist(),
    "mean_alpha": float(alpha.mean()),
    "mean_planar_command_reduction_m_s": float(
      (nominal[:, :2].norm(dim=1) - executed[:, :2].norm(dim=1)).mean()
    ),
    "min_alpha": float(alpha.min()),
    "intervention_steps": sum(r["intervention"] for r in trace),
    "robot_obstacle_contact_steps": sum(r["obstacle_contact"] for r in trace),
    "stop_request_steps_alpha_le_0_1": int(stop_requests.sum()),
    "mean_measured_planar_speed_at_stop_requests": float(speed[stop_requests].mean())
    if stop_requests.any()
    else None,
    "max_measured_planar_speed_at_stop_requests": float(speed[stop_requests].max())
    if stop_requests.any()
    else None,
    "min_root_height_m": float(positions[:, 2].min()),
    "measured_planar_travel_m": float(speed.sum() * dt),
  }


@torch.no_grad()
def rollout(
  env,
  wrapped,
  policy,
  mode,
  student,
  rule,
  steps,
  report,
  command_provider: Callable[[int, torch.Tensor], torch.Tensor] | None = None,
  transition_observer: Callable | None = None,
):
  location = command_slice(env.observation_manager)
  obs = wrapped.get_observations()
  robot = env.scene["robot"]
  initial = robot.data.root_link_pos_w[0].detach().cpu().clone()
  trace: list[dict[str, Any]] = []
  report.update(
    stop_reason="horizon",
    trace=trace,
    termination_flags={},
    step_dt=env.step_dt,
    initial_root_position_w=initial.tolist(),
    executed_control_steps=0,
    actor_command_slice=[location.start, location.stop],
    actor_input_keys=["actor"],
  )
  scenario = SAFE_VELOCITY_SCENARIO_CATALOG.scenario(report["scenario"]["id"])
  for step in range(steps):
    if not bool(torch.isfinite(obs["camera"]).all().item()):
      report["stop_reason"] = "nonfinite_camera"
      break
    camera_valid_fraction = float(obs["camera"][0, -1, 1].float().mean().item())
    nominal = env.command_manager.get_command("twist").clone()
    if command_provider is not None:
      if mode != "nominal":
        raise ValueError("Command profiles require nominal mode without a gate")
      nominal = command_provider(step, nominal)
      if nominal.shape != (1, 3) or not bool(torch.isfinite(nominal).all().item()):
        raise ValueError("Command profile must return one finite three-vector")
    if mode == "student":
      executed, prediction = student_command(student, obs["camera"], nominal)
      alpha = prediction[0, 2]
    elif mode == "rule":
      result = rule.step(obs["camera"], nominal, env.step_dt)
      executed, alpha, prediction = result.command, rule.speed_scale[0], None
    else:
      executed, alpha, prediction = nominal, nominal.new_tensor(1.0), None
    if transition_observer is not None:
      transition_observer(step, obs, executed, location)
    actions = policy(actor_input(obs, executed, location))
    if not bool(
      (torch.isfinite(actions).all() & torch.isfinite(executed).all()).item()
    ):
      report["stop_reason"] = "nonfinite_action_or_command"
      break
    obs, _, dones, _ = wrapped.step(actions)
    report["executed_control_steps"] += 1
    measured = torch.cat(
      (robot.data.root_link_lin_vel_b[:, :2], robot.data.root_link_ang_vel_b[:, 2:3]),
      dim=1,
    )
    position = robot.data.root_link_pos_w[0]
    finite = (
      torch.isfinite(measured).all()
      & torch.isfinite(position).all()
      & torch.isfinite(env.sim.data.qpos).all()
      & torch.isfinite(env.sim.data.qvel).all()
    )
    if not bool(finite.item()):
      report["stop_reason"] = "nonfinite_state"
      break
    contact = bool(base_contact_mask(env)[0].item())
    terms = {
      name: bool(env.termination_manager.get_term(name)[0].item())
      for name in env.termination_manager.active_terms
    }
    report["termination_flags"] = terms
    trace.append(
      {
        "step": len(trace),
        "nominal": nominal[0].cpu().tolist(),
        "executed": executed[0].cpu().tolist(),
        "measured": measured[0].cpu().tolist(),
        "position_w": position.cpu().tolist(),
        "alpha": float(alpha.item()),
        "prediction": prediction[0].cpu().tolist() if prediction is not None else None,
        "intervention": not bool(torch.isclose(executed, nominal).all().item()),
        "obstacle_contact": contact,
        "camera_valid_fraction": camera_valid_fraction,
      }
    )
    x0, x1, y0, y1 = scenario.allowed_region_xy
    if bool((env.sim.data.overflow != 0).any().item()):
      report["stop_reason"] = "simulation_overflow"
    elif contact:
      report["stop_reason"] = "robot_obstacle_contact"
    elif bool(dones.any().item()):
      report["stop_reason"] = "environment_termination"
    elif not (x0 <= float(position[0]) <= x1 and y0 <= float(position[1]) <= y1):
      report["stop_reason"] = "outside_allowed_region"
    else:
      continue
    break
  report["metrics"] = summarize(trace, env.step_dt)
  report["initial_root_position_w"] = initial.tolist()
  if trace:
    final = torch.tensor(trace[-1]["position_w"])
    report["metrics"]["net_planar_displacement_m"] = float(
      (final[:2] - initial[:2]).norm()
    )
    report["metrics"]["net_planar_displacement_xy_m"] = (
      final[:2] - initial[:2]
    ).tolist()


def run(
  args,
  report,
  command_provider: Callable[[int, torch.Tensor], torch.Tensor] | None = None,
  config=None,
  transition_observer: Callable | None = None,
  reset_observer: Callable | None = None,
  rollout_driver: Callable | None = None,
):
  configure_torch_backends()
  cfg = build_config(args.scenario, args.seed) if config is None else config
  # Keep the experiment horizon separate from automatic task timeouts.
  cfg.episode_length_s = max(
    cfg.episode_length_s, args.steps * cfg.decimation * cfg.sim.mujoco.timestep + 1
  )
  report.update(
    scenario=asdict(SAFE_VELOCITY_SCENARIO_CATALOG.scenario(args.scenario)),
    mode=args.mode,
    seed=args.seed,
    requested_steps=args.steps,
    locomotion_checkpoint={
      "path": str(args.checkpoint),
      "sha256": sha(args.checkpoint),
    },
    build_identity=installed_build_identity(),
    torch_version=torch.__version__,
    device=args.device,
    num_envs=cfg.scene.num_envs,
    auto_reset=cfg.auto_reset,
    root_reset_pose_range=cfg.events["reset_base"].params["pose_range"],
    obstacle_contact_definition="any robot body found/nonzero force history; ground excluded",
    command_source="external_actor_profile"
    if command_provider is not None
    else "scenario_twist",
  )
  # Save the explicit camera protocol rather than callable observation objects.
  camera = cfg.observations["camera"]
  term = camera.terms["depth_validity"]
  report["camera_protocol"] = {
    "history_length": camera.history_length,
    "params": term.params,
    "delay_min_lag": term.delay_min_lag,
    "delay_max_lag": term.delay_max_lag,
    "geometry_groups": [1, 2],
  }
  camera_sensor = next(s for s in cfg.scene.sensors if isinstance(s, CameraSensorCfg))
  report["camera_protocol"]["resolution_width_height"] = [
    camera_sensor.width,
    camera_sensor.height,
  ]
  assert cfg.scene.gaussian_splats is not None
  report["splat_asset_limits"] = [
    a.max_splats for a in cfg.scene.gaussian_splats.assets
  ]
  manifest = load_scene_manifest(SAFE_VELOCITY_SCENARIO_CATALOG.scene_manifest)
  report["scene_sha256"] = {
    str(p): sha(p)
    for p in (
      manifest.source_path,
      manifest.visual.path,
      manifest.collision.path,
      *(a.path for a in manifest.collision.dependencies),
    )
  }
  model = rule = None
  if args.mode == "student":
    model, report["student_checkpoint"] = load_student(args.student, args.device)
    if model.history_length != camera.history_length:
      raise ValueError("Student history does not match the evaluation camera")
  if args.mode == "rule":
    rule_cfg = (
      unitree_g1_safe_velocity_depth_stop_3dgs_env_cfg(
        play=True, scenario_id=args.scenario
      )
      .observations["actor"]
      .terms["command"]
      .params["adapter_cfg"]
    )
    rule = SafeVelocityDepthAdapter(1, args.device, rule_cfg)
    report["rule_reference"] = {
      "cfg": asdict(rule_cfg),
      "input": "shared robust camera latest frame; not historical direct-camera P7",
      "implementation_sha256": sha(Path(inspect.getfile(SafeVelocityDepthAdapter))),
    }
  env = ManagerBasedRlEnv(cfg, device=args.device)
  try:
    context = env.scene.sensor_context
    if context is None or not context.has_cameras or context.has_raycasts:
      raise RuntimeError("Evaluation requires visible-only cameras, no teacher rays")
    ids = context.render_context.enabled_geom_ids.numpy()
    actual_groups = set(env.sim.mj_model.geom_group[ids].tolist())
    report["camera_bvh_actual_groups"] = sorted(actual_groups)
    if not actual_groups <= {1, 2}:
      raise RuntimeError("Collision-only geometry entered the camera BVH")
    agent = load_rl_cfg(SAFE_VELOCITY_DEPTH_STOP_TASK_ID)
    if tuple(agent.obs_groups["actor"]) != ("actor",):
      raise RuntimeError("Frozen actor must consume actor proprioception only")
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    if reset_observer is not None:
      reset_observer(env)
    runner = MjlabOnPolicyRunner(wrapped, asdict(agent), device=args.device)
    runner.load(
      str(args.checkpoint),
      load_cfg={"actor": True},
      strict=True,
      map_location=args.device,
    )
    policy = runner.get_inference_policy(device=args.device)
    (rollout if rollout_driver is None else rollout_driver)(
      env,
      wrapped,
      policy,
      args.mode,
      model,
      rule,
      args.steps,
      report,
      command_provider=command_provider,
      transition_observer=transition_observer,
    )
    if report["stop_reason"] in {
      "nonfinite_action_or_command",
      "nonfinite_state",
      "nonfinite_camera",
      "simulation_overflow",
    }:
      raise RuntimeError(f"Numerically invalid evaluation: {report['stop_reason']}")
    if sha(args.checkpoint) != report["locomotion_checkpoint"]["sha256"]:
      raise RuntimeError("Locomotion checkpoint changed during evaluation")
    if args.student and sha(args.student) != report["student_checkpoint"]["sha256"]:
      raise RuntimeError("Student checkpoint changed during evaluation")
  finally:
    if "trace" in report and "metrics" not in report:
      report["metrics"] = summarize(report["trace"], env.step_dt)
    env.close()


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", type=Path, required=True)
  parser.add_argument("--student", type=Path)
  parser.add_argument("--mode", choices=("nominal", "rule", "student"), required=True)
  parser.add_argument(
    "--scenario",
    choices=tuple(s.id for s in SAFE_VELOCITY_SCENARIO_CATALOG.scenarios),
    required=True,
  )
  parser.add_argument("--allow-test-scenario", action="store_true")
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--steps", type=int, default=500)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args()
  args.checkpoint = args.checkpoint.expanduser().resolve()
  if args.student is not None:
    args.student = args.student.expanduser().resolve()
  if args.steps < 1 or args.output.exists():
    parser.error("Positive steps and a new output path are required")
  if args.mode == "student" and args.student is None:
    parser.error("Student mode requires --student")
  if args.mode != "student" and args.student is not None:
    parser.error("--student is only valid in Student mode")
  if not args.checkpoint.is_file() or (
    args.student is not None and not args.student.is_file()
  ):
    parser.error("Checkpoint files must exist")
  if (
    SAFE_VELOCITY_SCENARIO_CATALOG.scenario(args.scenario).split == "test"
    and not args.allow_test_scenario
  ):
    parser.error("Held-out test needs explicit --allow-test-scenario")
  args.output.parent.mkdir(parents=True, exist_ok=True)
  report: dict[str, Any] = {
    "scope": "Closed-loop baseline diagnostics; not transfer or safety acceptance",
    "evaluator_sha256": sha(Path(__file__)),
    "status": "running",
  }
  try:
    run(args, report)
    report["status"] = "complete"
  except (Exception, KeyboardInterrupt) as exc:
    report.update(status="error", error=f"{type(exc).__name__}: {exc}")
    raise
  finally:
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
  print(f"Closed-loop report: {args.output}; stop={report['stop_reason']}")


if __name__ == "__main__":
  main()
