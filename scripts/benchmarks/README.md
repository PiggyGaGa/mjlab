# mjlab Nightly Benchmarks

This directory contains scripts for automated nightly benchmarking of mjlab.

## Overview

The nightly benchmark system:
1. Trains a tracking policy on the latest commit
2. Evaluates the policy across 1024 trials
3. Measures simulation throughput
4. Generates an HTML report with historical trends
5. Publishes results to GitHub Pages

## Usage

### Run the full nightly benchmark

```bash
./scripts/benchmarks/nightly_train.sh
```

### Skip training (regenerate report only)

```bash
SKIP_TRAINING=1 ./scripts/benchmarks/nightly_train.sh
```

### Skip training and throughput

```bash
SKIP_TRAINING=1 SKIP_THROUGHPUT=1 ./scripts/benchmarks/nightly_train.sh
```

### Regenerate report directly (no git operations)

```bash
uv run python scripts/benchmarks/generate_report.py \
  --entity gcbc_researchers \
  --tag nightly \
  --output-dir benchmark_results
```

### Measure throughput only

```bash
uv run python scripts/benchmarks/measure_throughput.py \
  --num-envs 4096 \
  --output-dir benchmark_results
```

## Configuration

The standalone 3DGS experiments are separate from the nightly training workflow:

Core depth-vision observations, outcome labels and offline models now live under
`src/mjlab/tasks/depth_vision/`. The drivers below keep their entry points and use
that package. Its registered environment is
`Mjlab-Depth-Vision-Unitree-G1-3DGS`; the frozen-executor collection profile remains
separate from its visual RL configuration. Legacy imports and task IDs still work.

- `train_execution_risk.py --bundle DIR` trains the masked offline execution-risk
  and tracking-error predictor, with default 30 epochs/batch32/seed0. It re-audits
  the matched bundle without modifying it, preserves train/validation roles and
  writes best/last checkpoints, predictions and per-episode reports to a new
  directory. `--preflight-only --device cpu` verifies data/config without creating
  a model or optimizer. It does not load a test split or install a runtime gate.
- `run_depth_vision_joint.py` freezes eight seed42,500-step nominal/Student
  comparisons using the user's model_29999 and Student best.pt. The full risk
  model is a passive monitor with no command authority. `evaluate_depth_vision_joint.py`
  composes the existing rollout driver without changing default evaluation/play.
  `acceptance.json` separates raw integrity and joint safety/tracking/free-progress
  acceptance; an exit status of zero alone is not acceptance. `--dry-run` records
  the plan; `--summarize-only DIR` rechecks raw traces. Ranking remains deferred.
- `run_branched_execution_pilot.py` freezes four train-only state groups and four
  candidates each, executing one prefix per group and restoring the supported
  executor in place for every candidate. `collect_branched_execution_outcomes.py`
  reuses the existing evaluator through its optional rollout driver; the default
  evaluator path is unchanged. Exact fork signatures, raw single-state targets,
  unreachable anchors and per-channel candidate contrasts are audited. Data uses
  a separate schema; the existing risk trainer does not accept it. This is a
  state-fork/label pilot, not model fitting or a safety controller.
- `run_execution_risk_ablations.py --bundle DIR` preflights data and retrains
  `full`, `no_depth` and `no_candidate` from the same seed0 initialization and
  30-epoch recipe. Removed inputs stay masked during fitting and evaluation;
  all models retain the parameter structure. The full reference is freshly fit,
  not borrowed from an older source version. `--dry-run` performs CPU data
  preflight and freezes the plan without creating a model. Results include
  `comparison.json`/`comparison.csv`, with strict selected-checkpoint reload,
  fresh raw audit and exact validation record/target checks. `--summarize-only DIR`
  repeats comparison without new inference. This is a single-seed diagnostic,
  not statistical evidence of stable visual gains or runtime safety.
- `run_matched_execution_outcomes.py` freezes 36 train and 12 validation episodes,
  crossing four independently sampled candidates with each scenario/reset. It
  checks actual initial physics/visible-input fingerprints and split/event
  coverage, writes `audit.json`, and never fits a model. `--dry-run` writes only
  the plan/source snapshots; `--audit-only DIR` rechecks an existing bundle.
  Opt in to `--protocol expanded-v2 --reference-bundle DIR` for 144 new train
  episodes (36 starts, four per-start sampled candidates) and exact copies of the
  reference's 12 validation episodes. The reference is re-audited read-only and
  must remain available for subsequent audits. No validation recollection or
  training occurs. Independent hazardous starts are reported separately from
  overlapping positive windows; expanded readiness requires more unique training
  starts and hazardous starts per channel than the reference. Inspect actual
  coverage before starting another fit.
  The collector's `--candidate-seed`/`--candidate-vx-range` do not consume reset
  RNG, and `--allow-validation-scenario` explicitly enables validation collection.
  Test scenarios remain excluded; default collection stays train-only.
- `collect_safe_velocity_execution_data.py` records visible temporal camera inputs,
  command-free proprioception and actual constant-candidate outcomes using the
  frozen actor. It labels contacts/instability with explicit unknown/censoring
  masks, rather than a distance-based teacher. Initial collection is train-only.
  `run_execution_outcome_pilot.sh [checkpoint]` prepares 12 randomized-start,
  seeded-forward-candidate collections; it does not train a model. Review
  hazardous exposure, unknown labels and task tracking before fitting anything.
- `run_locomotion_support_comparison.sh [checkpoint] [device]` runs 18 matched
  ungated command probes on the original scene support and a diagnostic plane,
  including reverse, lateral, yaw and moving-to-slow commands. It preserves raw
  phase results, errors and source snapshots; it starts no training. The plane
  control uses the existing scene-spec hook and preserves contact parameters and
  visual assets, so it is a geometry ablation rather than historical reproduction.
- `measure_safe_velocity_throughput.py` measures the existing frozen locomotion
  actor plus Depth-Stop gate and full 3DGS sampling loop, with task-health metrics
  and memory counters. It does not update weights or claim PPO/safety acceptance.
- `measure_3dgs_throughput.py` measures repeated full/camera-only workloads or
  captures fixed views without PPO updates, using an explicit scene manifest.
- `gaussian_build_identity.py` fingerprints installed renderer files for reports.
- `compare_3dgs_captures.py` checks matched capture inputs/poses before comparing
  RGB and raw depth. It does not decide task quality.
- `measure_viser_readback.py` compares direct and packed blocking CUDA pose copies
  with byte-equivalence checks and alternating timing order. It is a synthetic
  transfer experiment, not browser FPS or end-to-end Actual RT.
- `measure_viser_3dgs.py` requires a connected browser and measures static PNG
  response roundtrips and CPU/server stages, not viewport FPS or pure upload time.

See [the Gaussian guide](../../docs/source/sensors/gaussian_splats.rst) for commands,
capture formats and timing limits. These tools do not require local experiment
launchers under the ignored `artifacts/` directory or publish nightly results.

Environment variables for `nightly_train.sh`:

- `CUDA_DEVICE` - GPU device to use (default: 0)
- `WANDB_TAGS` - Comma-separated tags for the run (default: nightly)
- `SKIP_TRAINING` - Set to "1" to skip training
- `SKIP_THROUGHPUT` - Set to "1" to skip throughput benchmarking

`train_depth_vision_command.py` trains an experimental continuous upper command
policy using upstream PPO over the frozen user's locomotion actor. The default
100-update pilot uses train-only spawn poses and evaluates the final checkpoint
under the original joint safety/tracking criteria. Its one-action checkpoints
require the composed controller; they are not generic 29-action play checkpoints.
Training completion alone is not joint acceptance.

`diagnose_depth_vision_command.py --checkpoint <command_policy.pt>` runs train-only
frozen-policy comparisons of deterministic/sampled actions, physical rewards and
camera sensitivity. It performs no fitting; input probes are not visual-benefit
evidence and the independent rollouts are not matched physical states.

## Automated Setup

See [systemd/README.md](systemd/README.md) for instructions on setting up automated nightly runs using systemd timers.

## Report Options

The `generate_report.py` script supports:

- `--eval-limit N` - Maximum number of NEW runs to evaluate per invocation (default: 10)
  - Set to 0 for no limit
  - Historical cached results are always preserved
- `--tag TAG` - Filter runs by WandB tag (default: "nightly")
- `--num-envs N` - Number of parallel environments for evaluation (default: 1024)

## Viewing Results

Reports are published to: https://mujocolab.github.io/mjlab/nightly/
