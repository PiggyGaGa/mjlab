# depth_vision

Current mainline: joint closed-loop safety/tracking evaluation. Candidate ranking
and further branch-data expansion are deferred. Run the frozen stage1 comparison:

```bash
uv run --no-sync python scripts/benchmarks/run_depth_vision_joint.py
```

Student-v2 best.pt produces the velocity scale, the user's model_29999 executes
it, and the selected full execution-risk model monitors cloned inputs only.
Nominal and Student are compared at seed42 for500 steps in four existing
train/validation scenes. No held-out test or new fitting occurs. The monitor
does not choose commands or thresholds; its held-candidate accuracy is not inferred
from changing-command rollouts. Results separate execution success, raw integrity
and joint acceptance under the frozen safety/tracking/free-progress criteria.
This stage1 is bounded same-scene evidence, not transfer or a newly learned risk
controller. Add `--dry-run` for plan-only preparation.

Same-state command branches use `branching.py` and `fork_state.py`, with the
standalone `scripts/benchmarks/run_branched_execution_pilot.py` entry point.
Each state group executes its fixed prefix once, then restores mutable simulation,
manager, observation/history/contact and RNG state in place before each candidate.
The supported profile is the one-world stateless G1 MLP with delay-free builtin
position actuators and fixed model parameters. This is a task-local fork, not a
generic checkpoint/restore API. Repeated seeded GPU prefixes were tested and
rejected because they did not reproduce identical states.

The pilot freezes train scenarios/reset/time anchors and four candidate draws.
Only the shared initial visible input and its actually executed future-horizon
outcome form a sample; divergent later frames are not additional paired examples.
Unknown/censored outcomes remain unknown, and unreachable anchors remain explicit.
The separate schema is intentionally unsupported by the existing risk trainer.
Audit state equality and actual safe/hazard contrasts before planning a new fit.

```bash
uv run --no-sync python scripts/benchmarks/run_branched_execution_pilot.py
```

`--dry-run` writes only the frozen plan; `--audit-only DIR` rechecks a pilot.
There is no validation/test access, model fitting or runtime gate in this command.

Depth perception and learned safety for velocity tracking in reconstructed 3DGS
environments. G1 is the first configured robot. Risk learning remains an offline
baseline; no risk checkpoint is installed into runtime control by this package.

```text
depth_vision/
  config/g1/env_cfgs.py   G1 visual RL and frozen-executor profiles
  config/g1/rl_cfg.py     temporal visual actor / asymmetric critic
  config/g1/sampling.py   accepted randomized G1 starts
  mdp/observations.py     temporal depth/validity corruption and sample-and-hold
  outcomes.py            executed-command horizon targets and censoring
  risk.py                outcome dataset, predictor, losses and metrics
  student.py             preserved distance-teacher offline Student baseline
```

Discover the registered environment:

```bash
uv run list-envs --keyword Depth-Vision
```

Task ID: `Mjlab-Depth-Vision-Unitree-G1-3DGS`.
Experiment name: `g1_depth_vision`.

The initial visual RL configuration reuses the G1 robot, scene/collision/contact
setup, velocity MDP and temporal CNN runner. Its actor receives proprioception
and camera history; its critic uses privileged proprioception. Rewards track the
nominal twist and penalize contacts; there is no distance-rule target, teacher ray
observation or default learned gate. This is an environment baseline, not an
accepted trained safety policy. Existing MLP locomotion checkpoints do not become
visual-actor checkpoints merely by changing the task ID.

`unitree_g1_depth_vision_execution_env_cfg` preserves the former frozen-executor
diagnostic configuration, including command replacement and reward settings.
Collection/evaluation uses this distinct profile; the visual RL profile does not
silently replace accepted rollout protocols. The existing CLI drivers remain:

```bash
uv run --no-sync python scripts/benchmarks/run_matched_execution_outcomes.py --dry-run
uv run --no-sync python scripts/benchmarks/train_execution_risk.py \
  --bundle artifacts/p10-safety-data/matched-outcomes-8paxog2s \
  --preflight-only --device cpu
```

These drivers import canonical task components. Full collection/fitting requires
explicit invocation; importing the task does not create a simulator, fit a model
or load risk weights. Core model/data logic is in this package; common experiment
drivers stay under scripts/benchmarks and scripts/tools.

To prepare broader independent training starts with fixed validation:

```bash
uv run --no-sync python scripts/benchmarks/run_matched_execution_outcomes.py \
  --protocol expanded-v2 \
  --reference-bundle artifacts/p10-safety-data/matched-outcomes-8paxog2s
```

This collects 144 new train episodes (36 starts, four locally sampled forward
candidates each), copies the 12 reference validation episodes without modifying
them, and audits pairing, provenance, split separation and independent hazardous
start counts. Keep the reference available. Add `--dry-run` for CPU reference
preflight and plan-only preparation. Review actual coverage before any new fit;
neither collection nor audit starts training or accepts runtime safety.

Retrain input ablations on a reviewed bundle:

```bash
uv run --no-sync python scripts/benchmarks/run_execution_risk_ablations.py \
  --bundle artifacts/p10-safety-data/expanded-outcomes-paw6vgnh
```

Three fresh runs use the same architecture initialization and seed0 recipe:
`full`, `no_depth` (zero visual features), `no_candidate` (zero normalized
candidate-command coordinates). Masks apply during both fitting and evaluation;
this is not inference-only corruption of an existing model. The unused encoder
remains in the no-depth checkpoint but is not evaluated or optimized. Dataset
labels and normalization remain unchanged; masked coordinates convey no input
information. Existing full checkpoints load with the default constructor.
Add `--dry-run` for frozen-plan/CPU data preflight only. The runner saves a matched
validation comparison after training all three; it never reads a test split or
installs a control gate. A single seed diagnoses predictive input contribution,
not causal dependence, calibrated safety or cross-scene transfer.

The old `velocity.config.g1.safe_velocity_{risk,outcomes,sampling,student}` and
`mjlab.tasks.g1_3dgs_vision` paths re-export the same objects for compatibility.
Legacy task IDs, P7 rule references, dataset splits, model versions/state keys and
script arguments remain available. Archived source hashes refer to the original
implementation snapshots, not later compatibility shims. Current source snapshots
resolve the canonical implementation files. See
`requirements/mjlab-3dgs-depth-vision-task.md` for migration validation and limits.
