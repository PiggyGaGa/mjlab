# depth_vision task ownership

User selected the canonical task package name depth_vision (2026-11-28).
Implemented src/mjlab/tasks/depth_vision with actual learned depth-vision components,
not just an alias around velocity. Preserve upstream velocity factories, historical
P7 rule baselines, task IDs, offline CLI entry points and checkpoint schemas.

Scope: move risk/data/loss, executed-outcome labels, legacy offline Student and
robust depth observations into the task; keep G1-specific spawn support and
environment/runner configuration under config/g1. Reuse the existing registry,
G1 robot/velocity/scene factories and upstream CNN. Old Python module paths become
explicit compatibility re-exports with identical classes/functions. Move source
bytes unchanged where possible to retain archived implementation hashes.

Register Mjlab-Depth-Vision-Unitree-G1-3DGS with temporal depth/validity actor,
asymmetric critic and g1_depth_vision experiment name. Its initial environment
baseline restores nominal velocity tracking and keeps scene contact costs and
health checks; no rule-adapted target, teacher observations or failed risk-model
gate. It is a configuration baseline, not a claim of trained safe control.

The dedicated frozen-executor collection/evaluation factory preserves the exact
previous diagnostic configuration, including its zeroed nominal reward weights;
do not silently change accepted dataset or checkpoint rollout behavior during
ownership migration. Existing standalone drivers use canonical imports/factories
while preserving their filenames/arguments and data roles. Component snapshots
must hash the actual canonical implementation rather than compatibility shims.

No generic registry/importer/play/demo edits, dependency changes, new data
collection or training. Verify task discovery, old/new import identity, old task
preservation, canonical environment/runner contracts, actual frozen-config parity,
actual best/last weights-only reload and accepted-bundle read-only preflight.
Update task docs/changelog and mainline TODO; retain deferred low-speed work.

Completed validation: 117 targeted regression tests passed, then all five new
task tests passed after type-narrowing cleanup. make check and docs passed (one
external inventory warning). All 27 old task IDs remain; the new ID makes 28.
The frozen diagnostic configuration matches its pre-migration snapshot and five
moved implementations retain their source bytes. Actual risk best/last and legacy
Student weights reload strictly; accepted matched-data CPU preflight passes
without fitting. Runtime tests use synthetic PLY fixtures because the historical
default PLY is absent; real-scene GPU rendering was not repeated. Evidence:
`validation/depth-vision-task-migration-2026-11-28.md`.

2026-11-30 additive follow-up: task-local `command_control.py` and G1
`command_cfg.py` now compose an initialized upstream RSL VecEnv wrapper with a
frozen locomotion executor. The standalone trainer uses a one-action upper PPO
policy; it does not change the registered task's original 29-action contract.
Actual 100-update training, final-checkpoint recovery and eight closed-loop
comparisons completed, but joint acceptance failed. This extends the task beyond
the migration-only scope above; it does not retroactively claim trained safe
control. See `mjlab-3dgs-command-policy.md` and
`validation/depth-vision-command-pilot-2026-11-30.md`.
