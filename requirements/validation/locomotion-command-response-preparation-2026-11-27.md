# User velocity checkpoint and command-response verification preparation

User identifies `logs/rsl_rl/g1_velocity/2026-10-24_16-15-47` as the previously
trained velocity tracker. Select model_29999.pt by largest iteration number
(not a performance-based selection among601 saved checkpoints). SHA256:
`8ebe3be70a4078e24d07b13bde8be567e7096fd45335c263b8d269b82ac9a5ff`.
Existing blind_reference remains model_99.pt, SHA256:
`cc2a17909d774af9071633b3d27a2d099a4bd9c1419b611fbbbf31a29d80f417`.
Do not replace old experiment provenance or claim that previous blind-policy
outcomes describe the user's different model.

Compatibility checked:checkpoint99-dimensional actor input/29 actions, saved
actor term names/order and sensor params, unscaled command, actuator action
scales, decimation4/timestep0.005 match current evaluation. The real frozen MLP
and normalization state load strictly through the existing runner. This confirms
the tested interface, not identity of every historical physics/software detail
or guaranteed transfer from its training terrain.

CPU physics prechecks preserve current scene collision geometry/dynamics but
omit Gaussian rendering and replace camera input with a synthetic fixed tensor.
The actor consumes no camera input and no gate is enabled. Each constant-command
case starts from the same free-scene reset and runs200steps/4seconds. Last1second:

| Checkpoint | vx command | Mean measured vx | vx MAE |
| --- | --- | --- | --- |
| User velocity |0.2 |0.000239 |0.199761 |
| Blind reference |0.2 |0.000073 |0.199927 |
| User velocity |0.5 |0.460246 |0.039754 |

All three reach the horizon without obstacle contact/fall. Original model files
are unchanged. Reports retained under
artifacts/p10-safety-data/command-response-cpu-precheck/.
These are CPU/synthetic-camera checks, not the full-rendered GPU matrix. The
low-command response difference motivates measuring starts and braking profiles;
do not infer a universal deadzone threshold or blame a unique training/physics
cause. Do not apply an arbitrary minimum-speed or zero-command correction.

New measurement entry:
scripts/benchmarks/measure_locomotion_command_response.py
reuses the standalone joint evaluator and its all-body contact, region, finite-
state, checkpoint/scene provenance and frozen-actor input protections. An
optional command-provider callback overrides only the actor's explicit command
before normalization. Current G1 actor's other inputs are proprioception; the
environment command manager retains the catalog value (reported explicitly).
Default existing evaluation calls do not use the callback and remain unchanged.
No Student/rule gate is active in response profiles. Nominal-mode alpha-based
gate statistics are not stop-request criteria for these profiles.

Profiles are experiment excitation, not control rules:

- Constant:requested(vx,vy,wz) for4seconds.
- Brake:forward(0.5,0,0) for2seconds, requested twist for3, zero for2.

Record all transitions and per-phase command/actual velocity, tracking error
and variation. A final1second analysis window is reported only when observed in
full; early contact/fall/errors leave unobserved/censored phases with null final
metrics, rather than zero errors. A populated final window is not proof of a
steady state; its measured standard deviation is also retained. Frame durations
must be integer control steps and commands finite. Supports three-axis inputs;
the first matrix covers forward speeds only and does not test direction transfer.

User GPU entry:

`bash artifacts/p10-safety-data/run-command-response.sh`

It compares both actors, seed42, free scene, full configured Gaussian camera and
matched physics. Per actor:nine constant speeds0/0.05/0.1/0.15/0.2/0.25/0.3/0.4/0.5,
plus braking to0.1/0.2/0.3:24 cases total. Output command-response-* contains raw
JSON traces, source snapshots and summary.csv/json with per-phase results.
Errors/missing cases and partial windows remain visible; no fitted compensation
or aggregate safety claim. Existing checkpoints/data and held-out test are unused
for tuning and remain unchanged.

Local verification:19 targeted tests pass (one existing Torch JIT warning),
make check and docs build pass (docs external intersphinx warning). Tests cover
profile boundaries, three-axis commands, finite timing validation, phase
censoring and actual pre-action actor-command/trace alignment, including the
previous gate path without a callback. Launcher syntax/stub tests verify24
evaluation calls plus summary; injected execution failure is retained while
other cases continue and the launcher exits nonzero. Synthetic summary verifies
missing/partial cases retain null final responses. git diff --check passes.

Pending: user full-rendered GPU sweep, then response/initial-motion dependence
comparison and a decision about the appropriate frozen low-level reference for
future transferable risk/velocity-control work. No new training was started.
