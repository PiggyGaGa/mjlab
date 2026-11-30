# P10 safety-velocity closed-loop sampling resources

Status: task-specific benchmark implemented and locally validated; bounded
one/four/eight/sixteen-world GPU sampling baseline completed and audited. Actual
PPO/optimizer memory capacity remains outside this experiment's acceptance.

The main task remains safe velocity tracking in a 3DGS environment. This step
measures the existing frozen locomotion actor behind the Depth-Stop safety gate,
not an untrained generic vision PPO actor. The output will guide parallel rollout
collection for subsequent safety-policy work. It does not reopen P7's closed rule
calibration/36-case acceptance, initiate a new training run or change thresholds.

Use the existing Depth-Stop configuration factory and checkpoint loader. Retain
full Gaussian assets, task-default depth resolution/history, contacts and command
semantics. Record scenario, spawn, checkpoint/assets/configuration and installed
runtime provenance. Begin with free and both_open at one/four worlds; larger
world counts follow after auditing these baseline results. GPU commands are handed
to the user; do not change drivers or install/upgrade MuJoCo/Warp.

Measure complete policy/depth/safety/environment cycles with warmup and repeated
rollouts. Disable auto reset so terminal/contact diagnostics are not erased, and
end a measured repetition at its first terminal/nonfinite/overflow condition.
Incomplete repetitions cannot serve as healthy throughput evidence. Keep the
frozen actor and gate; do not run optimizer updates. This is rollout sampling
throughput/memory, not PPO training throughput or maximum training capacity.

Record per-world safe and nominal command tracking error, intervention/mode
counts, observed base-obstacle contact/history, termination causes, finite-state
checks and overflow, plus wall time/env steps/s and peak Torch allocation/reserve.
Diagnostics are included in timing and require a per-step host health check;
this is a monitored closed-loop workload, not pure physics or renderer speed.
Contact truth is evaluation-only and must never enter the actor or safety gate.
Short diagnostic runs cannot establish formal safety, recovery or unseen-scene
generalization. PyTorch memory counters exclude browser/driver and non-Torch
allocations, so report process/device memory separately when available.

Implemented entry point: `scripts/benchmarks/measure_safe_velocity_throughput.py`.
The existing configuration factory is composed before constructing the environment,
preserving the map's contact-sensor binding. No runtime/shared play/demo code changes.
Use reset-produced observations directly to avoid advancing the stateful gate an
extra time before the first action. Snapshot pre-action commands/modes because
adapter state may mutate during the next observation. Compare safe and nominal
commands separately to distinguish compliance with an intervention from tracking
the original request. Body contact diagnostics are not formal outcomes.

Per-repetition health failure bits: termination=1, nonfinite=2, overflow=4.
Exclude nonfinite tracking samples without emitting invalid JSON; stop the entire
multi-world repetition rather than keep benchmarking dead worlds. Failed reports
retain completed partial samples and warmup diagnostics. Contacts alone remain
reported as observations, not silently relabeled safe. Same-seed repetitions are
runtime repeats, not independent safety seeds. Peak Torch memory includes initialized
runner/storage and excludes non-Torch allocations. Device usage endpoints are not
peaks; actual PPO update/optimizer memory remains unmeasured.

Desktop initial matrix:

```bash
bash artifacts/p10-vision-matrix/run-safe-velocity-throughput.sh
```

It uses the existing blind conservative seed42 `model_99.pt`, two existing
scenarios, one/four worlds, fifty warmup steps and three 500-step repetitions.
Each case runs in a fresh process; failures are saved and other cases continue.
No viewer/browser is started. Fresh reports/logs go to
`artifacts/p10-vision-matrix/safe-velocity-throughput-XXXXXXXX/`.
Checkpoint loading may migrate keys in memory using the existing runner, but does
not save a checkpoint; a final file hash check confirms the original is unchanged.
Installed MuJoCo/Warp files, original scene/collision assets and checkpoint hashes
are recorded. Shader/browser performance and formal safety outcomes are outside
the reported completion status.

Local validation: 58 focused tests passed, including the new config/rollout metrics
tests and existing safety baseline/acceptance helpers, with one Torch JIT warning.
Checks cover unchanged full-depth task inputs, pre-action snapshot semantics,
safe-versus-nominal tracking error, intervention/contact counters and stopping on
termination/nonfinite/overflow. Reset observations are reused without an extra
stateful gate evaluation. These CPU tests do not execute the real CUDA rollout.
`make check` passed Ruff, ty and pyright; docs built with one external inventory
network warning. Launcher syntax and four stubbed case invocations passed.
The CUDA-hidden command wrote an explicit failed report and exited nonzero;
it did not substitute CPU timing for GPU acceptance. `git diff --check` passed.

Hashing inputs precedes environment construction, so initialization timing is not
a cold-disk benchmark. Tracking measurements compare pre-action commands with
post-step velocity, retaining normal response lag. A completed resource report
still requires reviewing contact/termination diagnostics before selecting a
sampling configuration; no recommendation or speed/safety claim is made yet.

First desktop attempt `safe-velocity-throughput-iacwiEnj` failed all four cases
during warmup contact diagnostics, before any throughput acceptance. Scene registers
both aggregate ContactSensor objects and their internal BuiltinSensor fields with
the same name prefix. The initial prefix scan incorrectly asserted that every
matching registry entry was an aggregate sensor. Fix: resolve exactly the sensor
names already bound to the task's `base_obstacle_collision` reward, retaining
found/history/current-force semantics and requiring valid aggregate sensors.
Missing or mistyped configured diagnostics remain explicit errors, never zero
contacts by default. No task thresholds or policy inputs changed. Regression tests
construct the real mixed Scene registry on CPU and supply per-world contact data.
These tests cover found, transient force history, current-force fallback and no
contact. The failed GPU attempt remains preserved; rerun results were pending at
the fix handoff and were subsequently audited below.
Post-fix validation: eleven benchmark tests passed with one existing Torch JIT
warning; `make check` passed Ruff, ty and pyright, and `git diff --check` passed.
All four saved first-attempt reports were audited as failed with zero measured
samples. The real mixed registry regression runs on CPU without substituting mock
sensor types; only its data values are injected. GPU execution had not been rerun
at that fix handoff.

Subsequent GPU rerun `safe-velocity-throughput-lZ7Rkrfn` completed all four cases,
three 500-step repeats each. Provenance, sample counts, diagnostics and throughput
medians were audited. One/four-world medians: free 18.990/55.674 env steps/s,
both_open 19.949/59.003. No terminal/nonfinite/overflow or base contact was recorded.
Nonzero free interventions and all-brake both_open modes remain explicit limits,
not new safety-acceptance outcomes. See the
[initial resource audit](validation/p10-safe-velocity-throughput-2026-11-26.md).

The local launcher now optionally accepts positive world counts, preserving the
one/four-world default. Next bounded extension:

```bash
bash artifacts/p10-vision-matrix/run-safe-velocity-throughput.sh 8 16
```

All other case parameters remain identical. The subsequent eight/sixteen-world
results in `safe-velocity-throughput-UwDQsRRC` have now been audited: all four cases
completed, no recorded contact/terminal/nonfinite/overflow; free 79.987/125.388 and
both_open 102.421/139.668 aggregate env steps/s. See the resource audit for hashes,
mode/tracking limits and memory caveats. Sixteen worlds is the current sampling
candidate within the tested range, not a maximum or formal safety decision.
The bounded sampling step is complete; actual PPO training/optimizer capacity
remains unmeasured. No further world-count sweep is needed for this subtask.
