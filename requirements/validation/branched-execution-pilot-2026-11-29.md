# Same-state execution pilot — 2026-11-29

Implemented and verified task-local in-place state forks for the supported G1
executor. Actual GPU pilot: `artifacts/p10-safety-data/branched-pilot-eg7al0_j`.
Four state groups and16 candidate executions completed with zero execution errors.
Fresh corrected raw audit and independent reconstruction pass. Mechanism proof
is accepted; conditional risk-training coverage is not ready.

## Why in-place forks

Two independent GPU prefix probes with identical seed/prefix did not reproduce
bit-identical state. RNG/contact memory agreed, but physics, control and visible/
observation-history signatures differed. Those probes are rejected as same-state
supervision, with evidence at `rejected-replay-probes.json` and the referenced
`/tmp/branched-replay-probe-{1,2}` paths. No tolerance was relaxed to accept them.

The replacement executes the common prefix once per group. `ExecutorFork` copies
raw Warp data and mutable Python/Torch runtime state, preserving aliases and
restoring original buffer bindings when branches reassign caches. Array copies
restore in place to preserve CUDA graph addresses. Python/NumPy/Torch CPU/device
RNG and local generators are restored. Static model/config/scene/native handles
remain shared: no future interval model randomization, custom/delayed actuators,
recurrent actor or visual-policy memory is supported. The current frozen G1 MLP
and one-world/no-auto-reset profile are explicitly checked. This is not a generic
environment checkpoint API for arbitrary tasks.

Before each candidate, physics integration inputs (including actuator history,
warmstart/control/applied forces/mocap/equality state), initial camera/proprioception,
observation delay/history/corruption memory, action/contact buffers, counters and
RNG must match the original fork exactly. Complete per-branch raw fork evidence
and component signatures are saved. The earlier four-candidate GPU probe at
`/tmp/branched-snapshot-probe-1` also passed exact restoration.

## Frozen pilot and result

Train-only left_open/both_open, reset40, anchors50/150 control steps; one prefix
command[0.5,0,0], four locally seeded forward-speed strata[0,0.7] at each anchor,
50-step future horizon (1s). Candidate draws/times were frozen before outcomes.
These are sampling choices, not scene-dependent control rules.

| Evidence | Result |
|---|---:|
| Planned/reachable/matched state groups | 4/4/4 |
| Unavailable anchors | 0 |
| Candidate executions / initial-state samples | 16/16 |
| Executed future control transitions | 800 |
| Complete tracking windows | 16 |
| Positive risk labels, each channel | 0 |
| Known event-free labels, each channel | 16 |
| Unknown risk labels, each channel | 0 |
| Same-state safe/hazard contrast groups, each channel | 0 |

All branches complete their full horizon without contact/instability. The four
anchors come from only two scenario/reset roots and correlated time prefixes;
they are not four independently reset trajectories. Only one initial visible
sample per branch is supervised. The800 later divergent transitions are raw
outcome evidence, not800 matched counterfactual training examples.

The schema `same_state_branched_execution_v1` is separate from older outcome
data. The existing trainer rejects this pilot at preflight, and individual records
remain usable_for_training=false. No model fitting, validation/test collection,
runtime gate or low-speed compensation occurred. Completion of a one-second
event-free horizon is not successful velocity tracking or safe-control acceptance.

## Audit correction and provenance

The original pilot exited with collection_proof_passed=false because its validator
expected `actor_layout`, while this collector records `actor_command_slice` and
the actual raw fork/proprioception tensors. The original audit is preserved at
`audit-initial-metadata-error.json`, and original sources/plans/data were not
rewritten. The correction checks the actual recorded command slice, raw tensor
layouts, sample/fork identities and targets. Source archives must match the
frozen collection plan; a post-hoc audit need not have identical code bytes to
the collector's original validator. Its own implementation hash is recorded
separately in `audit.json`. Live collection still enforces frozen current sources.

The corrected audit passes all four groups with collection_proof_passed=true and
contrast_groups_per_channel=[0,0]. It verifies scene/build/camera/checkpoint
identity, visible-only camera geometry, no reset/gate intervention, prefix/candidate
command alignment, exact component identities, initial sample layouts, raw
future labels/censoring/tracking errors and role isolation.

`independent-review.py` rechecks frozen source archives, raw fork identities and
initial visible tensors, then reconstructs event labels/masks/exposure directly
from actual future traces/termination flags. Tracking targets are recomputed as
direct measured-command absolute means, independently of the collection target
function. `independent-review.json` and `branch-review.json` record all16 branches.
There is no new policy/model inference in this post-hoc review.

## Implementation and checks

Task-local modules: `depth_vision/branching.py`, `depth_vision/fork_state.py`.
Standalone drivers: `collect_branched_execution_outcomes.py` and
`run_branched_execution_pilot.py`. The existing project-specific evaluator receives
one optional appended rollout_driver callback; its default rollout path remains
unchanged. No shared environment/simulation/manager/robot/registry/play/demo source
was changed. Private runtime state access is localized to the supported task;
future upstream changes or other profiles require renewed restoration validation.

38 focused tests pass (8.32s; one existing Torch JIT warning), including censored
future targets, exact history/pointer sensitivity, alias/rebinding/history/RNG
restoration across branches, unavailable anchors, unknown-to-safe rejection,
nearly-equal-state rejection and existing evaluator/collection regressions.
`make check` passes format/lint/ty/pyright. Docs succeed with one external inventory
warning; `git diff --check` passes. Logs:
`/tmp/branched-pilot-tests-final.log`, `/tmp/branched-pilot-check.log`,
`/tmp/branched-pilot-docs.log`, `/tmp/branched-pilot-formal.log`,
`/tmp/branched-pilot-audit-final.log`, `/tmp/branched-pilot-independent-review.log`.

## Next decision

Mark the supported same-state execution mechanism verified. All16 labels are
event-free, so do not fit a new risk model on this pilot or claim learned candidate
ranking. Next, predeclare broader training prefix-state/time/seed coverage and
collect actual branch outcomes to obtain same-state short-horizon contrasts.
Keep all anchors from a trajectory root in one role, preserve old validation/test
data, and retain unavailable/censored cases rather than hand-labeling them safe.
No new sampling expansion or model fit was started automatically in this step.
