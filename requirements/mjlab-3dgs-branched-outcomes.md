# Same-state candidate execution: pilot contract

Priority update2026-11-29: additional state/contrast coverage and speed ranking
are deferred at the user's request. Preserve the verified pilot, but prioritize
closed-loop joint acceptance; no new branch collection/training is scheduled now.

2026-11-29 scope: implement task-local in-place branching for the supported
frozen G1 stateless MLP, one world, no actuator delays. Existing upstream/core
has no complete environment snapshot API; do not invent a partial qpos/qvel
restore and call it complete. Reuse the existing evaluation run/hooks, scene,
spawn validator, command injection, stop conditions and outcome-target function.

Initial GPU probes showed repeated seeded prefixes are not bit-identical: RNG
and contact history matched but physics, control and visible/history states did
not. Reject replay as same-state supervision rather than loosening tolerances.
Execute each group's prefix once, then clone raw Warp data plus Python/Torch
runtime buffer bindings, histories, controller/sensor state and RNG. Restore raw
arrays in place to preserve graph addresses; restore rebound Python buffers too.
The fixed-model profile has no interval events, delayed/custom actuators or
recurrent actor. Static model/config/scene handles are intentionally excluded;
this is not a generic snapshot API for arbitrary tasks or mutable models.

Freeze anchor times and candidate draws before seeing outcomes. Save and
compare exact fork physics integration inputs, visible inputs, observation
delay/history/corruption state, action/contact memory, counters and RNG; check
prefix observation/state digest as well. Require a stateless MLP and reject
unsupported delayed/custom actuators. This is a supported-profile replay contract,
not a general environment snapshot/restore implementation. A real four-candidate
GPU probe passed exact restored-state identity after the replay approach failed.

Use train scenarios only for the pilot, no validation/test adaptation. Store one
initial visible-input sample and one actually executed future-horizon outcome
per branch; later divergent states are not extra matched counterfactual examples.
Stops before an anchor are explicit unavailable groups. Other early stops censor
the future label; unknown is never safe. All candidates in a matched group share
the prefix and fork state, and differ only in the externally injected candidate.

Start with left_open/both_open, reset40, anchors50/150 control steps, four locally
sampled forward strata[0,0.7], common prefix[0.5,0,0],50-step horizon. These are
predeclared pilot sampling choices, not runtime scene/velocity rules or a guarantee
of hazard contrast. Report reachable matched groups and actual safe/hazard
contrasts. Keep a separate branched schema that old offline readers reject.
No model fitting, runtime gate, split changes or low-speed compensation.

Implemented/verified: in-place task-local forks, four actual GPU groups/16 branches,
exact restored evidence and independent raw-label/tracking-target audit passed.
38 tests, make check and docs pass. All16 outcomes are event-free and no candidate
contrast is observed, so conditional-training coverage remains unready. The
initial validator's metadata-field mismatch was corrected transparently while
preserving original audit/source/data. See
`validation/branched-execution-pilot-2026-11-29.md`.
