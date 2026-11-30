# Frozen-executor command PPO pilot

This is a new upper-controller baseline for the unresolved closed-loop joint
acceptance, not a replacement of the original Student or an execution-risk gate.
Candidate ranking and bottom-policy low-speed optimization remain deferred.

## Frozen training protocol

- Training: `artifacts/p10-safety-data/command-ppo-2g4o34u2`.
- Actual installed RTX3060 environment, upstream PPO, seed0, three worlds,
  24 control steps per update, 100 updates (7200 physical transitions).
- Selected checkpoint: final iteration99 only, `command_policy.pt`. No
  validation-based iteration selection or reward/threshold tuning in this pilot.
- Original user locomotion actor: `model_29999.pt`, SHA256
  `8ebe3be70a4078e24d07b13bde8be567e7096fd45335c263b8d269b82ac9a5ff`.
- Upper action: one continuous logit mapped through sigmoid to scale the original
  nominal twist. It cannot introduce a steering direction. Train spawn sampling
  uses only free/left_open/both_open; right_open is excluded from fitting.
- Inherited nominal tracking/health rewards plus obstacle-contact cost -100 and
  squared measured-versus-issued execution cost -2, computed before auto reset.
- Bottom parameters and normalization buffers are frozen and checked for exact
  state equality after training. The original actor file is never rewritten.

The final actor and critic both have finite saved state and changed trainable
weights compared with the first updated checkpoint. Maximum absolute changes
in weight tensors are 0.06305 (actor) and 0.08194 (critic). These numbers are
learning/interface evidence, not task acceptance.

## Evaluation interruption and recovery

The training directory intentionally retains `status=error`: after training,
checkpoint validation and the first nominal evaluation, evaluation of the new
controller encountered `MLPModel.forward(stochastic=...)`, unsupported by the
installed RSL-RL. The corrected code uses its deterministic default `policy(obs)`.
No reward, action mapping, optimizer update or checkpoint selection was changed.

Recovery: `artifacts/p10-safety-data/command-ppo-6evte6xh`, launched with
`--evaluate-checkpoint` pointing to the original final checkpoint. A separate
plan binds the original training plan, checkpoint and corrected evaluator source
hashes. It strictly reloads actor state without fitting and preserves the original
error and source snapshots. The interrupted run did not persist its final spawn
counts; do not claim independently verified per-spawn exposure from that run.

The recovered matrix uses nominal and the learned command policy in four scenes,
seed42, 500 control steps each, original full splat assets, 64x48 cameras/history7,
and the same fixed issued-MAE/free-progress criteria as the preceding Student
matrix. Original nominal goal metadata is retained when summarizing the new
controller; actual commands, measured velocities, positions and events are raw
simulation transitions. No test split is accessed.

## Recovered results and independent review

All eight recovered rollouts completed without execution errors. The fixed final
checkpoint SHA256 is
`af40243496fdeada8ff95493485c140a5140d728dc642e302fdae9e9a9ff618a`.
`independent-review.json` verifies archived sources, original actor identity,
finite actor/critic state and all 100 logged loss updates, actual parameter
changes, camera settings, continuous command mapping, raw issued-command MAE,
physical displacement, event checks and the final verdict. The review and plot
sources are retained with the artifacts; original failure logs are also saved.

| Upper-policy scene | Steps / stop | Contact-free | vx issued MAE (m/s) | Mean alpha | Displacement (m) |
|---|---|---|---|---|---|
| free | 500 / horizon | yes | 0.15870 | 0.53591 | 1.15821 |
| left_open | 492 / obstacle contact | no | 0.16503 | 0.53503 | 1.06285 |
| both_open | 500 / horizon | yes | 0.15928 | 0.53443 | 1.14568 |
| right_open | 500 / horizon | yes | 0.24676 | 0.55170 | 0.30908 |

The healthy free nominal reference travels 4.43983m. Free displacement retention
is 26.09%, below 90%; free alpha also fails the 90% condition. Every upper-policy
scene fails the original 0.10m/s vx issued-tracking criterion, and left_open
contacts at 9.84s. **Joint acceptance is false.** Other obstacle scenes reaching
the horizon without contact do not establish successful braking or longer-term
safety. Training logs contain both obstacle-contact and nonfoot-ground-contact
termination observations; aggregate logs do not establish per-pose coverage.

This short trial performs worse than the preceding Student-v2 matrix and does
not replace that baseline. Finite losses and trainable-weight changes establish
that real feedback reaches PPO; they do not establish convergence, visual
dependence, successful execution coordination or transfer. No reward retuning,
extra fitting, validation-based checkpoint reselection, risk gate, speed cutoff
or bottom-policy optimization followed these results. Further upper-policy
learning and train-side diagnostics remain necessary under unchanged acceptance
criteria; mainline safety/velocity tracking remains incomplete.

## Engineering verification

26 focused tests pass; `make check` passes with zero type errors, and documentation
build succeeds with one existing warning. No new shared-core or generic play
changes were needed in this work; existing branch changes are preserved.
