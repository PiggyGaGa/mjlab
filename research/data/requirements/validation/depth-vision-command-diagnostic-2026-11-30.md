# Train-side command-policy diagnostics and scale follow-up

The preceding 100-update pilot failed joint acceptance. This follow-up keeps its
checkpoint fixed for diagnosis, with no validation/test data, threshold fitting,
bottom-policy updates or candidate ranking.

## Frozen train-only comparison

`artifacts/p10-safety-data/command-diagnostic-zs_j6lbr` contains six actual GPU
rollouts: train poses free/left_open/both_open, seed0, deterministic and original
stochastic action modes, at most500 steps each. No optimizer runs here. These
are separate rollouts, not same-state counterfactual trials. All sources and
original checkpoint identities are preserved and checked, and actor state is
unchanged by input probes/inference.

| Scene | Mode | Mean alpha | Mean vx (m/s) | Mean absolute per-step alpha change |
|---|---|---|---|---|
| free | deterministic | 0.52564 | 0.10056 | 0.04173 |
| free | stochastic | 0.53526 | 0.09349 | 0.23919 |
| left_open | deterministic | 0.53504 | 0.10912 | 0.03396 |
| left_open | stochastic | 0.53235 | 0.03168 | 0.24054 |
| both_open | deterministic | 0.53684 | 0.11189 | 0.03701 |
| both_open | stochastic | 0.53439 | 0.10377 | 0.24480 |

Deterministic left_open contacts at step488; all other diagnostic cases reach
the horizon. Lower mean speed in a different stochastic rollout is not causal
evidence that action noise alone caused failure. Both modes have low goal
retention. Zero-camera probes change alpha by a mean absolute0.0067–0.0143;
the model has a nonzero but small response on these sampled inputs. Zeroing and
history reversal can be out of distribution and do not establish visual utility,
visual irrelevance, causal scene discrimination or safe stopping.

The first collector's generic external-profile summary labels issued commands
as goals and alpha=1. Raw files are preserved. `upper_commands` separately stores
the actual original goals/scales/logits; the independent review recomputes all
reported diagnostics from those records, not the generic alpha/nominal summary.
The collector now restores goal/scale metadata before summarization. A focused
regression test ensures physical commands/measured velocities are unchanged.

## Reward phase verification

Directly comparing reward terms with final trace velocities does not match
exactly. The existing environment explicitly computes reward from derived
quantities one physics substep before its final `forward()`; the evaluation trace
reads post-forward velocities. That is distinct from the auto-reset issue already
covered by the frozen wrapper tests. No shared stepping behavior was changed.
The long diagnostic did not save reward-phase errors, so exact reward-math
verification is limited for those records. A separate50-step-per-case run now
records the cached reward-phase error alongside physical reward terms, to verify
their relationship without equating them to final-forward observations.

The six short GPU cases in `command-diagnostic-nxwx95dj` now independently pass
exact reward-math checks against those cached errors. The mean difference between
reward-phase and final-forward error norms is0.00226–0.00382 on these50-step
windows. This does not establish the cause of poor control, nor justify changing
core stepping. Corrected goal/alpha metadata and all original physical trace
fields are verified. Both diagnostic batches preserve raw data and source hashes.

28 focused tests, `make check` and documentation build pass. No new generic
play/demo, dependency, shared stepping or bottom-policy changes are involved.

## Predeclared scale follow-up

`artifacts/p10-safety-data/command-ppo-rmcfsmyb`: fresh seed0, eight worlds,
300 updates (57600 transitions), identical rewards, model, Gaussian distribution,
learning rate, scene assets and train-only spawn mixture. Only final iteration299
is evaluated with the original four-scene nominal/controller matrix and original
criteria. This changes training scale and is not a controlled single-factor
ablation. It does not assume longer training will solve the problem.

`training-complete.json` is persisted before evaluation, including actual spawn
counts, frozen-state digest and checkpoint identity. Training and final joint
evaluation are complete. Actual train spawn counts are43/44/33. The full frozen
executor state digest is
`08e402a112adb5398cf1788e89a680c8259acf710ceccf605b9c634c29f13e2b`;
the original actor file remains unchanged. Final iteration299 checkpoint SHA256:
`7798d69acd0d128ec68f2c97f1b983cf743a2e9c901d546816298e0e148b851b`.
All300 logged loss updates and actor/critic weights are finite; saved trainable
weights changed, strict reload passes, and evaluation does not change policy state.

Eight final-checkpoint rollouts completed with zero execution errors. Independent
review checks source snapshots, checkpoint identities, original goal/scaling,
actual trace metrics, camera protocol and the original verdict. Evidence includes
`training-complete.json`, `independent-review.json`, `acceptance.json` and
`pilot-comparison.png`, with audit/plot sources and the complete run log.

| Scene | Complete / healthy | vx issued MAE (m/s) | Mean alpha | Displacement (m) |
|---|---|---|---|---|
| free | yes / yes | 0.06327 | 0.12913 | 0.03667 |
| left_open | yes / yes | 0.06211 | 0.12659 | 0.03626 |
| both_open | yes / yes | 0.06495 | 0.13272 | 0.03724 |
| right_open | yes / yes | 0.06657 | 0.13631 | 0.03782 |

All four500-step controller traces pass contact/health and issued-command MAE,
but free displacement retention is only0.8258%, versus the unchanged90% criterion;
free command retention also fails. **Joint acceptance remains false.** The new
model mostly requests small velocities and barely moves even without obstacles.
Zero contacts in this trial do not demonstrate selective hazard-dependent stopping.
The100-update pilot retained26.09% displacement, so this scale follow-up does not
replace the earlier baseline. Because parallelism and training budget both
changed, this is not a causal attribution to either factor in isolation.

Increasing training scale did not resolve this tested configuration. Subsequent
work should first test nominal-behavior-preserving upper-policy initialization,
exploration over the executor's response timescale and separation of high-level
task objectives from inherited low-level style rewards. These are open hypotheses,
not implemented fixes or diagnosed unique causes. Continue train-only mechanism
checks before another frozen joint test; do not fit scene-direction rules, relax
acceptance, reopen bottom-policy low-speed tuning or start candidate ranking.
