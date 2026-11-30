# Matched execution-outcome bundle: GPU review

Reviewed `artifacts/p10-safety-data/matched-outcomes-8paxog2s/` after the user
completed all 48 collections. Re-running the full raw-data audit in a temporary
output directory produces exactly the submitted audit.json. Original audit,
manifests, tensors and logs are preserved. All integrity, matching, split-state
isolation and class-exposure checks pass; baseline_data_ready=true is confirmed.
This accepts baseline data readiness, not a learned controller's safety.

## Data and exposure

Counts below are per risk channel. Collision and instability labels are identical
throughout this bundle because every observed collision also triggers nonfoot
ground contact at the same terminal transition.

| Measure | Train | Validation |
| --- | --- | --- |
| Episodes | 36 | 12 |
| Samples | 10,402 | 2,205 |
| Eventful episodes | 3 | 9 |
| Positive 1 s windows | 150 | 450 |
| Complete event-free windows | 8,635 | 1,608 |
| Unknown/right-censored windows | 1,617 | 147 |
| Complete tracking windows | 8,638 | 1,617 |

Total exposure is 12,607 transitions. Overlapping positive windows are not
independent events: there are only three hazardous training episodes. All unknown
labels and tracking masks match the explicit future-window definitions. These
are ungated executed candidates, so recorded collisions are supervision, not
failures of an active learned safety controller. No fell_over or pelvis_too_low
flags occur. The minimum recorded root height is 0.7453 m.

## Actual matching and provenance

Each of 12 scenario/reset groups contains four candidates. Each group has exactly
one accepted qpos/qvel fingerprint and one initial captured camera/proprioception
fingerprint. Thus matching is established from actual recorded state/input,
not inferred solely from seeds. No initial physics-state fingerprints overlap
between train and validation. Entire groups remain within their catalog role:
free/left_open/both_open train seeds10--12 and right_open validation seeds110--112.
No original held-out test is collected or inferred.

Four candidates are independently sampled per split and crossed with every start:
train vx approximately [0.05581,0.24420,0.35368,0.53170]; validation
[0.00917,0.31223,0.44722,0.52961] m/s. The actor, desired command [0.5,0,0],
full Gaussian asset, seven-frame 64x48 visible-only camera, one-world/no-reset
protocol and one-second outcome horizon remain frozen. Initial matching does
not imply that later diverged trajectory states are counterfactual pairs.

The recheck verifies sample hashes, source snapshots, role flags, candidate and
measured-twist alignment, label/mask dtypes, future-window labels, tracking errors,
camera ranges/validity and common recorded build/scene identity. Additional checks
confirm current source snapshots, visual/collision asset hashes and the actor
checkpoint match recorded provenance. Mean temporal camera validity per episode
ranges from 0.9009 to 0.9711; this is not proof that every candidate path is visible.

Audit SHA256:
`145e41468183fdf3a52e9c8214eba5e7b9a8c9d8a79e2e0e5e4aaff800cc2a46`.
Frozen plan SHA256:
`7857285029634ea47d2eb38c8c0e0aad39cc70419d5939b702b1b1ade4de5b71`.
Checkpoint remains user model_29999, SHA256
`8ebe3be70a4078e24d07b13bde8be567e7096fd45335c263b8d269b82ac9a5ff`.

## Limits and next baseline

Validation is substantially more hazardous than training: eventful episodes are
9/12 versus 3/36. Training events occur only at left_open/reset12/candidate3 and
both_open/reset12/candidates2--3. Validation's candidates1--3 contact in every
reset, while candidate0 completes horizon. Preserve this difficult validation
distribution; do not rebalance it, tune thresholds or select a speed cutoff from
these outcomes. With identical two-channel targets, separate collision versus
instability prediction remains untested.

Accept this frozen bundle for the first masked offline risk/tracking baseline
experiment. Use only camera, command-free proprioception and nominal/candidate
commands as predictors; events/future motion remain supervision. Respect unknown
risk and incomplete tracking masks. Train preprocessing and loss weighting must
come from train data only; evaluate validation as held-out episodes/groups and
report its event/window counts. Risk/calibration quality and candidate dependence
must be measured, not inferred from data readiness.

No new model fitting, prediction, threshold selection or runtime integration
occurred in this review. Low-speed/multi-axis locomotion work remains deferred.
This bundle is forward-only and uses one apartment, so it cannot establish
cross-scene transfer, arbitrary-direction safety or the full safe-tracking goal.

Saved extra artifacts: independent-review.json, independent-review.py,
review-summary.csv and matched-coverage-review.png. The plot shows exposure and
contact outcomes, not safety-model scores. Local checks consist of the real-data
re-audit and git diff --check; runtime code is unchanged in this review.
