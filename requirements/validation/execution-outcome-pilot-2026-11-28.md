# Actual execution-outcome pilot: GPU data review

User completed `artifacts/p10-safety-data/execution-outcome-pilot-oO4aAdGv/`.
Twelve train-only episodes finish without execution errors: free/left_open/
both_open x seeds 0--3. Four stop at robot-obstacle contact; eight complete the
300-step horizon. The four contact transitions also trigger nonfoot ground
contact; no fell_over or pelvis_too_low flags are set. Minimum root height is
0.7517 m. Intentional hazardous outcomes are data, not safety acceptance.

## Independent integrity and label checks

All 3,125 samples and labels were checked by the run's independent-review.py.
It loads tensors read-only, verifies sample/manifest, checkpoint, scene and
archived source hashes, and independently recomputes every future window with an
explicit loop rather than calling the production prefix-sum target implementation.

Checked camera shape N x 7 x 2 x 48 x 64, normalized finite depth and binary
validity; proprioception N x 96; nominal/candidate/measured twists N x 3; exact
captured/trace command and measured-motion alignment. Actor layout removes only
the three-dimensional command term. Predictor input keys exclude world pose,
future measurements, events and teacher labels. Source callbacks/tests establish
pre-action timing; the saved data alone cannot prove physical image timestamps.

All runs use full Gaussian assets, actual camera BVH groups [1,2], no teacher rays,
one CUDA world, no auto reset, dt=0.02, horizon=50 steps/1 second and the frozen
user actor SHA256
`8ebe3be70a4078e24d07b13bde8be567e7096fd45335c263b8d269b82ac9a5ff`.
Recorded installed build, camera, source scene, actor layout and reset ranges
match across runs. Source and effective candidate commands match within float32
representation. Desired nominal command stays [0.5,0,0]. Every trial holds its
candidate for the entire reset-free episode. There are no captured-but-unexecuted
samples. Contact/instability events occur only on terminal transitions.

For each risk channel:

| Label/exposure | Count |
| --- | --- |
| Observed event within 1 second | 200 |
| Fully observed event-free 1 second | 2,533 |
| Unknown/right-censored | 392 |
| Total samples | 3,125 |

The unknowns are exactly the last 49 starts in each of eight event-free horizon
episodes. Early events make their channel positive, rather than falsely requiring
the unobserved remainder. All masks and placeholders match their definitions.
There are 2,537 complete tracking windows; incomplete windows have masked zero
placeholders and are not interpreted as zero tracking error.

## Actual coverage and remaining confounding

All accepted spawn validations pass on the first attempt. Within each scenario,
four starts differ in position/orientation and their trajectories differ; this is
not merely four camera-noise copies. However, the same reset seed is reused across
scenarios and also selects the candidate, so there are only four unique candidate
speeds, not twelve independent command draws:

| Seed | Candidate vx (m/s) | Yaw offset from scenario spawn | Eventful scenarios |
| --- | --- | --- | --- |
| 0 | 0.34738 | +14.06 degrees | left_open, both_open |
| 1 | 0.53034 | -20.88 degrees | left_open, both_open |
| 2 | 0.43029 | +54.40 degrees | none |
| 3 | 0.00298 | 0.00 degrees | none |

Thus speed and initial pose are coupled. This bundle cannot isolate how changing
candidate speed at the same perceived state changes risk. The 200 positive windows
in each channel overlap heavily and arise from only four hazardous episodes.
Collision and instability targets are identical for every sample because these
events co-occur. They cannot demonstrate independent prediction of those failure
modes. All observations come from one apartment asset and forward-only commands.

The three seed-3 episodes have mean actual vx about 0.0027 m/s and desired-vx MAE
about 0.4973 m/s. Their event-free outcome is valid for the executed candidate,
but it is not good desired-speed tracking. Keep this objective distinction in
later learning; no low-speed optimization or compensation is reopened here.

Only train data exists in this outcome schema. The prior right_open validation
bundle contains distance-teacher labels, not executed-outcome targets, so it must
not silently serve as risk validation. The original dead_end test remains unused.
No model fitting, threshold selection, calibration or closed-loop integration
occurred in this review.

## Decision and next mainline stage

Accept the collection/label pilot's integrity and censoring implementation.
Do not accept risk accuracy, calibration, causal command response, safety or
transfer from this data alone. Low-speed/multi-axis locomotion improvement stays
in the deferred TODO, following the user's instruction.

Next prepare a larger command-conditioned collection protocol that separates
candidate sampling from reset/camera RNG and repeats different candidates at
matched starts. Define an independent execution-outcome validation bundle before
fitting, using held-out trajectories/start seeds and the existing validation role;
never split overlapping windows from one episode across train/validation. Preserve
the original held-out test. Audit event/exposure coverage before the first masked
risk/tracking baseline fit. No hand-tuned speed cutoffs or scene-specific rules.

Artifacts saved alongside the original data: summary.csv, independent-review.json,
independent-review.py and coverage-review.png. Original manifests/tensors/logs are
unchanged. Local verification is the real-data audit and git diff --check; this
review changes validation records only, not runtime code.
