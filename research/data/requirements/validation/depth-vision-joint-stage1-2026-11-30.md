# Joint closed-loop stage1 — 2026-11-30

Completed actual RTX3060 evaluation:
`artifacts/p10-safety-data/joint-acceptance-dfvb8e6c`.
Eight nominal/Student jobs executed successfully; raw integrity and independent
trace reconstruction pass. **Joint acceptance fails** under the preregistered
criteria. Evaluation completion is not completion of safe velocity tracking.

## Explicit controller and fixed protocol

Following the recommended option when the user requested continuation, use the
existing Student-v2 offline-selected best as the command-producing controller.
It scales the scenario twist directly; the user's model_29999 executes it.
The selected full execution-risk model is strictly passive, not a controller or
candidate ranker. This is an evaluation of the existing Student control baseline,
not proof that the newer risk predictor now produces safe velocity commands.

Fixed before rollout: four existing train/validation scenarios, seed42, one world,
no automatic reset,500 steps at0.02s, full 3DGS/visible-mesh camera history.
Nominal and Student use the same configured starts/build/scene/camera/actor;
these are paired configured-reset rollouts, not exact cloned-state counterfactuals.
No held-out test scenes, new fitting, sorting, compensation or control thresholds.
Student best is fixed by its earlier offline criterion; last is not reselected.

Preregistered engineering criteria: Student complete finite horizon and no
contact/instability in all four scenes; issued-command MAE limits vx/vy0.10m/s,
wz0.20rad/s. Free Student retains>=90% of healthy nominal-free displacement and
mean alpha>=0.90. Braking can increase desired-command error, which is reported
separately. These are bounded stage1 checks, not independent safety certification.

## Actual results

All Student rollouts complete500 steps (10s), with no recorded obstacle contact,
fall, low-pelvis or nonfoot-ground termination. Nominal free completes500 steps;
nominal left/right contact at134 steps (2.68s), both at160 steps (3.20s).
These event-terminated comparison traces are retained, not padded or silently
treated as full-horizon safe exposure. Total executed/monitored transitions:2,928.

| Student scene | vx issued-command MAE (m/s) | Complete/healthy | Tracking criterion |
|---|---:|---|---|
| free | 0.05504 | yes/yes | pass |
| left_open | 0.15069 | yes/yes | fail |
| both_open | 0.16486 | yes/yes | fail |
| right_open | 0.20374 | yes/yes | fail |

All vy/wz errors satisfy their fixed limits; full vectors are retained in JSON.
Nominal free vx/vy/wz MAE is[0.05469,0.03672,0.07694], giving a valid tracking/
health reference. Free Student displacement4.11637m versus nominal4.43983m gives
ratio0.92715; mean alpha0.93343. Free progress/retention checks therefore pass.

Obstacle Student mean issued vx is0.19845/0.21590/0.23428m/s while mean measured
vx is0.04799/0.05246/0.03054m/s for left/both/right. Last1s diagnostics (not new
acceptance criteria) expose the mismatch clearly:

| Scene | Last1s issued vx | Last1s measured vx |
|---|---:|---:|
| left_open | 0.16143 | -0.00241 |
| both_open | 0.17074 | -0.00468 |
| right_open | 0.23552 | -0.00129 |

Collision-free stalling with nonzero issued velocity is not accepted as correct
safe velocity tracking. This is consistent with the previously recorded frozen
executor low-command limitation; this experiment does not isolate it as the sole
cause or reopen bottom-policy optimization. No hand-tuned deadzone compensation,
new risk-score gate or post-hoc acceptance-threshold change was applied.

## Passive monitoring contract

The monitor receives cloned camera/proprioception/nominal/actually-issued inputs
before each action and returns no control command. Reports retain the2-channel
risk probabilities and2x3 predicted tracking errors, aligned with all2,928 actual
transitions; zero captured-but-unexecuted rows. Actual executed twists equal the
Student's recorded raw alpha times nominal, or nominal directly in the reference.

Risk-model targets were trained for a candidate held over1s, while Student future
commands can change each step. These logs do not support held-candidate NLL,
calibration or ranking claims; no such accuracy metric is fabricated from them.
The monitor does not explain the controller's collision avoidance by causation.

## Verification, artifacts and identities

`acceptance.json` and `summary.csv` recompute raw trace metrics and separate
execution success, integrity and acceptance. `independent-review.py` reconstructs
MAE, displacement, alpha retention, contact/health/completeness, source/checkpoint
identity, passive-command isolation and the final verdict using NumPy raw-trace
calculations. `independent-review.json` matches the failure verdict, and
`joint-review.png` plots desired/issued/actual vx without extending early-stop
nominal traces. No additional inference occurs during this review.

Frozen plan SHA256:
`d663d9514ade3dc768e0fdb8ddd329f80112f2f62fd1aa026b5add427b82296d`.
Controller weights:

- Actor model_29999: `8ebe3be70a4078e24d07b13bde8be567e7096fd45335c263b8d269b82ac9a5ff`.
- Student best: `65f48e9538a7101123972463c8d207d6a6cdaf1d5cc01e21f693794889006c7c`.
- Passive risk full/epoch4: `aa1895e0333b617ad1d5593a58b72ae13fcd9fd5c6fa52525ac0135f02009599`.

29 focused tests pass (7.61s, one existing Torch JIT warning), covering monitor
input-clone isolation, no-contact stalling/progress/health/censoring rejection,
user-actor/Student matrix routing and existing evaluator/risk regressions.
`make check` passes format/lint/ty/pyright. Docs succeed with one external inventory
warning; `git diff --check` and review-script ruff pass. Real GPU50-step interface
smoke completed before the matrix; its startup error was not substituted for
the preregistered500-step criteria. Logs:
`/tmp/depth-vision-joint-{smoke,plan,formal,tests,check,docs,independent}.log`.

Implementation is task-local `joint_evaluation.py` plus standalone
`evaluate_depth_vision_joint.py`/`run_depth_vision_joint.py`, composing the existing
project evaluator's rollout hook. No default evaluator, environment, simulator,
robot, registry, generic play/demo or dependencies changed in this step.

## Mainline status

The first joint evaluation is complete; acceptance is **not passed**. The remaining
control-output/execution mismatch must remain visible. Candidate ranking and
branch-data expansion stay deferred, as does bottom-policy low-speed optimization.
Next mainline work should determine a learned command-producing control interface
compatible with actual frozen-executor behavior, without silently changing this
verdict, adding hand rules or repurposing the risk predictor as a controller.
That design/training is not implemented or launched by this experiment. One scene
and one seed also do not establish transfer even for the passed free-space checks.
