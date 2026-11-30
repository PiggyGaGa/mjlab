# depth_vision task migration — 2026-11-28

User selected `depth_vision` as the canonical task name. Implemented the package
under `src/mjlab/tasks/depth_vision`, registered
`Mjlab-Depth-Vision-Unitree-G1-3DGS`, and set experiment name `g1_depth_vision`.
Risk dataset/model/losses, executed-outcome labels, legacy offline Student,
robust temporal depth observations and G1 spawn support now live in the package.
Existing offline drivers import these implementations; old Python paths explicitly
re-export the same objects, with checkpoint versions and state keys preserved.

The visual RL baseline composes existing G1 scene/robot/velocity configuration,
uses nominal linear/angular tracking rewards plus contact costs, and has no
rule-adjusted target, teacher observations or learned risk gate. A separate frozen
execution factory preserves the accepted diagnostic collection/evaluation profile,
including its zero nominal reward weights. Neither registration nor migration
starts training. No shared registry/importer/play/demo code was changed.

## Compatibility evidence

Evidence directory:
`artifacts/p10-safety-data/depth-vision-migration-20261128/`.
`depth-vision-before.json`, `depth-vision-parity.json` and `migration-review.json`
record normalized frozen free/seed42 configuration equality and preservation of
all 27 old task IDs, with only the new depth-vision ID added (28 total).
Five moved implementation files retain their exact source bytes; SHA256 values
are recorded in `migration-review.json`. Current provenance snapshots resolve
canonical implementation files using inspection, rather than hashing old shims.
Historical archived provenance remains unchanged.

Actual CPU weights-only strict reload passed for best/last risk checkpoints from
`execution-risk-baseline-7r4oaq3b` and the legacy Student best checkpoint from
`recent-dropout-baseline-1kSKB5Oh/model`. No inference or parameter updates were
performed. Accepted matched-data read-only CPU preflight passed at
`artifacts/p10-safety-data/execution-risk-preflight-ftxarj7u`: 10,402 training,
2,205 validation and 8,785 optimized training frames; no fitting or checkpoint
creation. Original input audit SHA256 remains
`145e41468183fdf3a52e9c8214eba5e7b9a8c9d8a79e2e0e5e4aaff800cc2a46`.

## Checks and limits

117 targeted tests passed across task registration, existing velocity/vision
configuration, risk/outcomes, matched protocols, closed-loop drivers, randomized
spawn, collection boundaries, command response and legacy Student/dropout.
The five new task tests were rerun after type-narrowing cleanup and passed.
They include actual CPU reset/step with a temporary two-splat fixture.
The historical default Artanim `scene_transform.ply` is absent; four old camera
runtime tests initially failed on that missing input, then passed using the
supported `MJLAB_G1_3DGS_ASSET` override and a temporary synthetic 81-splat PLY.
Production asset defaults were preserved. This verifies interfaces, not real-scene
image quality or GPU performance; GPU rendering was not repeated.

`make check` passed formatting, lint, ty and pyright. `make docs` succeeded with
one external inventory warning. Task discovery passed with
`uv run --no-sync list-envs --keyword Depth-Vision`. Logs:
`/tmp/depth-vision-tests-final.log`, `/tmp/depth-vision-task-tests.log`,
`/tmp/depth-vision-check.log`, `/tmp/depth-vision-docs.log`, and
`/tmp/depth-vision-preflight.log`.

The prior risk baseline remains unsuitable for runtime safety control; see
`execution-risk-baseline-2026-11-28.md`. Mainline work next expands independent
training starts/hazard approaches and candidate-command coverage while retaining
validation/test roles. Low-speed locomotion optimization remains deferred.
