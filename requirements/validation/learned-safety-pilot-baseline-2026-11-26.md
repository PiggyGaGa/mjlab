# Isolated Student-v2 pilot baseline audit

Run: `artifacts/p10-safety-data/pilot-baseline-Vk794rER/`.
Decision: thirty-epoch fitting completed; candidate fails validation stopping and
must not be promoted to the safety-control loop. Keep best/last and all metrics.
No automatic retraining, threshold adjustment or held-out test inference performed.

Configuration matches the frozen pilot protocol: seed0, batch32, 30 epochs,
Student model version2, history7, learning rate3e-4, weight decay1e-4. Strict visual
isolation was enabled. Train uses free/both_open (578 frames), validation uses
right_open (129 frames), test list is empty. Train-derived positive weight17.0625.
Checkpoint dataset paths/configuration agree; pretrain manifest/chunk hashes still
match the data on disk. No model-selection access to the dead_end test dataset.

| Logged checkpoint epoch | Train loss | Validation loss | Validation alpha MAE | Validation missed stop | Validation false stop |
| --- | --- | --- | --- | --- | --- |
| 1 (best.pt) | 9.89334 | 12.94842 | 0.31306 | 32/32 | 0/97 |
| 30 (last.pt) | 0.01921 | 58.85862 | 0.19252 | 32/32 | 0/97 |

The history contains all thirty epochs. The minimum validation loss is epoch1,
matching best.pt; the final checkpoint is epoch30. Lower alpha MAE at epoch30
does not establish stopping ability. The logged validation alpha-overestimate
fraction (>teacher+0.05) rises from32/129 to98/129. Zero false stops here is not a
useful safety result because every required stop is missed.

Read-only CPU inference reloaded both checkpoints strictly and inspected train and
validation only. Script: `artifacts/p10-safety-data/inspect-pilot-predictions.py`.
Output: `prediction-audit.json`, `alpha-train-validation.png`, `depth-samples.png`
inside the run directory. The plots show teacher/predicted alpha and selected
normalized depth frames; a bright depth value can represent the far cutoff or
missing data and must be interpreted with the separate validity channel, not as
RGB appearance or a new geometric ground truth.

CPU results corroborate the logged classification failures:

- best.pt: both_open32/32 and right_open32/32 stop misses; free alpha MAE0.84952.
- last.pt: both_open0/32 misses (alpha MAE0.04803), free alpha MAE0.02710,
  right_open32/32 misses (alpha MAE0.19256). On validation positives, predicted alpha
  ranges0.28574--0.59524, entirely above the existing0.1 stopping threshold.
- Small CPU/GPU alpha-metric differences are recorded, not treated as bitwise
  equality; stop decisions/counts agree. Inference ran with CUDA hidden, without
  fitting new weights, reading held-out test frames or changing model files.

This is a substantial train/validation gap, not evidence of a working safety gate.
Insufficient trajectory/layout coverage is the next hypothesis to investigate,
not an established unique cause. The training pilot contains a free trajectory
and repeated same-seed two-pillar approaches; validation has a single-pillar
approach. Camera sources were checked: apartment pillar_00/01 are visible group1,
so this audit does not attribute the failure to those pillars being hidden group3.
Existing teacher targets still have the previously recorded limits and do not
guarantee collision-free control.

Next data work should include the catalog's left_open single-pillar training case,
different collection seeds, explicit episode boundaries and checks against reset
trajectory duplication. Keep right_open validation and dead_end test roles fixed.
Do not increase epochs, move the stopping threshold to fit validation failures or
inspect held-out test performance as a substitute for improving coverage. Any
future learned gate still needs independent closed-loop tracking/contact/fall and
intervention evaluation with the frozen locomotion actor. No existing P7 rule or
36-case closure is reopened.

SHA256:

- best.pt: `bc4aa2e14f7c9896f0279a4afabff7f4f5b47e7f75785ae4438d27bab3a3c305`
- last.pt: `c79eb053e49c3cce18a8cae6ccb41511ee3431662e70c32a36021bb7c8f8d0c9`
- model/config.json: `5cdf0021093706c96d47e85164c51b4b070e625b0fd39be0f24283d925e253cf`
- model/metrics.json: `94c456821aa8d85c17ba2407484ffcef6c79e351a1b2435239a12b6b9824d955`
- prediction-audit.json: `15a01943e2e80e7290a1f08e38fbc95c6555aebaed82eb63a791ac3e2f3aeccb`

Only diagnostics/artifacts/requirements were added in this audit; training and
runtime code were unchanged. Model/metadata loads, source-data hash checks and
CPU predictions completed successfully. `git diff --check` passed. No new GPU or
full-suite pass is claimed by this read-only result review.
