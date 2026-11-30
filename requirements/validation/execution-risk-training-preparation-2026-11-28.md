# Offline execution-risk/tracking training preparation

User requested training-script preparation after accepting matched-outcomes-
8paxog2s for a first offline baseline. This task implements and verifies the
loader, predictor, masked objectives, training/evaluation loop and provenance.
Formal GPU fitting, real-data model predictions and runtime integration were not
started. Low-speed/multi-axis locomotion optimization stays deferred.

## Boundary and model

Local main has SpatialSoftmaxCNN but no real-outcome dataset/loss/trainer. The
existing Student handles distance-teacher/alpha labels and lacks this predictor's
proprioception, candidate input and outcome masks, so it is preserved unchanged.
New components live in safe_velocity_risk.py and an independent benchmark trainer.
The model directly reuses upstream SpatialSoftmaxCNN and RSL-RL CNN; no copied
shared encoder, core runtime, play/demo, policy weights or dependency changes.

Predictor inputs are camera depth/validity N x 7 x 2 x 48 x 64, command-free actor
proprioception N x 96, desired twist N x 3 and executed candidate twist N x 3.
Future motion, contact events and world pose never enter the model call. Temporal
frames become 14 image channels. Three 32/64/96-channel convolution stages use
LayerNorm/ELU and spatial-softmax pooling; a 128/128 MLP fuses visible features and
the 102-dimensional proprioception/command vector. Outputs are two risk logits
(collision, instability) and Softplus nonnegative candidate/nominal tracking MAEs
for vx/vy/wz. Model type command_conditioned_execution_risk/version1 is separate
from Student-v2; it predicts outcomes/costs, not an executed velocity or stop rule.

## Fixed first-baseline recipe

- 30 epochs, batch32, seed0, AdamW lr3e-4/wd1e-4 and gradient-norm limit1.
- Plain masked BCE plus masked Smooth-L1, equal loss weights. No class reweighting,
  augmentation, validation resampling or threshold search.
- Risk label -1 contributes no loss/gradient. Incomplete tracking windows contribute
  no tracking loss/gradient. Entirely unsupervised train frames are omitted from
  optimization; original exposure remains in data records and validation counts.
- Proprioception/command population mean/std use only supervised train inputs,
  with std floor1e-3. Camera uses the collected depth/validity convention. LayerNorm
  has no cross-batch running statistics. Saved buffers preserve normalization.
- Select best by minimum validation masked risk NLL, exact ties keeping earliest
  epoch. This criterion is frozen before real fitting; last is also retained.

Tracking axes retain physical m/s,m/s,rad/s units; equal scalar loss weights are
a baseline choice, not an optimized safety/tracking tradeoff. Plain BCE/sigmoid
scores do not establish calibration, especially under the known train/validation
hazard-distribution shift and only three hazardous training trajectories.

## Data protections and outputs

Every invocation first runs the full matched-bundle audit read-only. A new
write_results=false option in the project audit script preserves the original
audit/summary bytes; its default write behavior stays unchanged. The loader then
enforces schema/type/role and file checksums. It uses CPU memory-mapped episode
tensors, retains boundaries and hashes, and sends only batches to the device.
There is no test-dataset option, frame-based split or teacher-alpha conversion.

Original plan/audit and current trainer/model/audit/upstream encoder/backend source
snapshots are copied to the new output. Config records dataset manifest/sample
hashes, collection actor identity, hyperparameters and software version. Final
checks reject data/manifest/plan changes during fitting. Old data/models are not
overwritten and an existing output directory is rejected.

Outputs include best.pt/last.pt with model/optimizer/config/epoch and normalization,
validation-best/last.pt and matching JSON reports, metrics.json, config.json,
preflight.json and status.json. Validation reports contain per-channel known/
unknown, positive/negative counts, NLL, Brier and misses/false alarms at the fixed
diagnostic threshold0.5, plus per-episode and per-axis tracking errors. Empty
denominators stay None. Predictions and masks retain episode order. Constant
train-prior/mean predictors are evaluated separately as references; their
statistics never come from validation. Checkpoints support weights_only loading.

Status distinguishes preflight, active fitting, completed epochs, completion and
error. A fitting failure retains its started flag and completed epoch count.
Preflight-only returns before constructing a model/optimizer or predicting on
validation. It does not compute a learned score or declare safety.

## Verified locally and next command

68 focused tests pass across unknown/incomplete gradient masking, missing-rate
semantics, train-only normalization with a deliberately extreme validation
distribution, schema/role/hash rejection, blocked preflight, read-only audit,
synthetic CPU fitting, prediction reports and strict weights-only checkpoint
reload. Existing matched protocol/outcome/response/evaluator/spawn/boundary
regressions pass. make check passes formatting/lint/ty/pyright; docs build passes
with the existing external intersphinx warning. Tests retain the Torch JIT warning.

Real accepted-bundle CPU preflight completed at
artifacts/p10-safety-data/execution-risk-preflight-r049jq79/:
status=preflight_complete, formal_training_started=false, no checkpoint/prediction
files. It confirms 10,402 train/2,205 validation samples, 8,785 supervised train
frames and the 7x2x48x64/96-dimensional input layout. Original audit SHA256 remains
145e41468183fdf3a52e9c8214eba5e7b9a8c9d8a79e2e0e5e4aaff800cc2a46.
Synthetic one-epoch CPU models are test fixtures, not trained task baselines.

Run formal fitting on the user's GPU:

```bash
uv run --no-sync python scripts/benchmarks/train_execution_risk.py \
  --bundle artifacts/p10-safety-data/matched-outcomes-8paxog2s \
  --device cuda:0
```

Default output is a new artifacts/p10-safety-data/execution-risk-baseline-*.
To rerun only the input checks, add --preflight-only --device cpu. After real
fitting, review best/last against constant references, validation episodes, masks,
false negatives/alarms and tracking errors before considering candidate selection
or closed-loop control. No risk accuracy, calibration, cross-scene/direction
transfer or full safe-velocity acceptance is claimed by preparing these scripts.
