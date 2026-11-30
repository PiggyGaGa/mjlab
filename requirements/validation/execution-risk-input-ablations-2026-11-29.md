# Execution-risk input ablations: preparation — 2026-11-29

Follow-up: all three actual GPU fits and independent verification are complete.
See `execution-risk-input-ablations-result-2026-11-29.md`. Pending-GPU statements
below describe the earlier preparation evidence, before outside-sandbox GPU access.

Implemented a retrained three-way input comparison for `depth_vision` using the
existing model, dataset, losses, trainer, registry boundaries and upstream CNN.
No shared core, generic play/demo, collection, dataset role or dependency edits.
Local main remains read-only; the project-specific predictor/trainer are absent
there. This is an additive optional model/trainer setting and standalone runner.

## Frozen experiment

Data: `artifacts/p10-safety-data/expanded-outcomes-paw6vgnh`, with39,211 train
samples,33,772 optimized frames and the original2,205 validation samples.
All three variants are fit freshly, including the full-input reference, using
the same initialization seed0 and parameter structure:

- `full`: unchanged full forward path and legacy model configuration/state keys.
- `no_depth`: zero visual features throughout fitting/evaluation; do not run the
  encoder. Encoder parameters remain in the state dictionary but receive no
  gradient. This removes both depth and validity/history information.
- `no_candidate`: zero all three candidate coordinates after normalization during
  fitting/evaluation. Nominal command and proprioception remain available.

Both masks are part of a newly trained model, not inference-only corruption.
Non-full checkpoints record `input_ablation` in model_config. The full default
omits that optional model_config key, retaining strict old-checkpoint compatibility.
Training config always records the variant. Train-only normalization and target
labels remain unchanged; masked coordinates convey no input information.
No new state tensors or learnable parameters are introduced. Active capacity and
compute differ when a branch is inactive, so interpret this as input availability,
not an equal-active-parameter causal experiment.

Fixed recipe:30 epochs, batch32, AdamW lr3e-4/wd1e-4, seed0, uniform supervised
frame shuffle, original masked BCE/Smooth-L1 and clipping, train-only normalization,
best by minimum validation masked risk NLL (first tie), diagnostic threshold0.5.
No warm starts, selected-epoch changes, test data or runtime gate. One seed is
exploratory; it cannot establish statistically stable visual gains or transfer.
The nominal command is constant in this dataset, and proprioception can correlate
with executed commands, so predictive ablations do not prove causal command effects.

## Runner and reports

`scripts/benchmarks/run_execution_risk_ablations.py --bundle DIR` freezes a plan
and source identities, runs CPU data preflight without constructing a model,
then trains full/no_depth/no_candidate sequentially in separate fresh directories.
Before each fit, frozen data plan/audit and source hashes must match. Original
datasets and completed baseline runs remain untouched. An independent job error
preserves logs and continues other variants; it prevents a new combined report.

Comparison re-audits raw data, reloads selected checkpoints strictly on CPU,
verifies recipe/source/checkpoint metadata and NLL-based epoch selection, and
checks exact validation records/targets against the actual dataset and across
variants. Metrics are recomputed from stored predictions without a new forward
pass: NLL, per-channel Brier/miss/false-alarm counts with denominators and tracking
prediction errors. Output: `comparison.json` and `comparison.csv`.
`--summarize-only DIR` repeats these checks without training or inference.

## Local verification

Real CPU matrix dry-run passed at
`artifacts/p10-safety-data/execution-risk-ablations-yc6lm5hu`.
Its `preflight/status.json` is preflight_complete with formal_training_started=false
and no checkpoint files. The matrix plan binds the expanded collection plan/audit
and current sources. This is plan/preflight preparation, not three completed fits.

Tests exercise removed-input output/gradient invariance, identical initial state
for all variants, legacy default config/state layout, strict variant checkpoint
round trips after actual synthetic one-epoch fits, and all-variant preflight with
model/optimizer construction forbidden. Matrix tests cover frozen plan/data
changes, training-only-after-preflight, independent failures, selected-epoch ties,
report generation and rejection of mismatched validation targets. Existing task
registration/runtime and matched-data protocol tests are included.

The actual expanded epoch4 best checkpoint from `execution-risk-baseline-achy7ifx`
also reloads strictly into the new default model. Its synthetic CPU outputs are
bit-identical to the archived model-source implementation using the same weights
and inputs; no real validation inference was performed for this parity check.
Historical source snapshots/checkpoint bytes remain untouched; old scripts that
require current source bytes to equal historical bytes are not rewritten.

Checks/logs:
`/tmp/depth-vision-ablations-tests-final.log`,
`/tmp/depth-vision-ablations-check.log`,
`/tmp/depth-vision-ablations-docs.log`,
`/tmp/depth-vision-ablations-dry-run.log`.
38 targeted tests passed in25.88s with one existing Torch JIT deprecation warning.
`make check` passes format/lint/ty/pyright. Docs build succeeds with one external
inventory warning; `git diff --check` passes. Targeted test invocation uses
`uv run --no-sync pytest tests/test_execution_risk_ablations.py tests/test_safe_velocity_risk.py tests/test_depth_vision_task.py tests/test_matched_execution_outcomes.py -q`
with CPU/no-plugin settings matching the preceding validation records.
Actual three-way GPU fitting is pending; the execution environment exposes no
NVIDIA device. No new real-data model fitting, control gate or test inference.

## Run on the user GPU

```bash
uv run --no-sync python scripts/benchmarks/run_execution_risk_ablations.py \
  --bundle artifacts/p10-safety-data/expanded-outcomes-paw6vgnh
```

Results go to a new `artifacts/p10-safety-data/execution-risk-ablations-*` directory.
After completion, review all selected checkpoints against the full reference and
constant baselines. If any model improves, preserve the frozen evaluation rules;
do not infer calibrated safety or same-state candidate-ranking correctness from
this offline comparison alone. Low-speed locomotion work remains deferred.
