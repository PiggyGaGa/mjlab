# Recent-frame dropout robustness experiment preparation

Follow-up: user-completed real-data fit is reviewed in
`learned-safety-recent-dropout-result-2026-11-27.md`. This experiment is closed as
an optional ablation under the user's transferable-algorithm mainline. Pending
statements below describe the original preparation handoff, not a new fit request.

Scope: diagnose randomized-baseline-RJQKfb2U and prepare one controlled offline
training augmentation. No new real-data GPU fit or runtime gate acceptance.

Input audit finds85/1745 train frames with teacher alpha[0.05,0.15], including40
positive labels. The validation sequence has11 in that band,6 positive. The latest
image is fully invalid in39 train frames and two validation frames. In validation
rows97--100 (late stopping classifications) the latest images still have high
validity, while rows105/106 have fully invalid latest images; row106 has a
two-frame missing suffix. Existing observation configuration has update_period2
and delay1. These are preexisting properties, not new changes to sensor cadence.
Input record: randomized run/cpu-review/transition-input-audit.log.

Frozen last.pt CPU stress tests on train inputs, with unchanged labels/model:

| Synthetic missing suffix | Missed labels /124 | False stops /1621 | Alpha MAE |
| --- | --- | --- | --- |
| None | 0 | 0 | 0.036988 |
| Latest1 frame | 0 | 1 | 0.055131 |
| Latest2 frames | 18 | 27 | 0.101695 |

On validation row106, replacing the missing last two images by the nearest valid
image already in its past history lowers alpha0.12265 to0.02169. This is an input
sensitivity counterfactual, not reconstruction of the true current image or a
proposed runtime replacement rule. Neither correlation nor this counterfactual
proves a unique cause of all validation errors. In particular the distinct
97--100 errors cannot simply be assigned to full-frame loss.

Stress output: randomized-baseline-RJQKfb2U/cpu-review/frame-dropout-stress.json.
Stress output SHA256:
`29de69219d8e4ee80f9f9613b0a1dbbf2cbbcc5e51f7474216abf8a54d21901c`.
Baseline last.pt SHA256:
`4f106ac9c72acbd422bcb8d79433587160ed7d0c732899631bc077db9d7f1420`.

Implementation reuses the existing offline Student/trainer rather than altering
shared observation managers, sensors, P7 control or play/demo. The current
single-image corruption utility is tied to live camera sampling/cache; it does
not supply offline missing-history suffix augmentation. A small task-local
augment_recent_frame_dropout helper fills that gap. Default probability0 returns
the original tensor without RNG draws; architecture/model version2, labels,
commands, loss, stop threshold and inference behavior are preserved.

For a selected training sample, uniformly choose a1/2-frame missing suffix,
replace depth by1 and validity by0, preserving original data and older history.
Do not apply if no valid older pixel remains outside the maximum suffix.
Probability must be finite in[0,1]; active augmentation requires at least3 frames.
This preserves some past evidence, not enough information for a safety guarantee.
The model must still learn from the validity channel; no privileged teacher data
is inserted into images or model inputs.

CLI flag:--recent-frame-dropout-prob (default0). Only training epochs call the
helper. Validation/test keep their original recorded corruption and receive no
additional masking. Config and both best/last checkpoints store the probability
and maximum suffix length. Train metrics describe the augmented mixture; compare
clean post-fit predictions separately. Architecture and checkpoint weight shapes
are unchanged, so historical v2 checkpoints remain strictly loadable.

User-run entry:

`bash artifacts/p10-safety-data/run-recent-dropout-baseline.sh`

It reuses the randomized-data launcher with an explicit0.1 augmentation setting,
fresh recent-dropout-baseline-* output, the same12 train sets/original validation,
30epochs,batch32,seed0,optimizer/class-weight recipe, threshold and best-selection
rule. Original launcher defaults to0 without that setting. Source-data hashes
are rechecked against the frozen audit before fitting. No test inference or
runtime filter is added; all historical datasets/models are retained. Additional
augmentation draws consume training RNG, so fixed seed alone is not a promise
of identical batch order across treatment/control runs. Only this training
augmentation option changes; no causal/generalization claim before evaluation.

Verification:

- make check passed (Ruff,ty,Pyright).
- 25 focused tests passed, one existing Torch JIT warning:unchanged default/RNG,
  supported suffix lengths and validity convention, older-history eligibility,
  no dataset mutation, finite probability checks, real training-vs-validation
  input behavior, checkpoint metadata and strict model reload, existing Student
  and declared isolation regression tests.
- Synthetic CPU CLI smoke:one epoch on3 train/3 validation fixtures, original
  strict loader, optimizer and both checkpoint writes; augmentation config0.1
  verified. This is wiring evidence, not a trained safety result.
- Docs built with one external intersphinx warning.
- Launcher syntax and real CPU input re-audit/preflight passed with GPU training
  replaced by a stub. Training argv includes0.1 and excludes test data.
- git diff --check passed. No shared/core default behavior was edited.

Pending: user GPU comparison, clean best/last predictions on fixed validation
and free train clips, single/two-frame training-input stress, and separate
tracking of97--100 versus106. Improvement must not be assumed; retain the option
as an experiment if stopping gains merely trade for false stops/over-slowing.
