# Expanded execution-risk baseline review — 2026-11-29

User completed `artifacts/p10-safety-data/execution-risk-baseline-achy7ifx`:
30 epochs on `expanded-outcomes-paw6vgnh`. The original architecture, recipe,
seed0, normalization method, selection criterion and fixed diagnostic threshold
are preserved. This closes the expanded offline fitting experiment. Prediction
improves substantially, but runtime safety control remains unaccepted.

## Fixed selection and same-validation comparison

The minimum validation masked risk NLL selects epoch4; best.pt correctly holds
epoch4 and last.pt holds epoch30. Keep this selection even though last has fewer
threshold misses and lower tracking-error prediction MAE. All comparisons below
use the same2,205 validation samples and targets, including450 positive/1,608
event-free/147 unknown windows per channel. Unknown windows remain excluded.

| Metric | Old selected epoch1 | New train-constant | New selected epoch4 | New last epoch30 |
|---|---:|---:|---:|---:|
| Mean risk NLL | 0.72935 | 0.69924 | 0.25951 | 0.50333 |
| Collision Brier | 0.16018 | 0.19968 | 0.06973 | 0.06798 |
| Instability Brier | 0.16271 | 0.19968 | 0.07015 | 0.06802 |
| Collision misses /450 | 399 | 450 | 147 | 113 |
| Instability misses /450 | 402 | 450 | 148 | 112 |
| Collision false alarms /1608 | 0 | 0 | 54 | 40 |
| Instability false alarms /1608 | 0 | 0 | 57 | 40 |

The selected model misses32.67%/32.89% of positive windows; false-alarm fractions
are3.36%/3.54%. These are correlated temporal-window statistics, not independent
collision probabilities. Same-scene validation has only3 distinct initial states,
with9 eventful trajectories. Model output scores are not calibrated guarantees.
The data intervention also increases optimizer updates at fixed30 epochs; this
comparison does not isolate data coverage from compute or other contributors.

Online epoch train NLL is0.02170 at selected epoch4 and0.00303 at epoch30, while
validation NLL rises from its minimum0.25951 to0.50333. Online train metrics are
collected during weight updates, not a separate final-model train evaluation.
The train/validation gap persists. No selection or threshold tuning was performed.

## Tracking prediction and timing

Prediction absolute error for the vx component of future tracking MAE over1,617
complete validation windows, m/s:

| Predicted quantity | New train-constant | Selected epoch4 | Last epoch30 |
|---|---:|---:|---:|
| Candidate-command vx tracking MAE | 0.06146 | 0.05082 | 0.01624 |
| Desired-command vx tracking MAE | 0.14814 | 0.04198 | 0.02054 |

Other axes are retained in the independent JSON. Selected vy prediction error
(candidate0.03746/desired0.04413m/s) exceeds the constant reference0.01903m/s;
last improves all reported axes against that reference. Improved error prediction
does not change the robot's tracking behavior or make last the selected controller.

On all9 eventful validation trajectories the selected model has at least one
collision alert within the true one-second event window. First such alert is
0.42--0.98s before the recorded terminal event index. This is an offline
event-detection diagnostic, not demonstrated braking time. Alerts may be sparse:
reset111/candidate3 has an early alert but still misses47/50 positive windows;
reset111/candidate2 misses45/50. These predictions were captured along the original
unchanged candidate rollouts, not active interventions. Lead time here explicitly
uses `(event index - first true-window alert index)*0.02`; it excludes the extra
control-step interval used by the historical review's reporting convention.

## Integrity evidence

`independent-review.py` in the run strictly reloads actual best/last weights on CPU
with weights_only=True, recomputes train-only normalization, verifies checkpoint
config/epoch metadata and source snapshots/current sources, checks the frozen
locomotion checkpoint, and runs fresh read-only raw data audit. The fresh audit
matches archived preflight exactly. Archived validation target tensors and order
match the underlying data and old run. No new model forward pass, fitting or
held-out test access occurred. Config comparison also confirms16 model/recipe/
selection fields identical to the old baseline.

Using float64 logits, the review independently recomputes softplus-based NLL,
sigmoid Brier and fixed0.5 confusion counts, per episode and globally, along with
tracking-prediction errors. It verifies current and old saved predictions, the
new train-derived constant risk prior/tracking mean, saved metric JSON/history
and checkpoint validation metadata. `independent-review.json` and
`training-review.png` retain the result and comparison plot.

Best checkpoint SHA256:
`73dd3d834b53522979008703cd4e52c04077c1330e1305d28bbaa6cd8e0f5c5e`.
Last checkpoint SHA256:
`926578f029b006f1c60470a1256d25efe5cfed6d599970669d83b475587efe93`.
Best/last validation-prediction SHA256:
`79733320757ae64684cf360218c408718509754aaf889d720ffc756ae248a5cd` /
`9c297cbcd0367445f1fc17c79d9cf4f46c5564bdd5838f205228c8847f0ea928`.
Expanded collection plan SHA256:
`c1cceada6e7d649087bfe205a87471b459979c04317ec4038b78f39cf9fa0466`.
Collection audit SHA256:
`7ed81e6a33cb7f0b3b5fe852cf674781883458ee7173c9378efbce09f005d751`.
Review log: `/tmp/depth-vision-expanded-model-review-20261129.log`.
Review script ruff check and `git diff --check` pass. Runtime/training code is
unchanged; raw-data and saved-prediction audits are the relevant checks here.

## Mainline decision

Preserve the selected epoch4 model and this completed experiment. Risk prediction
has useful signal, but missing about one third of positive windows, intermittent
warnings and the remaining generalization gap do not meet safe-control acceptance.
Do not switch epochs, fit validation thresholds or insert the model as a safety
gate based on this review.

Next: predeclare offline input-dependence comparisons to determine whether depth
and candidate commands add information beyond proprioception/command correlations.
Keep the frozen data roles and baseline selection standard; distinguish retrained
input ablations from out-of-distribution input perturbations. Candidate-ranking
claims require actual same-state command comparisons near hazards: this dataset
has no safe/hazard contrast at matched initial1s horizons and later trajectories
diverge. Collision and instability labels still coincide. Such diagnostics and
their execution are future work, not already completed experiments. Low-speed
locomotion optimization remains deferred, and no test split or runtime gate is used.
