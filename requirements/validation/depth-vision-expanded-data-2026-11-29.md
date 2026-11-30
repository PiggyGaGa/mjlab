# depth_vision expanded outcome data review — 2026-11-29

Accepted for the next offline baseline fit:
`artifacts/p10-safety-data/expanded-outcomes-paw6vgnh`.
The submitted GPU collection reports zero execution errors. Fresh read-only raw
audit from the existing trainer matches the submitted audit exactly. It verifies
all156 episodes, target/censoring reconstruction, provenance, actual matched
initial states/visible inputs, class exposure and cross-split state isolation.
No model fitting, model inference or test-data reading occurred in this review.

## Coverage and preserved roles

| Training evidence | Original baseline | Expanded dataset |
|---|---:|---:|
| Episodes | 36 | 144 |
| Unique initial physics states | 9 | 36 |
| Independently hazardous initial states, per channel | 2 | 18 |
| Eventful trajectories, per channel | 3 | 33 |
| Samples | 10,402 | 39,211 |
| Positive windows, per channel | 150 | 1,650 |
| Event-free windows, per channel | 8,635 | 32,122 |
| Unknown windows, per channel | 1,617 | 5,439 |

33,772 training frames have any valid supervision;32,155 have complete tracking
windows. All36 training start groups contain four candidates with identical
initial physics state and camera/proprioception fingerprints. All144 sampled
training speeds are distinct by the frozen plan. Initial physics states are
disjoint across train/validation. The original training set remains archived;
the next fit uses the new144 episodes, not an implicit mixture with old training.

All12 validation manifests and sample files (24 files) are byte-identical to
`matched-outcomes-8paxog2s` and the frozen plan hashes. They retain2,205 samples,
9 eventful trajectories,3 independently hazardous initial states,450 positive/
1,608 event-free/147 unknown windows per channel, and1,617 complete tracking
windows. The original reference audit bytes are unchanged.

Training events by scenario: free6/48, left_open17/48, both_open10/48. By forward
candidate stratum:0/36,1/36,15/36,17/36. Stops:109 horizon,33 obstacle contact,
2 outside allowed region. These are measured outcome distributions, not a speed
threshold to install in a controller. The low-speed locomotion limitation remains
deferred; horizon completion alone does not show successful motion or safe tracking.

18 training groups have differing event/no-event outcomes among candidates over
the full episode. However, zero matched groups have both a known-safe and hazardous
candidate label in the initial1s horizon. Later trajectories diverge, so their
later hazard labels are not matched counterfactual supervision at the same later
state. Coverage is improved but does not establish correct runtime candidate
ranking near hazards. Collision and instability event/label channels still
coincide throughout this dataset; they do not provide independently varied causes.

## Independent evidence and CPU preflight

Review artifacts in the expanded bundle:
`independent-data-review.py`, `independent-data-review.json`,
`independent-group-review.csv`. The script independently reconstructs future
event labels, masks, observed steps and complete tracking windows using vectorized
prefix sums; verifies validation byte identities and reports group/scenario/
candidate-stratum exposure. It preserves the original plan/audit/manifests.
The fresh trainer preflight additionally re-audits raw tracking targets and all
sample/source identities.

CPU preflight:
`artifacts/p10-safety-data/execution-risk-preflight-8ghs41e7`.
Status is `preflight_complete`, `formal_training_started=false`, with no checkpoint
files. Dataset/recipe layout:7x2x48x64 camera history,96 command-free proprioception,
nominal/candidate twists, two risk logits and two three-axis tracking-error outputs.

Expanded plan SHA256:
`c1cceada6e7d649087bfe205a87471b459979c04317ec4038b78f39cf9fa0466`.
Submitted expanded audit SHA256:
`7ed81e6a33cb7f0b3b5fe852cf674781883458ee7173c9378efbce09f005d751`.
Original reference audit SHA256 remains:
`145e41468183fdf3a52e9c8214eba5e7b9a8c9d8a79e2e0e5e4aaff800cc2a46`.
Logs: `/tmp/depth-vision-expanded-preflight-20261129.log` and
`/tmp/depth-vision-expanded-review-20261129.log`.

No runtime, model, loss, sampler or training-script code changed. Validation is
real-data raw auditing and the independent review script, plus `git diff --check`;
there is no new simulator behavior requiring a test rerun.

## Next experiment

Fit a new model from seed0 with the same baseline architecture/recipe:30 epochs,
batch32, AdamW lr3e-4/wd1e-4, plain masked BCE plus masked Smooth-L1, train-only
normalization and best selection by minimum validation masked risk NLL. Fixed
threshold0.5 is diagnostic only. Preserve the old model, validation and test;
no warm-start, threshold tuning or runtime gate. Same epochs over more data
means more optimizer updates, so this is not an isolated equal-compute causal
test of data coverage. Compare validation risk misses/NLL/Brier and tracking
prediction with the old baseline and newly train-derived constant reference.

```bash
uv run --no-sync python scripts/benchmarks/train_execution_risk.py \
  --bundle artifacts/p10-safety-data/expanded-outcomes-paw6vgnh \
  --epochs 30 --batch-size 32 --learning-rate 3e-4 --weight-decay 1e-4 \
  --seed 0 --device cuda:0
```

GPU fitting remains user-run; no NVIDIA device is exposed to this execution
environment. Data readiness is accepted, while expanded-model generalization,
calibration, cross-scene transfer and safe control remain unverified.
