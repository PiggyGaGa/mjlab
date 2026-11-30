# Command-conditioned execution outcomes

2026-11-30 current mainline outcome: joint closed-loop stage1 completed; acceptance
fails obstacle issued-command tracking despite four contact-free Student rollouts.
The execution-risk model was a passive observer, not a controller. Ranking/branch
coverage remain deferred; no new data fitting or threshold changes. Evidence:
`validation/depth-vision-joint-stage1-2026-11-30.md`.

User priority2026-11-29 supersedes the next-data recommendations below: joint
closed-loop safety/tracking acceptance is now the mainline. Candidate ranking
and branched-state coverage expansion move to later TODO. Preserve existing data,
labels, models and split boundaries; do not launch further ranking collection or
training as a prerequisite. Owner: `mjlab-3dgs-closed-loop-evaluation.md`.

2026-11-29 supported same-state fork mechanism verified on actual GPU:
branched-pilot-eg7al0_j, four matched/restored state groups and16 executed
candidate branches. Seeded GPU prefix replay failed strict identity and was
replaced by one-prefix in-place state/history/RNG forks. Independent raw targets
and state audit pass after correcting an audit metadata field. All16 horizons
are event-free, so no safe/hazard contrast or risk-training readiness follows.
Next is predeclared train prefix-state coverage expansion; old validation/test
and models remain preserved. Evidence:
`validation/branched-execution-pilot-2026-11-29.md`.

2026-11-29 actual GPU input ablations completed and independently verified:
execution-risk-ablations-a4d8sw6s, three fresh30epoch fits. Selected full/no_depth/
no_candidate epochs4/1/4 have NLL0.25945/0.61692/0.25248 and collision misses
147/450/142 out of450, false alarms54/0/52 out of1608. Depth adds predictive
information in this experiment; explicit candidate input adds no selected risk
benefit, though tracking-error prediction improves. Six checkpoints, raw data,
train-only normalization, saved predictions and per-episode metrics pass review.
Single-seed experiment complete; no safety/transfer/causal acceptance or runtime
gate. Next question is generic matched-state branched command execution, not
validation threshold fitting. Evidence:
`validation/execution-risk-input-ablations-result-2026-11-29.md`.

Input ablation preparation implemented (2026-11-29): retrain full/no_depth/
no_candidate models with identical initialized architecture and seed0 recipe.
Mask depth features or normalized candidate coordinates during both training and
evaluation; do not perturb only an already trained model at inference. Preserve
default full model config/state keys and archived checkpoints. Freeze the matrix
before fitting; re-audit data, compare selected-by-NLL results only on identical
validation records/targets, and report misses/false alarms/Brier/tracking errors.
No test data, runtime gate, scene rules or threshold tuning. GPU fitting was
pending at preparation time and was subsequently completed as recorded above.
Real-data CPU matrix preflight passed, as did targeted invariance,
synthetic training/checkpoint and report-integrity tests. Legacy default outputs
match the archived implementation exactly on synthetic inputs with actual weights.
Evidence: `validation/execution-risk-input-ablations-2026-11-29.md`.

2026-11-29 expanded offline fit reviewed: execution-risk-baseline-achy7ifx
completes30epochs, selected epoch4 by frozen validation NLL. New best NLL0.25951
versus old selected0.72935 and new train-constant0.69924; collision/instability
misses147/450 and148/450, false alarms54/1608 and57/1608. Last NLL0.50333 with
113/112 misses; keep epoch4 selection. Raw data/source identity, strict weights
reload, normalization and saved metrics independently verified; no new inference.
Prediction improves but safety control is unaccepted. Next is predeclared offline
depth/command input-dependence diagnosis, not runtime deployment or threshold
tuning. Evidence: `validation/execution-risk-expanded-baseline-2026-11-29.md`.

2026-11-29 expanded GPU collection reviewed: expanded-outcomes-paw6vgnh passes
fresh read-only raw audit and training CPU preflight. Train144 episodes/39,211
samples,36 unique starts,33 eventful episodes/18 independently hazardous starts
per channel (old3/2);33,772 optimized frames. All12 validation episodes remain
byte-identical, and actual starts are disjoint across roles. Independent
vectorized labels/masks and group exposure checks pass. Data readiness accepted;
next is a fresh offline fit with the same30-epoch recipe, not runtime deployment.
Event channels still coincide and no initial1s horizon has matched safe/hazard
contrasts. See `validation/depth-vision-expanded-data-2026-11-29.md`.

Implemented preparation (2026-11-28): opt-in expanded-v2 matched-start protocol,
36 new train start groups / 144 episodes, independently sampled candidate speeds
per group, and exact reuse of the accepted baseline's 12 validation episodes.
Re-audit the reference before collection, bind its identities, and audit expanded
raw targets, provenance, actual start/input matching and split isolation. Report
independent hazardous groups separately from overlapping positive windows.
Expanded readiness requires more unique train starts and more independently
hazardous train starts per channel than the reference; raw integrity and split
checks remain mandatory. No hazard guarantee, scene-specific sampling rule,
new training or test inference at preparation time. GPU collection was subsequently
reviewed on2026-11-29; original preparation evidence:
`validation/depth-vision-training-expansion-2026-11-28.md`.

Canonical task ownership (2026-11-28): implementations now live under
`mjlab.tasks.depth_vision`; existing offline CLI entry points and frozen executor
behavior remain compatible. See `mjlab-3dgs-depth-vision-task.md` and
`validation/depth-vision-task-migration-2026-11-28.md`.

2026-11-28 first GPU risk baseline reviewed: execution-risk-baseline-7r4oaq3b
completes30epochs; best by frozen validation NLL is epoch1. Best/last NLL0.72935/
2.66623 versus train-constant0.90343; collision misses399/450 and385/450, with
0/1608 false alarms. Best instability misses402/450. Strict checkpoint/provenance,
normalization and archived-metric checks pass. Tracking-MAE prediction improves
at last, but risk generalization is not accepted for control. Preserve baseline,
validation and test; next priority is independent train hazardous-approach/start
and continuous command coverage, not runtime integration. Low-speed work remains
deferred. No extra fitting or threshold changes. Evidence:
`validation/execution-risk-baseline-2026-11-28.md`.

Training script implemented (2026-11-28, before formal fitting): independent offline
model using the upstream SpatialSoftmaxCNN, temporal camera, command-free
proprioception and nominal/candidate twists. Predict two risk logits and two
three-axis tracking-MAE vectors. Freeze plain masked BCE plus masked Smooth-L1,
30 epochs/batch32/AdamW lr3e-4 wd1e-4/seed0, no class reweighting or augmentation,
train-only feature normalization, and best selection by validation risk NLL.
Report counts/confusion at fixed diagnostic threshold0.5, Brier and per-episode
metrics; scores are not calibrated guarantees. Re-audit the input bundle read-only
before fitting, snapshot provenance and save best/last plus validation predictions.
No held-out test input or runtime gate/locomotion changes. Formal GPU training
remains user-run. Entry:
`uv run --no-sync python scripts/benchmarks/train_execution_risk.py --bundle artifacts/p10-safety-data/matched-outcomes-8paxog2s --device cuda:0`.
68 focused tests, make check and docs pass. Real-data CPU preflight confirms
10,402 train/2,205 validation samples, 8,785 optimized train frames, input layout
7x2x48x64 plus96 proprioception plus nominal/candidate twists, and unchanged
submitted audit hash. It creates no model/optimizer/checkpoints. Synthetic CPU
one-epoch fitting and weights-only best/last reload pass. Evidence:
`validation/execution-risk-training-preparation-2026-11-28.md`.

2026-11-28 matched GPU bundle reviewed: all 48 episodes pass raw-data re-audit,
actual initial state/input matching in 12 groups and cross-role state isolation.
Train:10,402 samples,3 hazardous episodes,150 positive/8,635 event-free/1,617 unknown
windows per channel. Validation:2,205 samples,9 hazardous episodes,450 positive/
1,608 event-free/147 unknown. Baseline data readiness is accepted; no model fit or
safety acceptance. Preserve the more hazardous validation distribution and all
masks. Next mainline is the first masked offline command-conditioned risk/tracking
baseline; low-speed optimization stays deferred. Evidence:
`validation/execution-outcome-matched-2026-11-28.md`.

Implemented (2026-11-28): independent candidate RNG and opt-in
validation collection, with matched initial-state/input fingerprints. Frozen
48-episode protocol before GPU collection: train free/left_open/both_open with
reset seeds10--12, validation right_open with seeds110--112, four independently
sampled forward candidates spanning equal-width strata of [0,0.7]. Cross all four
candidates at every start within each split. Keep entire start groups in one
split; never use dead_end/test or old distance-teacher validation as risk targets.
Default collector behavior remains train-only with its legacy candidate seed.
Dry-run planning and post-collection integrity/pairing/coverage audit are ready;
no automatic fitting, threshold tuning or low-speed optimization. Entry:
`uv run --no-sync python scripts/benchmarks/run_matched_execution_outcomes.py`.
60 focused tests, make check, docs and real-checkpoint dry-run planning pass.
The subsequent GPU matrix and actual pairing/coverage are now reviewed above.
Evidence: `validation/execution-outcome-matched-preparation-2026-11-28.md`.

2026-11-28 GPU pilot reviewed: 12 episodes/3,125 samples pass hash, input alignment
and independent per-window target checks. Four contact/nonfoot-ground events
produce 200 positive windows per channel, alongside 2,533 complete event-free
and 392 unknown windows; 2,537 tracking windows are complete. Collection/label
integrity is accepted. No risk model has been trained or evaluated. Coverage is
limited to four forward speeds coupled to four reset seeds, co-occurring collision/
instability targets and no independent outcome validation bundle. Next: decouple
candidate/reset sampling, collect matched-start candidates and freeze a separate
outcome-validation protocol before fitting. Low-speed improvement remains deferred.
Evidence: `validation/execution-outcome-pilot-2026-11-28.md`.

User steering 2026-11-28: defer low-speed/multi-axis locomotion optimization to
TODO and continue the learned perceptive safety mainline with the frozen actor.
This supersedes the proposal to require locomotion fine-tuning first. Its measured
limits remain part of evaluation; do not compensate with a hand-tuned cutoff.

Current implementation scope: collect pre-action temporal depth/validity,
command-free proprioception, desired nominal command and one constant candidate
command per episode. Reuse the standalone evaluator, isolated visual inputs,
existing randomized spawn validation, contact/health checks and frozen policy.
No world pose, collision rays or future observations enter the predictor inputs.
Privileged contact/termination evidence is used only for outcome supervision.

Targets are per-channel collision/instability within an explicit time horizon,
with unknown=-1 for right-censored negatives. An observed event is positive even
if it ends the episode early; no event is negative only after the full horizon.
Collision and instability are censored independently. Tracking MAE against both
candidate and desired command is supervised only for complete horizons, so
stationary non-following is not interpreted as successful task execution.
Never cross reset boundaries or assign counterfactual outcomes to unexecuted
candidate commands. Fixed candidates are held across each labeled window.

Missing perception is represented by the existing validity channel. Neither
front-only coverage nor clear depth proves that reverse/lateral candidates are
observable/safe. No predictive uncertainty calibration or learned policy is
implemented in this data stage. Future training must use label masks and explicit
coverage/calibration audits; transfer is an evaluation requirement, not a claim.

The collector defaults to train catalog scenarios; validation now requires an
explicit opt-in, and test scenarios are always excluded. Old validation/test
data stay unchanged. The first pilot sampled forward candidates continuously
within [0,0.7] m/s and randomizes accepted starts/headings; this does not establish
arbitrary-direction coverage. Review actual hazardous/nonhazardous exposure,
tracking, censoring and pose diversity before any training. Existing teacher-alpha
datasets and Student weights remain frozen as baselines.

Implemented: independent collector and optional callbacks in the project
evaluation script. A shared randomized-reset utility now serves both offline
collectors; the original collector keeps its wrapper/defaults. No generic runtime,
play/demo/task defaults or dependency edits. The original distance-teacher
datasets use their existing schema; execution outcomes use a separate schema and
are not accepted by the old teacher-label trainer.

Entry: `bash scripts/benchmarks/run_execution_outcome_pilot.sh [checkpoint]`.
Twelve train-only collections (free/left_open/both_open x seeds0--3), 300 steps,
one-second outcome horizon, accepted randomized starts and independently seeded
forward candidates. New directories, source snapshots and per-case failure
retention; nonzero exit if any process fails. No GPU collection, model fitting or
test inference has been run by the agent in this implementation task.

Verified: 48 focused tests covering independent channel censoring, no fabricated
tracking targets, command alignment, pre-action copies, no privileged predictor
fields, train-only collection, actual launcher arguments/failure continuation,
existing spawn retry/device checks and response/evaluator regressions. make check
and docs build pass (existing Torch JIT and external intersphinx warnings).

CPU physical integration fixture completes 160 transitions before actual robot
obstacle contact and nonfoot ground contact. With a 50-step horizon it yields
50 positive windows in each risk channel and 111 complete tracking windows.
Synthetic camera/no Gaussian renderer means this is wiring/physics evidence only,
not training data, GPU collection or safe-control acceptance. Fixture/report hash
and source are archived at
`artifacts/p10-safety-data/execution-outcome-cpu-precheck-20261128/`.
Risk calibration, training, learned correction and cross-scene evaluation remain
unimplemented next stages. The subsequent GPU pilot coverage review is above.
