# Learned depth safety gate: data and baseline preparation

2026-11-30 joint closed-loop stage1 executed on actual GPU and verified. Student
best controls and model_29999 executes; the full risk predictor only monitors.
All four Student cases avoid contact/instability, free progress passes, but three
obstacle issued-vx MAEs0.151/0.165/0.204 fail the frozen0.10 criterion. Joint
acceptance remains unpassed; no prediction/ranking or no-contact-only shortcut.
Ranking and branch collection remain deferred. Evidence:
`validation/depth-vision-joint-stage1-2026-11-30.md`.

User steering2026-11-29: proceed with joint closed-loop safety/tracking evaluation
first; defer candidate ranking and its additional data/training. The predictor is
not a velocity controller, so explicitly distinguish a learned command-producing
Student from passive risk monitoring. No diagnostic threshold becomes a new
runtime rule. Next-step owner: `mjlab-3dgs-closed-loop-evaluation.md`.

2026-11-29 same-state execution pilot completed with task-local in-place forks:
4 matched groups/16 candidates, exact restored state/history/RNG, all full1s
horizons event-free. State-fork mechanism is verified, but conditional risk
coverage is not ready (zero contrasts/positives). Seeded replay was rejected;
no threshold/rule patch, new risk fitting or runtime gate. Next broadens training
prefix-state coverage with a frozen protocol. See
`validation/branched-execution-pilot-2026-11-29.md`.

2026-11-29 input ablation experiment complete, actual RTX3060 GPU and six-checkpoint
independent review: selected full/no_depth/no_candidate NLL0.25945/0.61692/0.25248,
collision misses147/450/142 of450. Depth helps current prediction; candidate
input's added risk value is not demonstrated. All three fits and audits passed,
but no model is accepted for safe control. Next plan is actual same-state command
branching to study conditional ranking, preserving data roles and learned methods.
See `validation/execution-risk-input-ablations-result-2026-11-29.md`.

2026-11-29 retrained full/no_depth/no_candidate comparison is implemented and
CPU-preflighted. Optional masks apply during both fitting and evaluation; default
full checkpoints/forward behavior remain compatible. A standalone frozen matrix
checks real validation identity and selected checkpoints before reporting. The
single-seed GPU experiment was pending at preparation time and subsequently
completed as recorded above, with no inference-only perturbation or runtime gate.
See `validation/execution-risk-input-ablations-2026-11-29.md`.

2026-11-29 expanded model reviewed: selected epoch4 NLL0.25951, collision misses
147/450 and false alarms54/1608; instability148/450 and57/1608. Strict CPU reload,
fresh raw audit and archived prediction-metric reconstruction pass. All9 eventful
validation episodes have some positive-window alert, but warnings may be brief
and the generalization gap persists. Offline improvement is accepted; runtime
safety remains unaccepted. Preserve selection/threshold and perform predeclared
input-dependence diagnostics next. See
`validation/execution-risk-expanded-baseline-2026-11-29.md`.

2026-11-29 expanded data readiness accepted after raw audit and CPU preflight:
144 train episodes,36 unique starts and18 independently hazardous starts per
channel, with frozen validation copied byte-for-byte. Next experiment is the
same-recipe fresh offline model; no runtime installation or test inference.
Later divergent candidate trajectories are not matched near-hazard counterfactuals;
the two risk channels still coincide. Evidence:
`validation/depth-vision-expanded-data-2026-11-29.md`.

Canonical task package: `mjlab.tasks.depth_vision` (user-selected name).
Ownership migration and compatibility validation are complete; see
`validation/depth-vision-task-migration-2026-11-28.md`. This organization does
not imply acceptance or runtime deployment of the learned risk baseline.

2026-11-28 first real-outcome risk fit completed and audited. Selected epoch1
has399/450 collision misses and402/450 instability misses; last epoch30 has385/450
for each, both0/1608 false alarms. Last risk NLL2.66623 worsens despite online train
NLL near0.00011. Tracking-error regression improves, not robot control. Do not
integrate either model into a runtime gate or retune selection/threshold on these
validation results. Freeze baseline and expand independent train approach/start/
candidate coverage next; low-speed optimization stays deferred. Evidence:
`validation/execution-risk-baseline-2026-11-28.md`.

2026-11-28 offline execution-risk/tracking trainer prepared and verified. It reuses
upstream SpatialSoftmaxCNN, candidate/proprioception inputs and real-outcome masks;
uses train-only normalization and fixed plain BCE+Smooth-L1, selecting best by
validation risk NLL. Read-only real-data preflight and 68 focused tests/check/docs
pass; synthetic CPU checkpoints reload strictly. No formal GPU fit, real-data
model predictions, test inference or runtime gate. Evidence:
`validation/execution-risk-training-preparation-2026-11-28.md`.

2026-11-28 matched outcome bundle accepted for an offline baseline: raw re-audit
matches submitted readiness, 12 initial-state/input groups match and split states
are disjoint. Train36 episodes/10,402 samples with3 hazardous episodes; validation12/
2,205 with9. Label masks and event coverage pass, but two risk channels co-occur
and validation is more hazardous. Preserve it unchanged. Next is masked offline
risk/tracking model preparation, not low-speed optimization or more geometry work.
No fit/predictions or safety claim yet. Evidence:
`validation/execution-outcome-matched-2026-11-28.md`.

2026-11-28 matched-outcome collection prepared: candidate RNG is independent,
validation is explicit and test excluded. A frozen 36-train/12-validation plan
crosses candidates at each start, with actual initial state/input fingerprint,
role, raw-target and exposure audits. 60 focused tests, make check, docs and
dry-run planning pass; real GPU data/readiness and model fitting remain pending.
Owner: `mjlab-3dgs-execution-outcomes.md`. Low-speed work stays deferred.

2026-11-28 actual-outcome pilot reviewed: 12 train episodes, 3,125 aligned samples,
200 event-positive/2,533 complete event-free/392 unknown windows per risk channel.
Four physical events, with collision and nonfoot-ground targets identical. Pilot
collection/label integrity passes, but four seed-coupled forward commands and no
outcome-validation set do not establish risk accuracy or transfer. Next data stage
decouples candidate/reset sampling and freezes independent validation before
fitting; no new model or low-speed optimization. Evidence:
`validation/execution-outcome-pilot-2026-11-28.md`.

User steering 2026-11-28: defer locomotion low-speed/multi-axis improvement to
TODO, retaining the current frozen executor and observed limitations. Continue
command/state-conditioned safety learning, beginning with actual execution
outcomes and horizon/censoring supervision instead of more distance-rule fitting.
This supersedes the earlier fine-tuning-first recommendation. Data-stage owner:
`mjlab-3dgs-execution-outcomes.md`. Existing baselines remain frozen; no new fit
or calibrated-risk/transfer claim follows from implementing a collector.

2026-11-28 GPU support/direction matrix complete: 18 episodes, 22 phase windows,
3,900 control steps checked; no recorded contact/fall. Neither support restores
tested low translation or yaw following. The frozen actor is not an accepted
three-axis executor in this configuration. Close geometry diagnostics and define
learning-based locomotion coverage/acceptance before further safety-controller
training. Preserve original actor/gate baselines; no compensation rule or new
training. See `validation/locomotion-support-comparison-2026-11-28.md`.

2026-11-28 configuration/support diagnostic: saved actor/action/initial robot
and solver fields match current evaluation; nominal physics/startup/reset and
terrain protocol differ. CPU plane control still fails requested vx=0.2 while
following 0.5, so the box shape alone does not restore tracking. Optional support
control and 18-case GPU direction comparison were prepared; GPU review is above.
No learned gate, reward, threshold or model changes. See
`validation/locomotion-support-control-2026-11-28.md`.

2026-11-28 full GPU command-response diagnostic completed: both frozen actors
undertrack tested low commands without a gate, including moving-to-slow profiles.
User actor's final vx at requested 0.2 is about 0.0002 from reset and 0.0011 after
walking, versus 0.4602 at constant 0.5. All 24 episodes complete without recorded
contact/fall. Zero commands still have transient reverse motion. This closes the
response sweep, not safe tracking acceptance. Next scope is locomotion command
coverage/scene-transfer verification and transferable command/state-conditioned
execution-outcome learning; no manual cutoff or fitted inverse mapping.
Evidence: `validation/locomotion-command-response-2026-11-28.md`.

The following CPU/preparation records describe earlier evidence.

2026-11-27 CPU plant-response continuation:the user-specified velocity model
also decelerates near rest when command changes0.5->0.2, with final vx0.0011
despite ongoing0.2 input; it tracks0.5 at about0.4563 in the preceding window.
No gate or obstacle contact in this probe. Treat as limited CPU execution
evidence, not a fitted cutoff or full GPU result. Next requirement remains
command-response coverage/actual-outcome supervision, with no hand-tuned fix.
`validation/locomotion-command-response-cpu-brake-2026-11-27.md`.

2026-11-27 first closed-loop matrix reviewed:16/16 completed; each Student
checkpoint completes four10s episodes without observed contact/fall. Nominal
collides in all three obstacle cases. Free last preserves97.48% of nominal
displacement with vx MAE0.06805 versus nominal0.05675. However both/right last
commands0.20--0.23m/s at the end while actual vx is near zero, without any
alpha<=0.1 requests. Do not declare accurate safe-command tracking or learned
stopping achieved. Isolate low-level command response before interpreting high-
level commands as motion; preserve transferable execution-outcome supervision
mainline and avoid a hand-tuned deadzone clamp. Evidence:
`validation/learned-safety-closed-loop-2026-11-27.md`.

User-authorized next evaluation: joint closed-loop baseline diagnostics. A
standalone evaluator composes current Student inference with the frozen actor
through an explicit command-slot replacement, using only visible camera/history
and nominal velocity. No hand-tuned correction, new training or shared runtime
change. Compare nominal, shared-camera existing rule, and recent-dropout best/last
on free/left_open/both_open/right_open with collision/fall/tracking/attenuation
metrics. Original held-out test stays unused. CPU wiring and first3DGS GPU
outcomes are now reviewed above. This measures existing baselines while transferable
risk/velocity-policy design remains the algorithm mainline. Owner:
`mjlab-3dgs-closed-loop-evaluation.md`.

User steering (2026-11-27): prioritize a transferable learning algorithm across
scenes, motion directions and related robot tasks. Do not drive the mainline by
rules/patches tailored to a handful of validation frames. The recent dropout
run is an optional ablation, not the mainline algorithm; it was subsequently
completed by the user and reviewed below. Do not launch more such fits
automatically. Preserve its code/results and historical baselines.

Completed optional ablation:recent-dropout-baseline-1kSKB5Oh,30epochs. Selected
best=epoch12 has0/32 validation misses and12/97 false stops; last has2/32 misses,
0/97 false stops, alpha MAE0.04043. Synthetic two-frame training-input stress
misses drop18/124 to0/124, but clean train input gains19 false stops. CPU and
source-hash checks pass; no runtime acceptance or transfer result. This closes
the optional experiment, with no further case-specific training planned.
Evidence: `validation/learned-safety-recent-dropout-result-2026-11-27.md`.

Next design deliverable (planned, not implemented): define a shared interface for
temporal visual features, robot motion state, nominal/candidate velocity commands
and task-provided safety costs. Learn command-conditioned short-horizon risk and
velocity correction with a separately reusable locomotion interface. Candidate
supervision should come from executed-command outcomes (contacts, loss of
stability and tracking) with explicit horizons/censoring; current front-distance
alpha imitation remains a baseline. Do not assume that adding arbitrary command
directions to the current front-sector teacher creates valid labels. Existing
forward-only data cannot establish this broader capability. Architecture/method
transfer and zero-shot checkpoint transfer are distinct claims.

Before a new model/fit, specify input observability (including missing/out-of-view
content), risk targets and uncertainty semantics, required collection coverage,
and held-out scene/direction protocols. Keep existing validation/test roles and
historical results frozen. Evaluate tracking, contacts/falls and intervention
together, including both conservative failure and unsafe reopening. No promise
of cross-robot/general-task transfer without evidence. Generic data augmentation
may remain an ablation; it is not the algorithm contribution or a runtime rule.

Completed optional experiment (kept as an ablation under the steering above): train-only
recent-frame dropout, with
probability0.1 per sample and a uniformly selected one/two-frame missing suffix.
Keep existing datasets, camera dimensions/history, architecture, labels, loss,
threshold and validation selection unchanged. Preserve older valid history;
do not augment validation/test or add a runtime filter. Default probability0
must preserve historical behavior/RNG. Record the option in config/checkpoints.
Evidence: frozen randomized last has0/124 training misses on original input,
18/124 when the latest two frames are synthetically missing; validation106 has
two missing latest frames and is sensitive to a past-valid-frame counterfactual.
This supports a robustness hypothesis, not a unique cause or expected fix of
the separate97--100 threshold errors. Input-band audit finds85/1745 training
frames with teacher alpha[0.05,0.15], not a reason to relabel or tune thresholds.
Implemented: --recent-frame-dropout-prob defaults0; config and best/last record
the option.25 focused tests, make check, docs and synthetic CPU CLI smoke pass.
Entry: `bash artifacts/p10-safety-data/run-recent-dropout-baseline.sh` uses0.1,
same data/30epochs/seed0. User GPU fit subsequently completed; see result above.
Implementation evidence:
`validation/learned-safety-recent-frame-dropout-2026-11-27.md`.

2026-11-27 randomized-baseline-RJQKfb2U reviewed:30epochs complete. Selected
best is epoch4 with0/32 validation misses but20/97 false stops and excessive
free-space attenuation. Last has5/32 misses,0/97 false stops, alpha MAE0.05762;
CPU reload confirms counts/provenance. Residual misses are four late threshold
classifications (rows97--100) and one reopening at106, not physical stop-delay
measurements. No checkpoint is accepted for runtime control. Test remains held
out; no post-hoc threshold/selection change. Evidence:
`validation/learned-safety-randomized-baseline-2026-11-27.md`.

2026-11-27 randomized pilot reviewed: randomized-pilot-3ODeaiGi completed12/12
collections. Train1745 frames/124 stop positives; fixed validation129/32.
Each scenario has four different starts/headings and distinct relative motion,
not merely camera noise. Six nominal-command clips end on nonfoot ground contact;
no fall/low-pelvis flags. Hashes, reset boundaries and declared isolation pass.
Prepare a user-run randomized-data baseline with the same30epoch/batch32/seed0
protocol; derived positive weight becomes1621/124. No test inference, automatic
fitting or runtime integration. Shared-map/limited-heading coverage still applies.
Ready entry: `bash artifacts/p10-safety-data/run-randomized-baseline.sh`.
Evidence: `validation/learned-safety-randomized-pilot-2026-11-27.md`.

2026-11-27 randomized-pilot fix: actual sim.data.qpos is a Torch tensor; the
initial validator used NumPy directly and failed on CUDA before collecting rows.
Copy detached state to CPU explicitly before NumPy conversion. Extend retry
regression coverage to real requires-grad tensors and a device-copy guard that
rejects direct NumPy access. CPU geometry checks alone did not cover this bridge.
Existing failed artifacts are retained; rerun the pilot into a fresh directory.
Local17 sampling/boundary tests, make check and git diff --check passed. Real GPU
collection after the fix subsequently completed in the reviewed pilot above.

Implemented data work: opt-in randomized reset offsets (x/y/yaw) using the
existing root reset event, limited to train scenarios and single-world,
first-termination collections. Rejection-check actual reset qpos against the
compiled collision model on CPU: allowed root region, support under both feet,
and no initial robot/environment penetration or obstacle clearance below the
configured margin. Bounded retry must fail explicitly. Record accepted world
root pose, retry diagnostics and sampled trajectory poses; retain fixed legacy
defaults and val/test inputs. Forward nominal speed remains0.5m/s. No automatic
training; review actual pose/label diversity before selecting the next dataset.
Entry: `bash artifacts/p10-safety-data/run-randomized-safety-pilot.sh` prepares12
collections with offsets x±0.6m/y±0.4m/yaw±60degrees, not a full-map sampler.
Local32 focused tests, make check, docs and launcher stub checks passed. GPU
rollouts and actual label/trajectory diversity were subsequently reviewed above.
Implementation evidence:
`validation/learned-safety-randomized-spawn-2026-11-27.md`.

2026-11-27 expanded run reviewed: expanded-baseline-1TMDiYmO/model completed30
epochs. Selected best remains epoch1: validation misses8/32, false stops2/97;
last misses17/32 with0/97 false stops. CPU reload confirms these counts and source
hashes. Improved versus prior32/32 misses, but best strongly attenuates free
commands and last fits train without reliable validation stopping. Neither is
accepted for runtime integration. Next priority is real approach variation, not
more near-identical seeds or more epochs. Test predictions remain uninspected.
Evidence: `validation/learned-safety-expanded-baseline-2026-11-27.md`.

Next authorized step (2026-11-27): prepare an expanded-data offline training
launcher using the nine audited train directories and fixed right_open validation.
Reuse the existing trainer with the previous seed0/batch32/30-epoch protocol,
learning rate3e-4 and weight decay1e-4. Recheck input hashes, isolation and class
coverage before fitting; preserve previous runs and exclude held-out test data.
GPU training remains user-run. No architecture, threshold or runtime changes.
Launcher ready: `bash artifacts/p10-safety-data/run-expanded-baseline.sh`.
It uses a fresh expanded-baseline directory and verifies new manifest/chunk hashes
against the reviewed audit SHA256 before entering the existing strict trainer.
No prior dataset/model is overwritten and no test dataset is passed. The existing
train-derived positive weight changes to1095/138, while the loss recipe remains
unchanged. This compares the data bundle, not a pure independent-seed ablation.
Verified: shell syntax, real CPU re-audit of all ten datasets and preflight, and
recorded training argv with only the GPU trainer replaced by a stub. Injecting a
dataset issue into a temporary audit exits with status1 before training. The
source audit/datasets remain unchanged. Student/isolation tests17 passed with one
existing Torch JIT warning; git diff --check passed. User subsequently completed
GPU fitting; results are reviewed above. Runtime/trainer/core code were not edited
for this launcher.

2026-11-27 collection review: expanded-data-Xq55LhYA completed. Nine train
collections contain1233 frames/138 stop positives; fixed validation129/32.
All declared isolation/chunk checks pass; first-terminal boundaries work. The
three seeds per scene chiefly change camera corruption: motion/teacher labels
are nearly identical, so this is three approach geometries with observation
variants, not nine independent trajectories. Test was intentionally omitted from
the audit, explaining its all-splits coverage=false. No fitting or test inference
was started. Evidence and next comparison limits:
`validation/learned-safety-expanded-data-2026-11-27.md`.

Next data iteration: add the existing left_open training scenario and seeds0/1/2
for free/left_open/both_open. Keep right_open validation and dead_end test fixed;
do not inspect test predictions or modify the failed baseline/thresholds. Introduce
an opt-in collector mode that disables auto reset and ends on the first terminal
transition in any world. Store termination diagnostics in metadata, not a reset
frame masquerading as a terminal observation. Stop-label quotas must not force
repeated same-seed episodes. Default collection behavior remains reproducible.
Different seeds can vary initial state/noise but do not establish independent
layouts. One episode per collection prevents within-run reset duplication, not
all cross-run trajectory similarity. This is a data-coverage experiment, not an
assumed fix for the observed validation failure. No automatic retraining.

Implemented: collector flag `--stop-on-first-termination`, action/sample counters,
stop reason, separate terminal-transition metadata and collector SHA256. Reuses
the existing `auto_reset` configuration; no shared runtime changes. Regression
coverage checks default reset behavior, first termination and label-quota exit.
The launcher `artifacts/p10-safety-data/run-expanded-safety-data.sh` creates a
fresh output directory for nine single-world collections, free capped at128
steps and obstacles at500, with no positive-label quota. It audits the nine train
datasets plus the original right_open validation and does not read test
predictions or start training. GPU collection and coverage review completed on
2026-11-27 as recorded above; independent trajectory coverage remains limited.

Local verification on2026-11-26: `make check` passed; boundary/Student/isolation
tests20 passed (one existing Torch JIT warning); docs built (one external
intersphinx network warning). Launcher syntax and stub execution verified nine
collection calls and one audit with fixed validation; no real GPU job was run.

Status: legacy data/baseline audit and explicit input checks implemented and locally
validated; isolated pilot and expanded-data thirty-epoch baselines audited. Both
fail validation stopping. The randomized-data baseline is also audited; its
selected best over-brakes while last retains five validation misses. No
closed-loop Student acceptance or deployment.

Keep the main loop as 3DGS temporal depth/validity + nominal velocity command ->
learned safety gate -> frozen locomotion actor. Reuse the existing visual Student,
collector and training entry points. Preserve the closed rule-based Depth-Stop
layer and all historical checkpoints/datasets as references. Do not reopen P7's
rule/36-case decision or treat generic rendering speed as policy quality.

First audit: eleven local historical collection manifests lack visual_input
isolation declarations. Missing metadata means unknown, not confirmed isolated or
automatically proven contaminated. Both historical Student runs reference these
datasets. Keep their recorded results, but do not promote them to isolated visual
safety baselines. Initial work adds an opt-in dataset/trainer isolation check and
a read-only data inventory/coverage audit. Historical loader defaults stay usable.

An isolated declaration must explicitly identify 3DGS/visible-mesh camera sources,
camera groups [1,2], no collision-only camera content, teacher groups [1,3] queried
through isolated direct collision rays. Such metadata is a declared protocol,
not proof of every historical pixel; provenance and collector behavior still matter.
Collision labels are supervision/evaluation only, never gate/actor observations.

Audit schema/chunk shape, finite data, label ranges and stop counts by the existing
scenario train/validation/test split. Keep test scenarios out of model selection;
catalog splits share a map and do not establish unseen-map generalization. Exact
chunk hashes can identify some duplicates, not all overlapping temporal windows.
Teacher alpha/stop labels are reference supervision, not a safety guarantee or
proof that the frozen actor tracks low commands. Gate targets and closed-loop
metrics must remain distinct from nominal tracking and the actor's low-speed deadzone.

After auditing the legacy inventory, prepare a small isolated collection pilot
before any training. The recent sixteen-world throughput result belongs to the
Depth-Stop task, not the teacher's unaccelerated direct-ray collection workload;
do not assume its resource budget transfers unchanged. Pilot collection does not
imply adequate stop-label coverage or training readiness.

Initial baseline protocol:

- Preserve nominal-command/frozen-actor behavior and the closed Depth-Stop rule as
  closed-loop references, with the same actor and scene inputs.
- Keep the privileged collision-ray teacher as supervision/reference only; it is
  not a deployable visual baseline and its alpha does not guarantee safe dynamics.
- Reuse Student v2 (temporal depth/validity + nominal command, existing SpatialSoftmax
  encoder and clearance/validity/alpha/derived-stop outputs) as the first candidate.
  No new architecture or runtime student-command integration is claimed here.
- Use only train/validation splits for fitting/model selection; audit test data
  integrity and class presence without using test performance for tuning. Offline
  alpha errors, unsafe overestimation, false/missed stop need class denominators.
  Later closed-loop evaluation must also report contacts/falls, nominal and gated
  tracking, intervention/false-stop behavior and recovery separately. Historical
  near-zero overestimation alone cannot establish useful tracking or safety.

Implemented preparation: `validate_visual_isolation` is reused by the read-only
auditor and the dataset's optional `require_visual_isolation` switch. The trainer
exposes `--require-visual-isolation` and records it in config; historical defaults
remain available for reproduction. Strict loads additionally reject nonfinite
features/commands/labels, out-of-range teacher labels and non-binary stop labels.
The auditor verifies catalog split declarations, optional schema-v2 tensor/chunk
contents, hashes, per-split class counts and exact cross-split chunk duplicates.
It does not certify pixel content or declare a safe model.

Local inventory result: `artifacts/p10-safety-data/legacy-audit.json` has SHA256
`e05cdfa15d1396b64c3c0639e6c4c1d87cbfb4f5f9241d2617d5a0052a7eae05`.
All eleven manifests are unknown for visual isolation. Eight schema-v2 datasets
were loaded and checked (4,618 samples, finite features/labels/commands); the other
three remain unsupported legacy inventory. No identical serialized chunks were
found across splits, which does not rule out overlapping frames. There are zero
eligible isolated candidates and no eligible train/validation/test class coverage.

Both historical Student runs use these unverified-isolation datasets. Preserve
their metrics/checkpoints: v1 reports test alpha MAE 0.20688, false-stop rate
0.19699 and missed-stop rate 0.90909. Spatial v2 reports combined alpha MAE 0.22528,
false-stop rate 0.36630 and missed-stop rate zero, but dead_end false-stop rate
0.99784. These are archived teacher-label comparisons, not new isolated/closed-loop
claims; they illustrate why low missed-stop or unsafe-alpha rates are insufficient.

Next desktop pilot:

```bash
bash artifacts/p10-safety-data/run-isolated-safety-pilot.sh
```

It uses the existing collector's default isolated camera/direct-teacher-ray path,
one world, the frozen actor, seed42, and fresh outputs. Free supplies a short
128-step negative-control collection; both_open/train, right_open/validation and
dead_end/test allow up to 500 steps or 32 positive stop labels. Nominal-command
rollouts deliberately collect simulated approaches while labels remain teacher
outputs, as supported by the existing collector; this is supervised data sampling,
not demonstration of a safe controller. Episode/reset/termination fields remain
in chunks. No legacy shared-render-context flag is passed. Afterwards the same
read-only auditor checks the four outputs. Reaching a stop-count target is not
guaranteed. A small balanced pilot still does not justify a final trained policy;
review actual labels, termination/reset histories and input provenance first.
No model fitting, GUI run, driver change or runtime upgrade is started by this step.

Validation completed: seventeen focused CPU tests passed, with one existing Torch
JIT warning. They cover historical dataset compatibility, unknown/incompatible
isolation declarations, nonfinite/non-binary labels, valid declarations, class
coverage and exact cross-split chunk overlap, plus existing visual-isolation
regressions. `make check` passed Ruff, ty and pyright (zero errors/warnings).
Documentation built with one external intersphinx inventory network warning.
Pilot shell syntax and a stubbed five-command sequence (four collection cases and
one audit) passed without any real GPU collection or training. The local legacy
inventory audit ran read-only with CUDA hidden. `git diff --check` passed.
Only the project-specific Student dataset and trainer interfaces change, via
optional flags with their existing defaults preserved; play/demo, shared sensor,
simulation and camera runtimes remain untouched. The isolated manifest declaration
is intentionally checked by one shared helper instead of separate trainer/auditor
interpretations. Version-sensitive renderer/teacher behavior was subsequently
exercised in the user's pilot; it is not a general renderer correctness proof.

The completed `isolated-pilot-jOP8lqfN` provides four declared-isolated datasets
passing audit and strict loading. Train has 578 frames/32 stop positives,
validation 129/32, test 264/32. Both_open/dead_end nominal sampling includes two/one
nonfoot-ground terminations and repeated reset trajectories, so these are not safe
demonstrations. See [pilot audit](validation/learned-safety-isolated-pilot-2026-11-26.md)
for hashes, reset/termination alignment and the fixed thirty-epoch Student-v2
baseline protocol. Test is held out from fitting. No threshold/rule is changed
and no training has yet run.

The user subsequently completed `pilot-baseline-Vk794rER`: strict Student-v2,
thirty epochs, train/validation only. Best validation loss is epoch1; both best
and last miss all32 validation stop positives. Epoch30 fits training positives
but predicts alpha0.286--0.595 on validation positives (stop threshold0.1).
Read-only CPU prediction diagnostics confirm the train/validation gap and preserve
all model files. Held-out test predictions were not examined. This candidate is
not ready for the safety loop; next investigate single-pillar/multi-seed/episode
coverage rather than only adding epochs or adjusting thresholds. See
[failed pilot baseline audit](validation/learned-safety-pilot-baseline-2026-11-26.md).
