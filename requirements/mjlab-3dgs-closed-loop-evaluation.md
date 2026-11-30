# Learned safety gate closed-loop evaluation

2026-11-30 actual stage1 completed and independently reviewed:
joint-acceptance-dfvb8e6c,8/8 jobs with zero execution errors. Student controls,
latest full risk model passively monitors, user's model_29999 executes. All four
Student cases complete10s without contacts/instability; free displacement retention
92.71% and mean alpha0.9334 pass. Obstacle issued-vx errors0.15069/0.16486/0.20374
exceed the frozen0.10m/s criterion, so joint acceptance fails. Keep this verdict,
ranking deferred and bottom-policy low-speed work deferred; no threshold/rule fix.
Evidence: `validation/depth-vision-joint-stage1-2026-11-30.md`.

Execution scope2026-11-30: proceed with the previously recommended direct
Student-v2 controller plus observational latest full risk model, using the user's
model_29999 actor. Freeze Student best.pt by its existing offline selection; do
not select last or retune alpha from closed-loop results. The risk model cannot
modify commands, add thresholds, rank candidates or compensate low-speed motion.

Stage1 freezes seed42,500 control steps, free/left_open/both_open/right_open,
nominal versus Student (8 jobs), no test scenarios. Preregister engineering checks:
Student zero contacts/instability, finite full-horizon exposure, issued-command
MAE vx/vy<=0.10m/s and wz<=0.20rad/s; free Student mean alpha>=0.90 and net planar
displacement>=90% of the matched healthy nominal free baseline. Nominal obstacle
contacts are a comparison result, not an execution error. Report desired-command
errors separately because braking deliberately changes commanded velocity.
This is bounded same-scene stage1 acceptance, not generalization certification.

Risk monitoring logs probabilities and tracking-error predictions only. Its
held-candidate prediction contract does not match arbitrary future Student command
changes, so do not turn changing-command traces into held-candidate NLL/accuracy
claims. Record source/checkpoint identities and preserve all early stops/censored
exposure. Separate execution errors, integrity checks and joint acceptance.

User steering2026-11-29: prioritize joint closed-loop safety/velocity-tracking
acceptance now. Defer candidate-speed ranking, additional branched-state coverage
and related training; they are no longer prerequisites to this next mainline.
Low-speed locomotion optimization also remains deferred. Preserve completed offline
models, ablations, branch pilot and all data roles.

The evaluation must freeze controller/locomotion checkpoint identities, scene,
camera protocol, seeds, horizon and acceptance criteria before rollout. Compare
against nominal-command execution with the user's model_29999 frozen actor,
not the old model_99 blind reference used by closed-loop-joint-H0ALRZz7.
Report both desired-command and actually-issued-command tracking errors, actual
motion/progress, free-space unnecessary braking, collision/instability, completed
versus censored exposure and stop reasons. Stationary low-command response is not
automatically successful safe tracking; retain the limitation without compensating
the actor. Process completion or zero contacts alone is not joint acceptance.

Controller choice must be explicit: Student-v2 has a learned velocity-scale output,
whereas the current ExecutionRiskModel outputs risk logits/tracking-error estimates
and has no learned velocity command. Do not silently convert its fixed diagnostic
threshold0.5 into a runtime gate, or claim that passive monitoring controls speed.
The existing evaluator can execute Student-v2; latest-risk monitoring can be a
separately labeled observational component. Selection/thresholds, dataset roles
and held-out test access must not change implicitly. No new controller is
installed or new closed-loop acceptance claimed by this priority update.

2026-11-28 offline execution-risk baseline reviewed: fitting/provenance checks
pass, but best/last collision-window misses399/450 and385/450 do not support
runtime-gate integration. No new closed-loop rollout was run. Keep existing
frozen references and validation roles; next work broadens independent training
hazard/command-state coverage. Evidence:
`validation/execution-risk-baseline-2026-11-28.md`.

2026-11-28 matched execution-outcome data readiness confirmed by raw re-audit.
All 48 collections, 12 actual matched-start groups and split-state isolation pass.
The frozen bundle is ready for the first masked offline risk/tracking baseline;
no new controller inference or fitting occurred. Three training versus nine
validation hazardous episodes remain a limitation, not a reason to alter validation.
Evidence: `validation/execution-outcome-matched-2026-11-28.md`.

2026-11-28 executed-outcome GPU pilot audited: data/label wiring passes on 12
episodes and 3,125 samples, including correct unknown labels at truncation.
Only four hazardous episodes and no independent outcome validation are available;
next is matched-start candidate coverage and validation protocol preparation,
not locomotion fine-tuning. Evidence:
`validation/execution-outcome-pilot-2026-11-28.md`.

User steering 2026-11-28 supersedes the fine-tuning-first recommendation below:
defer low-speed/multi-axis locomotion optimization to TODO and continue learned
perceptive safety with the frozen actor. Actual executed-command outcome data
is the next mainline step, preserving tracking limitations in joint metrics.
The evaluator adds optional pre-action and post-reset observers for this isolated
collector; defaults and shared runtime/play/demo stay unchanged. Owner:
`mjlab-3dgs-execution-outcomes.md`.

2026-11-28 matched GPU support/direction matrix reviewed: 18/18 episodes complete,
22 phase windows and 3,900 steps independently checked, with no recorded contacts
or terminations. Plane support does not restore low forward/reverse/lateral or
tested yaw tracking. At vy +/-0.2 actual vy stays near zero; at yaw +/-0.4 actual
yaw is about +0.025/-0.031 rad/s on either support. Close this diagnostic; safe
tracking remains unaccepted. Next mainline is a learning-based locomotion baseline
with explicit multi-axis/slow/transition coverage and independent acceptance,
then perception-based safe command correction. No rule fit or new training.
Evidence: `validation/locomotion-support-comparison-2026-11-28.md`.

Historical support-control preparation follows; the GPU matrix is now complete.

2026-11-28 support-control implementation and CPU precheck completed. Opt-in
`--support plane` uses SceneCfg.spec_fn, retaining scene obstacles, camera, robot,
command injection and default scene support. Reports preserve source/effective
support parameters; original assets stay unchanged. Saved training uses a plane,
but changing the box to a plane alone still yields vx 0.00024 at requested 0.2
in CPU physics (synthetic camera), versus 0.4612 at requested 0.5. This does not
restore low-speed following and is not historical training reproduction.
24 focused tests, make check and docs pass. User-run 18-case matched GPU/direction
matrix is prepared; no GPU execution or new training occurred in this task.
Evidence: `validation/locomotion-support-control-2026-11-28.md`.

2026-11-28 GPU command-response matrix reviewed: 24/24 episodes complete,
36 phase windows and 5,700 control steps independently checked. Both frozen
actors receive the requested commands but produce near-zero final-window vx
for tested 0.05--0.25 inputs; the user actor tracks 0.5 at 0.4602 m/s.
After walking, a 0.2 command also yields only 0.0011 m/s. Zero-command
transients include backward motion. No recorded obstacle contacts or falls.
The diagnostic is complete; joint safe velocity tracking remains unaccepted.
Next: establish required locomotion command coverage and scene-transfer behavior,
then design command/state-conditioned learning from actual execution outcomes.
No fitted cutoff, compensation or new training. Evidence:
`validation/locomotion-command-response-2026-11-28.md`.

Historical preparation and CPU checks below are superseded by this GPU review.

CPU continuation reviewed:the user's model_29999 policy completes a7s
0.5->0.2->0 profile with no obstacle contact/fall. Final1s vx is0.4563 at command0.5,
0.0011 at command0.2 (after walking), and0.0049 at zero. Thus the mismatch also
occurs when entering the low command in motion, without a gate. Do not infer a
universal cutoff. Full GPU matrix remains pending; current tool environment
cannot access CUDA. Evidence:
`validation/locomotion-command-response-cpu-brake-2026-11-27.md`.

Next authorized verification: isolated frozen locomotion response, with no visual
gate and no deadzone compensation. User identifies the existing velocity run
logs/rsl_rl/g1_velocity/2026-10-24_16-15-47; latest-by-iteration model_29999.pt is
the primary comparison checkpoint (SHA2568ebe3be70a4078e24d07b13bde8be567e7096fd45335c263b8d269b82ac9a5ff).
Saved actor order,99-input/29-action dimensions, action scales and control dt0.02
match the current interface; strict execution loading passes. CPU4s checks find
user policy follows0.5 at about0.460m/s but from-rest0.2 response is near zero;
full GPU response sweep and moving-state probes remain pending.
Retain the prior blind actor as a separate reference. Earlier response conclusions
apply only to that blind checkpoint, not all G1 velocity policies.

Use constant body-frame command probes from reset plus moving-to-slow-to-zero
profiles to distinguish initialization/transient dependence. Reuse the evaluation
driver's command injection/contact/health checks via an opt-in command provider;
default joint matrix behavior stays unchanged. Preserve all transition samples;
report per-phase observed/censored exposure and final-window actual velocities,
errors and variability without inferring a universal cutoff. Keep full scene/
camera physics matching, one world and free scene for the first experiment.
No new training, runtime clamp or change to original model files.
Entry: `bash artifacts/p10-safety-data/run-command-response.sh`,24 cases across
the user's policy and blind reference, constant/braking profiles.19 tests,
make check/docs, CPU physics and launcher stub checks pass. Evidence:
`validation/locomotion-command-response-preparation-2026-11-27.md`.

First user-run matrix reviewed:closed-loop-joint-H0ALRZz7,16/16 processes complete.
Student best/last each has four10s no-contact/no-fall rollouts, while nominal
contacts in the three obstacle scenarios. Free last retains97.48% of nominal
displacement; obstacle last still commands about0.20--0.23m/s in both/right with
near-zero actual velocity. Joint command-following and transferable safety are
not accepted. Evidence: `validation/learned-safety-closed-loop-2026-11-27.md`.

User requested joint closed-loop validation after offline baselines. Build a
standalone evaluation driver composing existing task configuration, observation
manager layout metadata, frozen locomotion runner and Student-v2 inference.
No new training, hand-tuned runtime correction, generic play/demo change or P7
rule re-evaluation. This evaluates existing baselines, not the proposed future
transferable algorithm. CPU checks precede a user-run GPU matrix.

Protocol: single-world/no auto reset, fixed scenario command/start, matching
robust temporal visible-only camera inputs and nominal dynamics across modes.
Compare nominal passthrough, existing depth-stop adapter on shared camera inputs,
and explicitly chosen best/last checkpoints. The shared-camera rule reference
differs from historical direct-camera P7 runs and must be labeled accordingly.
The learned command is exactly alpha times nominal, with no binary-stop override,
extra smoothing or hidden fallback. Inject only the command term into a cloned
actor observation before its normal policy normalization. No geometry/teacher
labels enter either learned gate or low-level actor.

Record post-action measured body velocity against pre-action executed/nominal
commands, displacement/path, command attenuation/intervention and measured speed
during alpha<=0.1 requests. Free-space attenuation/tracking is reported separately;
nominal tracking error near obstacles alone is not a safety failure. Expand the
existing evaluation obstacle contact sensors to all robot bodies in this driver;
ground foot contact is excluded by the existing obstacle list. Retain contact
history, termination causes, nonfinite/overflow and region exits; stop on first
failure or horizon, preserving partial diagnostics/provenance. No aggregate
pass flag may turn standing still into evidence of useful tracking.

First matrix: free/left_open/both_open/right_open, seed42,500steps per mode, original
full splats and64x48/history7 camera, frozen locomotion checkpoint, latest user-run
recent-dropout best/last kept separate. Exclude held-out test unless explicitly
selected with a dedicated flag in later work. Partial episodes must remain
visible; no auto reset/warmup discards. No transfer/safety acceptance before
actual results and independent broader validation.

Implemented entry:
`bash artifacts/p10-safety-data/run-closed-loop-joint.sh`.
It creates a fresh closed-loop-joint-* directory for16 processes (four scenarios
times nominal/shared-camera-rule/best/last). Reports include source/asset/build
and checkpoint identity, command slot/input keys, per-step commands/state and
summary metrics. Numerical failures are execution errors; policy contacts/falls
are valid recorded outcomes, not successful safety acceptance. Independent cases
continue after execution errors; summary.csv/json preserve errors/missing rows.
Command reduction is computed from executed versus nominal planar command
magnitudes, so the existing rule's forward cap remains visible even if its raw
alpha is1. A gate's reported alpha alone is not sufficient to measure attenuation.

Local verification:31 targeted tests pass, including pre-action command vs
post-action velocity alignment, no binary-stop override, cloned actor-only input,
full robot contact configuration, termination/contact/overflow/bounds handling,
rejected transformed observation layouts, test-split CLI guard and preserved
partial error reports. make check and docs build pass (one existing Torch JIT
warning in tests; docs has one external intersphinx warning). Actual CPU physics
with the real frozen locomotion actor and recent-dropout last checkpoint executed
two steps using synthetic camera inputs; no full 3DGS perception result is
claimed by that smoke test. Shell syntax/stub matrix tests verify16 evaluator
calls plus summary, continuation on an injected execution error and nonzero exit.
Synthetic summary input verifies contact/error/missing cases remain visible.
git diff --check passes. No generic core/play/demo code changed in this task.

Completed: actual user-run GPU matrix and joint interpretation of contact/fall,
free-space tracking, low-command motion and horizon exposure. Next evidence gap
is isolated low-level command response plus broader scene/direction evaluation.
No overall goal-completion, Student deployment or transfer claim is made.
