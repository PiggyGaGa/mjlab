# Matched candidate collection and outcome validation preparation

The first outcome pilot has valid labels but candidate speed and reset pose are
coupled by seed, with no outcome-validation bundle. This task prepares a crossed
collection design and data audit before any risk-model fit. Low-speed/multi-axis
locomotion optimization remains deferred, per the user.

## Additive collector options

`--candidate-seed` selects a local CPU generator independently of reset/camera
RNG. `--candidate-vx-range MIN MAX` specifies a finite increasing sampling range.
An explicit candidate command excludes simultaneous sampling options. Without
new options the legacy seed-based [0,0.7] draw and default train-only restriction
remain unchanged. Tests verify exact legacy values and no global RNG advancement.

`--allow-validation-scenario` explicitly enables the catalog's validation role.
Even with that flag, test scenarios are rejected before policy execution. Both
train and opted-in validation use the same existing randomized-spawn acceptance
checks. New validation samples are marked collection_split=validation,
usable_for_training=false and usable_for_evaluation=true. Old teacher validation,
test data, baselines and the actor checkpoint are preserved.

Each collection records a fingerprint of actual accepted qpos/qvel and another
of initial captured temporal camera/proprioception inputs. The latter excludes
nominal/candidate commands, so it tests shared perceptual/robot state rather than
requiring candidate features themselves to be identical. These fingerprints are
diagnostics, not predictor inputs. State copies explicitly detach and move to CPU.

## Frozen collection protocol

Before any GPU result is seen, `run_matched_execution_outcomes.py` saves plan.json,
checkpoint identity and collector/evaluator/target/sampling/protocol source
snapshots. The version-1 plan is:

| Role | Scenarios | Reset seeds | Candidate seeds | Episodes |
| --- | --- | --- | --- | --- |
| Train | free, left_open, both_open | 10,11,12 | 1000--1003 | 36 |
| Validation | right_open | 110,111,112 | 2000--2003 | 12 |

Four equal-width forward-vx sampling strata cover [0,0.7] m/s. Each candidate is
sampled once for that split and crossed with every reset, so command selection
does not follow a particular pose. Strata are data excitation, not controller
rules or a speed deadzone fix. All trials retain one world, full Gaussian asset,
64x48 seven-frame depth/validity history, desired twist [0.5,0,0], constant executed
candidate, horizon 1 s and at most 300 transitions. Existing first-event/health/
bounds censoring stays active. The frozen actor and closed-loop targets are reused;
no shared runtime, generic play/demo, physics defaults, dependencies or driver edits.

One group consists of all four candidates for a scenario/reset. It stays entirely
in one role. No overlapping windows or alternate candidates at the same start are
randomly divided across train/validation. Reset seeds are disjoint and actual
initial physics-state hashes must also be disjoint between roles. Later candidate
trajectories diverge; labels apply only to executed candidates at recorded states.
Matched initial states do not create counterfactual labels for all later frames.

## Post-collection audit

For every planned trial the audit checks role flags, source/checkpoint/sample
identity, captured shapes/finiteness/validity, command/motion alignment and actual
events. It independently recomputes labels over explicit future windows, tracking
MAE and censoring masks. It compares recorded installed build/camera/scene
identities across the bundle. It does not infer matching merely from reset seed.

`audit.json` separates:

- integrity_passed: all 48 trials and raw targets pass checks;
- matched_starts_passed: each of 12 groups has four equal initial physics and
  camera/proprioception fingerprints;
- split_start_states_disjoint: actual accepted physics states do not cross roles;
- split_class_coverage_passed: both roles have positive/event-free targets in each
  risk channel and complete tracking windows;
- baseline_data_ready: conjunction of those checks, not a learned-safety pass.

Group-level distinct-state/input counts identify pairing failures. Missing cases,
corrupted censored labels or role leakage remain explicit audit issues. The tool
retains independent collection failures and runs other cases, then returns a
nonzero status if execution or audit readiness fails. Missing classes are not
invented or resampled automatically. A ready baseline bundle still does not prove
adequate statistical power, separate failure-mode coverage, calibration or transfer.

## Usage and completed local checks

```bash
uv run --no-sync python scripts/benchmarks/run_matched_execution_outcomes.py
```

Use `--dry-run` to prepare only plan/source snapshots. The real-checkpoint dry run
was completed locally without GPU collection. A fresh matched-outcomes-* directory
is created under artifacts/p10-safety-data; existing directories are never reused
by collection. Logs, plan, manifests/tensors and audit/summary stay together.

```bash
uv run --no-sync python scripts/benchmarks/run_matched_execution_outcomes.py \
  --audit-only /path/to/matched-outcomes-directory
```

Verified: 60 focused tests across candidate RNG/default preservation, opt-in
validation and test exclusion, role flags, initial input hashing, full protocol
crossing, dry-run no-execution, command argv and failure continuation, actual
48-trial tensor audit fixtures, corrupted censor labels, role leakage, mismatched
initial states, cross-role physical overlap and absent validation hazards. Existing
outcome/evaluator/response/spawn/boundary tests also pass. make check and docs pass;
tests retain the existing Torch JIT warning and docs one external intersphinx
warning. Synthetic audit fixtures are unit-test evidence, not real GPU pairing.

Actual 48-trial GPU collection, matching and event coverage remain pending. No
new risk model, validation predictions, calibration or runtime gate was fitted.
Forward-only sampling and one visual asset remain explicit scope limits; the
original held-out dead_end test remains unused.
