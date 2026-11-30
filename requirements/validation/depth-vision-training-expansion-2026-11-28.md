# depth_vision training coverage preparation — 2026-11-28

Follow-up2026-11-29: actual expanded GPU collection and CPU preflight passed;
see `depth-vision-expanded-data-2026-11-29.md`. The preparation-only statements
below describe the evidence available on2026-11-28.

Implemented an opt-in `expanded-v2` profile in the existing matched-outcome
runner. The default 36-train/12-validation baseline recipe remains identical.
Reuse the frozen collector, spawn validator, outcome targets and dataset loader;
no shared core, play/demo, policy, model, loss or dependency changes.

## Frozen expansion

New training data: three existing train scenarios (free, left_open, both_open),
reset seeds20--31, four equal-width forward-speed strata over[0,0.7]m/s per start.
This gives36 scenario/reset groups and144 episodes. Candidate RNG seeds3000--3143
are distinct for every new episode and independent of reset/camera randomness.
The old protocol reused only four candidate values across its training starts;
the expansion samples144 distinct values. Spawn bounds, nominal command,
300-step limit,1s horizon and frozen locomotion policy remain unchanged. These
are sampling strata, not runtime control thresholds or hand-written hazard labels.

Validation is not recollected: copy the12 accepted reference validation episode
directories, binding exact manifest/sample SHA256 values and reference plan hash.
Require the baseline reference's read-only raw audit before creating the new
bundle, including dry-run, and on every expanded audit. Keep the reference
available. Validation provenance is checked against its original archived sources;
new training provenance is checked against new snapshots. Checkpoint/device must
match the reference; all collected build/scene/camera identities must agree with
the unchanged validation records. An incompatible environment fails audit.

The audit retains raw target/censoring verification, visible-input/physics-state
matching within each group, and actual cross-split state isolation. Report unique
initial physics states and independently hazardous initial states per split and
risk channel. Expanded readiness additionally requires more unique train starts
and more hazardous train starts per channel than the reference. Positive-window
counts alone cannot satisfy this comparison. No collection scheme guarantees
that hazards will occur; inspect actual coverage before another fit.

## Local verification

Real accepted reference:
`artifacts/p10-safety-data/matched-outcomes-8paxog2s`.
CPU read-only re-audit and expanded dry-run passed. Plan/source snapshots:
`artifacts/p10-safety-data/expanded-outcomes-plaaq8p6/`.
Reference review:
`artifacts/p10-safety-data/depth-vision-training-expansion-20261128/reference-review.json`.
The submitted reference audit SHA256 is unchanged:
`145e41468183fdf3a52e9c8214eba5e7b9a8c9d8a79e2e0e5e4aaff800cc2a46`.

Targeted tests cover deterministic role-preserving plans, per-start sampling,
exact validation copying, source-version separation, reference drift, raw target
and split integrity, insufficient independent-start coverage, dataset loading,
dry-run without collection and orchestration of train jobs only despite execution
errors. CPU regression command:

```bash
FORCE_CPU=1 CUDA_VISIBLE_DEVICES=-1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  UV_NO_SYNC=1 UV_CACHE_DIR=/tmp/p8-recovery-uv-cache \
  WARP_CACHE_PATH=/tmp/p10-closeout-warp MPLCONFIGDIR=/tmp/p8-mpl OMP_NUM_THREADS=4 \
  uv run --no-sync pytest tests/test_matched_execution_outcomes.py \
    tests/test_safe_velocity_risk.py tests/test_safe_velocity_execution_outcomes.py -q
```

Result:33 passed, one existing Torch JIT deprecation warning (25.82s).
Logs: `/tmp/depth-vision-expansion-tests-final.log`,
`/tmp/depth-vision-expansion-check.log`, `/tmp/depth-vision-expansion-docs.log` and
`/tmp/depth-vision-expansion-dry-run-final.log`.
`make check` passes formatting/lint/ty/pyright; docs build succeeds with one external
inventory warning. This is protocol preparation, not new GPU collection or fitting.
No NVIDIA device is available in the execution environment. The new dataset,
improved hazardous coverage and subsequent learned control remain unverified.
The previous risk baseline stays out of runtime control; low-speed work is deferred.

## User GPU collection command

Run from the project directory, keeping the original reference available:

```bash
uv run --no-sync python scripts/benchmarks/run_matched_execution_outcomes.py \
  --protocol expanded-v2 \
  --reference-bundle artifacts/p10-safety-data/matched-outcomes-8paxog2s
```

This creates a fresh `artifacts/p10-safety-data/expanded-outcomes-*` directory,
copies validation and collects144 new train episodes. It never fits a model or
reads test scenarios. Review `audit.json` and `summary.csv` after completion;
passing data readiness does not constitute calibrated-risk or safe-control
acceptance.
