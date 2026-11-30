# Learned upper command control with a frozen executor

2026-11-30 scope: replace geometric-alpha imitation as a new experimental
command-producing baseline, without changing that old controller or bottom
model_29999. Reuse upstream PPO and temporal visual actor/asymmetric critic.
Task-local VecEnv composition maps one continuous policy logit through sigmoid
to a nominal-twist scale. No candidate enumeration/ranking, deadzone cutoff,
risk threshold, handcrafted stop/resume condition or bottom-policy fine-tuning.

Use actual nominal tracking/contact/health rewards and an issued-versus-measured
execution-consistency cost computed before auto reset. Freeze the bottom actor
including normalization buffers; optimize only the upper actor/critic. Sample
only existing train spawn poses free/left_open/both_open on the same physical
asset, using public scene/reset APIs. Right_open/test are excluded from fitting.
Preserve existing task IDs, play/default runners, data and checkpoint schemas;
use a standalone experimental training entry point and explicit control contract.

First verify action/observation shapes, continuous mapping, reset semantics,
reward timing, frozen-weight integrity, finite real GPU PPO updates and checkpoint
reload. A short pilot is interface/learning evidence, not safe-control acceptance.
Evaluate the final pilot checkpoint under the existing fixed joint criteria,
without tuning thresholds or selecting training iterations on validation results.

Implementation (2026-11-30): `depth_vision/command_control.py` composes an existing
initialized RSL wrapper with the frozen executor; `config/g1/command_cfg.py`
defines the opt-in train-only profile, and
`scripts/benchmarks/train_depth_vision_command.py` writes source snapshots,
the control contract and checkpoints before final-checkpoint evaluation. Existing
registered tasks still expose their original 29 joint actions.

Verification so far: 26 focused tests pass, including pre-auto-reset reward
timing, goal preservation, action dimensions, frozen gradients and unchanged
legacy configuration. Actual RTX3060 two-update smoke
`artifacts/p10-safety-data/command-ppo-yptz5vcm` completed with finite PPO losses,
strict checkpoint reload and unchanged frozen actor. The 100-update seed0 pilot
`command-ppo-2g4o34u2` finished 7200 physical training transitions and saved the
fixed final iteration99, but evaluation hit an unsupported `stochastic` argument.
The installed RSL interface defaults to deterministic output; the call now uses
that interface. `--evaluate-checkpoint` strictly reloads the original final
checkpoint and resumes evaluation in a separate directory, without fitting or
iteration selection. Original failure status and source snapshots are retained.
The task-local dynamic attribute now has an explicit lint-safe type-checking
access. The documentation build passes with one existing warning.

Recovered final-checkpoint matrix `command-ppo-6evte6xh` completed all eight
rollouts with zero execution errors. Independent raw-trace/source/checkpoint
review passes. **Joint acceptance is false**: left_open contacts at step492;
all four vx issued MAEs exceed 0.10m/s (0.159/0.165/0.159/0.247), free alpha is
0.536 and displacement retention is 26.09%. This short pilot does not replace
the existing Student baseline and does not establish convergence or transfer.
Further upper-policy learning and train-side diagnostics remain open, with
unchanged original acceptance criteria. No post-result reward/threshold fitting,
checkpoint reselection or bottom-policy optimization was performed. See
`validation/depth-vision-command-pilot-2026-11-30.md` for failure provenance and
the limits of the actual recorded coverage.

Next train-side diagnostic (2026-11-30): hold the saved final policy fixed and
compare deterministic and original stochastic actions on train-only poses/seed0.
Record actual rewards, issued/measured velocities and termination exposure, with
local zero-camera/history-reversal probes on the same visible observations.
These input interventions are sensitivity diagnostics, not visual-benefit or
counterfactual safety evidence. Use no validation/test data to tune rewards or
thresholds. Preserve checkpoint/source identities and expose any train/eval
distribution difference before deciding the next training budget.

Predeclared continuation budget: a fresh seed0 run with eight worlds, 300 PPO
updates (57600 physical transitions), same rewards/model/learning rate/action
distribution and train-only spawn mixture. This changes training scale, not
controller rules. Evaluate only final iteration299 under the original eight-run
joint protocol; no best-of-validation checkpoint selection. It is not a controlled
single-factor ablation or a promise of convergence. Training completion evidence,
including frozen-state digest and actual spawn counts, is now persisted before
evaluation so an evaluation error cannot erase those records.

Completed follow-up: `command-ppo-rmcfsmyb` finished300 updates, actual train
spawn counts43/44/33, frozen executor state unchanged, finite/checkpoint/archived
source checks passed. Eight closed-loop cases completed and were independently
reviewed. All controller cases are contact-free with issued-MAE passing, but free
alpha is0.129 and displacement retention0.8258%; joint acceptance is false.
This is a mostly-stationary degenerate policy and is not promoted. More training
alone did not resolve this configuration. Next hypotheses are nominal-preserving
initialization, coherent exploration over physical response timescales and the
upper reward's separation from low-level style terms; none is claimed as an
implemented fix or uniquely proven cause. Full train-only diagnostic/phase limits
and scale results: `validation/depth-vision-command-diagnostic-2026-11-30.md`.
