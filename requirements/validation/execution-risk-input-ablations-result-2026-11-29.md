# Execution-risk input ablations: completed and verified — 2026-11-29

Completed all three fresh30-epoch fits on the existing NVIDIA GeForce RTX3060:
`artifacts/p10-safety-data/execution-risk-ablations-a4d8sw6s`.
GPU access was available outside the restricted execution sandbox; no driver or
dependency changes were made. This completes the requested single-seed input
ablation experiment and verification, not safe-velocity control acceptance.

The frozen matrix uses full/no_depth/no_candidate, the same parameter structure
and seed0 initialization, identical expanded train/frozen validation data,
30 epochs/batch32/AdamW lr3e-4/wd1e-4, original masked losses, train-only
normalization, minimum validation risk-NLL selection and diagnostic threshold0.5.
All active parameters receive31,680 optimizer updates at epoch30 (1,056 per epoch).
Encoder parameters in no_depth remain inactive by design. Sources and data
identities remain frozen; there are no failed variants or test-data reads.

## Selected-checkpoint results

Each channel has450 positive/1,608 event-free/147 unknown validation windows.
The2,205 validation frames cover12 trajectories but only3 independent initial
physics states, all in the same scene. Unknown windows remain excluded.

| Variant | Selected epoch | Mean risk NLL | Collision misses /450 | Collision false alarms /1608 | Collision Brier |
|---|---:|---:|---:|---:|---:|
| full | 4 | 0.25945 | 147 | 54 | 0.06972 |
| no_depth | 1 | 0.61692 | 450 | 0 | 0.18478 |
| no_candidate | 4 | 0.25248 | 142 | 52 | 0.06768 |

Instability misses/false alarms are148/57 (full),450/0 (no_depth),145/53
(no_candidate), with Brier0.07014/0.18533/0.06807 respectively. These are
correlated-window metrics, not independent collision probabilities. Zero false
alarms for no_depth accompanies complete collision-window miss, not safety.

Selected-model risk NLL by actual validation initial-state group:

| Reset seed | full | no_depth | no_candidate |
|---|---:|---:|---:|
| 110 | 0.06340 | 0.51467 | 0.06788 |
| 111 | 0.56118 | 0.63417 | 0.54451 |
| 112 | 0.18809 | 0.72865 | 0.17686 |

Within this recipe and single-seed validation comparison, depth improves risk
prediction against the no-depth input baseline in all3 groups. Explicit candidate
input does not improve the selected risk metrics: no_candidate has slightly lower
aggregate NLL/misses/false alarms and lower NLL in2/3 groups. This does not prove
candidate commands are irrelevant or that a full model ignores them; the comparison
measures predictive utility under this data distribution, not functional invariance
of the full model or causal command effects. No significance claim is made.

The freshly trained full reference is close to the prior expanded-model result
(NLL0.259453 versus0.259512, same147 collision misses/54 false alarms) but is not
bit-identical. The comparison uses the fresh reference throughout and does not
claim bitwise GPU-training reproducibility.

## Tracking-error prediction and last checkpoints

Selected vx tracking-MAE prediction absolute error, m/s:

| Predicted quantity | full | no_depth | no_candidate |
|---|---:|---:|---:|
| Candidate-command future tracking MAE | 0.05083 | 0.07650 | 0.05825 |
| Nominal-command future tracking MAE | 0.04200 | 0.04880 | 0.04314 |

Candidate input does improve this tracking-error prediction measure versus its
removal, despite no selected risk-metric benefit. The remaining axes are retained
in JSON; these measures do not represent improved robot tracking behavior.

Last epoch30 risk NLL is0.53432/1.25569/0.48374 for full/no_depth/no_candidate,
with collision misses83/450/116 and false alarms70/0/41. All three worsen NLL
relative to their selected checkpoints. Keep the fixed NLL selections; do not
switch to final checkpoints for fewer threshold misses or fit new thresholds.

Selected full and no_candidate have some positive-window collision alert on all9
eventful validation trajectories; selected no_depth has none. Alerts can be sparse
and this is offline observation along original candidate rollouts, not demonstrated
stopping time, persistence, intervention success or safe candidate ranking.

## Verification and artifacts

The runner completed fresh read-only raw audits including matched initial
physics/visible inputs, exact reference-validation byte identities, split
isolation and target/censoring reconstruction. It strictly reloads selected
checkpoints and compares exact actual validation records/targets across all runs.
`comparison.json` and `comparison.csv` contain the selected results.

`independent-matrix-review.py` additionally verifies all six selected/last
checkpoints and saved prediction sets, source archives/current identities,
common Torch version/recipe, epoch selection and optimizer update counts.
It recomputes train-derived normalization and confirms exact normalization equality
across variants. Float64 softplus-based NLL, sigmoid Brier and threshold confusion
counts are recomputed globally and per trajectory, along with tracking errors.
The review generates `independent-matrix-review.json` and `ablation-review.png`.
It does not fit another model or perform new model forward inference.

Best weight SHA256 values:

- full: `aa1895e0333b617ad1d5593a58b72ae13fcd9fd5c6fa52525ac0135f02009599`
- no_depth: `75230ac647961c7cf5a599b9ee0df328b143e0bfd3588b976377ad486bce50e2`
- no_candidate: `7c2d540c8a7b7e393cdd7df2d1fc60b64b98a369cf9ce4209a07a38331fea73f`

All six checkpoint/prediction hashes are retained in the independent JSON.
Frozen matrix plan SHA256:
`b389a299b2958152245afc57ee301dc89fa7f52a2a9b07201925000de9dd563b`.
Logs: `/tmp/depth-vision-ablations-formal.log` and
`/tmp/depth-vision-ablations-independent-review.log`.
Review-script ruff and `git diff --check` pass. No runtime/trainer changes were
needed during formal execution; the preparation's38 passing tests and make check
remain applicable. Verification here is the actual GPU matrix plus real-data,
checkpoint and saved-prediction audits, rather than repeated synthetic fitting.

## Mainline decision and remaining work

Mark the single-seed ablation experiment complete. Preserve all three runs,
selection rules, diagnostic threshold and existing data roles. Do not install
any checkpoint as a runtime safety gate or claim calibration, transfer or safe
velocity tracking from this comparison.

The next learning/data question is conditional command ranking: existing matched
initial1s horizons contain no safe/hazard candidate contrast, while later state
trajectories diverge and proprioception can correlate with the already executed
command. This plausibly contributes to weak additional candidate-input benefit,
but is not an isolated causal diagnosis. Prepare a generic same-state branched
execution protocol with actual outcomes for multiple candidate commands near
hazards; retain identical state/history/RNG at each branch and preserve data-role
isolation. Do not reuse later divergent labels as counterfactual truth or introduce
scene-specific direction/speed rules. That protocol is future work, not part of
this completed experiment. Low-speed locomotion optimization remains deferred.
