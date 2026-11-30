# Recent-frame dropout ablation result

Run: `artifacts/p10-safety-data/recent-dropout-baseline-1kSKB5Oh/model`.
Scope: archive the user-completed optional ablation. The mainline remains the
transferable risk/velocity-policy design requested by the user; do not launch
further validation-frame-specific training from this result.

Thirty epochs completed; best.pt is epoch12, matching minimum validation loss
0.449746; last.pt is epoch30. Configuration matches the randomized-data control
except the explicit training_augmentation setting:recent-frame dropout0.1,
maximum suffix2. Model-v2/history7, dataset lists, sample counts, seed0,batch32,
optimizer/loss and class weight13.07258 are unchanged. Test list is empty.
Additional augmentation consumes RNG and can alter batch order; a single-seed
comparison is not a definitive causal/generalization estimate.

GPU history metrics on original right_open validation:

| Snapshot | Epoch | Missed labels /32 | False stops /97 | Alpha MAE |
| --- | --- | --- | --- | --- |
| Randomized control best | 4 | 0 | 20 | 0.293283 |
| Recent dropout best | 12 | 0 | 12 | 0.067602 |
| Randomized control last | 30 | 5 | 0 | 0.057617 |
| Recent dropout last | 30 | 2 | 0 | 0.040429 |

CPU strict reload confirms counts, checkpoint epochs/dataset identity and source
manifest/chunk hashes. Checkpoint training_augmentation metadata matches config.
No selected-best substitution, threshold adjustment or test inference occurred.
The selected best still has12/97 false stops (12.37%); the predefined final
snapshot misses2/32 labels (6.25%). None of the30 logged epochs simultaneously
has zero misses and zero false stops. These are correlated frames in one
shared-map sequence, not independent rollout failure probabilities.

CPU post-checkpoint observations:

- best:validation alpha MAE0.067604, no missed labels, false stops at85--96.
  Train input has0/124 misses,98/1621 false stops and alpha MAE0.11620. Free train
  clips' mean alpha0.8959--0.9345 shows less attenuation than the control best,
  but no independent free-space control acceptance has been run.
- last:validation alpha MAE0.040420, misses only97/98 and no false stops; the
  prior106 reopening is absent on this sequence. Train input has0/124 misses,
  19/1621 false stops and alpha MAE0.04048; the control last had0 train false
  stops. Free train mean alpha0.9674--0.9831. This retained training regression
  must not be hidden by the validation improvement.

Frozen last.pt training-input stress repeats the control procedure:mask the last
one/two frames with depth1/validity0 without changing labels or model weights.

| Missing suffix | Control misses /124 | Ablation misses /124 | Control false /1621 | Ablation false /1621 |
| --- | --- | --- | --- | --- |
| None | 0 | 0 | 0 | 19 |
| Latest1 | 0 | 0 | 1 | 21 |
| Latest2 | 18 | 0 | 27 | 27 |

For two missing latest frames alpha MAE falls from0.10170 to0.04438. This supports
improved robustness to the specific synthetic training-input corruption and the
observed validation trace. It does not establish general transfer to other maps,
directions, speeds or robots. Offline stop classification is distinct from zero
commands, physical stopping, stability and closed-loop tracking.

Artifacts under the new run/cpu-review:
prediction-audit.json, validation-alpha.png (visually inspected), and
frame-dropout-stress.json. Diagnostics reuse inspect-expanded-baseline.py --run;
stress is reproducible with artifacts/p10-safety-data/review-dropout-stress.py
and the run directory argument (refuses to overwrite its existing report).

Decision: retain as a completed optional augmentation ablation, with both gains
and conservative failures recorded. Do not promote a checkpoint to runtime or
automatically train further. Next mainline deliverable remains command-conditioned
risk supervision/interfaces and scene/direction transfer evaluation, including
observability/uncertainty and real executed-command outcomes. Existing front-rule
alpha imitation remains a baseline, with all historical tests/thresholds intact.

SHA256:

- config.json: `1f0b395922918c893bf1b69c03f46525f8dc580fa29291268c1392cda58c2628`
- metrics.json: `b48bba08494c642ccfa5586f0faad6116a24f30f7e34eba639ba4a67f5047d2a`
- best.pt: `65f48e9538a7101123972463c8d207d6a6cdaf1d5cc01e21f693794889006c7c`
- last.pt: `794f29dabace3ba21691f2f91aa71b9721bdcbe67c9d298a960ace312cd2fbdd`
- cpu-review/prediction-audit.json:
  `3a9693f1f568ee8e31dcda9a1bcf16cceb52296116645271d0523c67e4ee99de`
- cpu-review/frame-dropout-stress.json:
  `f7b1a5715aabac975e1e462c71ce0ed78b6ca291e8f6c2f5fbb2843d3fc00beb`

Review changed diagnostics/requirements only. CPU inference, input provenance,
history/selection checks, diagnostic Ruff checks and git diff --check passed.
No new GPU workload or test-suite pass is claimed.
