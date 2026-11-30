# Expanded safety-data collection review

Run: `artifacts/p10-safety-data/expanded-data-Xq55LhYA/`.
Decision: collection protocol and declared train/validation data checks pass.
The new single-pillar case expands training coverage, but collection seeds mainly
vary camera corruption, not independent motion trajectories. Suitable for a
bounded offline coverage comparison; insufficient for generalization or safety
acceptance. No training, held-out test prediction or runtime gate change performed.

| Scenario / role | Seeds | Frames | Stop positives | Stop negatives |
| --- | --- | --- | --- | --- |
| free / train | 0,1,2 | 384 | 0 | 384 |
| left_open / train | 0,1,2 | 396 | 105 | 291 |
| both_open / train | 0,1,2 | 453 | 33 | 420 |
| New training total | | 1233 | 138 | 1095 |
| Original right_open / validation | 42 | 129 | 32 | 97 |

Each free collection has128 frames and reaches the requested cap without a
termination. Each left_open collection ends at132 actions/frames with35 stop
positives; each both_open ends at151 with11 positives. All six obstacle runs
terminate on nonfoot_ground_contact, with no fell_over, pelvis_too_low or time_out
flags. These are nominal-command approaches for supervised labels, not safe
rollouts or evidence that a learned controller prevents contact.

All nine new manifests have auto_reset=false, stop_on_first_termination=true,
stop_sample_target=null, one initial reset row and no subsequent reset frames.
Chunk termination flags are zero; final causes are retained separately in
terminal_transition. Action and sampled-batch counts match in these runs.
The first-termination boundary works as intended; terminal observations are not
included as new pre-action samples.

All ten audited datasets (nine train plus fixed validation) declare isolated
3DGS/visible-mesh inputs, camera groups[1,2], teacher direct collision rays
groups[1,3] and no collision-only camera content. Audit issues are empty; finite
inputs, binary stop labels, label ranges and expected camera shape[7,2,48,64]
pass. This review independently reloaded every referenced chunk on CPU and
matched all manifest/chunk hashes to audit.json. No identical serialized chunks
cross the train/validation boundary; hashes cannot exclude shared frame content.
Declarations do not prove historical pixels or closed-loop safety.

`coverage_ready_for_baseline_training=false` checks class presence across all
three splits. Test coverage is zero because the launcher intentionally excludes
dead_end. Train and validation both contain positive/negative labels and all
their datasets are mainline candidates. This flag is not a corruption/isolation
failure, nor a reason to expose test predictions for model selection. Original
right_open validation remains unchanged; dead_end is still held out.

Seed similarity was checked by concatenating chunks in manifest order and
comparing seed0 with seeds1/2 within each scene. The maximum teacher-label
absolute difference across these comparisons is1.371e-6; measured body-velocity
maximum difference is8.464e-6. Episode steps, stop decisions, executed nominal
commands and reset/termination sequences agree. Camera depth/validity tensors
differ, with aggregate mean absolute differences0.04208--0.07169 across the
six comparisons. Collection enables camera corruption while startup dynamics
randomization is off. Thus three seeds supply observation variants of nearly
the same approach, not three independent motion/layout examples. For comparison,
one seed per scenario contains411 frames and46 stop positives; the reported
1233/138 count must not be described as independent examples.

The next bounded comparison may keep the existing Student-v2 architecture,
thirty-epoch schedule, seed0, batch32, optimizer and stop threshold fixed while
changing only the training dataset list to these nine directories. Train-derived
positive weighting will then be1095/138 (about7.9348), following the existing
trainer rather than a validation-tuned hyperparameter. Evaluate on original
right_open; report misses and false stops as well as alpha error. Do not claim
improvement before fitting and evaluation. Additional trajectory coverage will
require actual start/approach or dynamics variation, not merely more seeds with
the current deterministic motion configuration. No automatic retraining was run.

SHA256 provenance:

- audit.json: `fc84f1a89ddf3effbf2025f43b904b2756382261191c08bf10904b9cc123b278`
- Collector source, matching all nine manifests and current source:
  `d73eda0877dcabb3a1281745db4885b2a5cd5ae5c2e6b7cc5efa0f6b98076550`
- Frozen actor, matching all ten audited manifests:
  `cc2a17909d774af9071633b3d27a2d099a4bd9c1419b611fbbbf31a29d80f417`

Only requirements/evidence were changed in this review. CPU tensor loads,
hash/boundary checks and seed comparisons completed; git diff --check passed.
No new GPU workload or test-suite pass is claimed.
