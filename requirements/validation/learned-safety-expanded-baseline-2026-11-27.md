# Expanded-data Student baseline review

Run: `artifacts/p10-safety-data/expanded-baseline-1TMDiYmO/model`.
Decision: thirty-epoch offline fitting completed; validation stopping improves
relative to the initial pilot but still fails. Do not integrate either checkpoint
into the safety-control loop. Preserve best/last and the fixed stopping threshold.

Configuration matches the planned comparison: Student-v2, history7, seed0,
batch32, learning rate3e-4, weight decay1e-4, unsafe-alpha weight4 and strict visual
isolation. Train uses the nine reviewed directories (1233 frames,138 positives),
validation uses original right_open (129 frames,32 positives), test list is empty.
Positive weighting follows the original train-derived recipe:1095/138=7.93478
instead of the previous17.0625. Different data size also changes optimizer steps
per epoch; this is a data-bundle comparison, not a pure layout/seed ablation.
Raw weighted loss values across runs are not directly comparable as the positive
weight changed.

All thirty metric entries are present. best.pt is epoch1, matching the minimum
validation loss2.37976; last.pt is epoch30. Config and checkpoint dataset lists
match. Read-only CPU loading verifies every input manifest/chunk against the
saved pretrain audit and strictly loads both model states. No test predictions,
threshold tuning, retraining or model overwrite occurred during review.

GPU validation metrics from the training histories:

| Run / checkpoint | Epoch | Missed stops /32 | False stops /97 | Alpha MAE |
| --- | --- | --- | --- | --- |
| Initial pilot best | 1 | 32 | 0 | 0.313065 |
| Expanded best | 1 | 8 | 2 | 0.311884 |
| Initial pilot last | 30 | 32 | 0 | 0.192523 |
| Expanded last | 30 | 17 | 0 | 0.191330 |

The selected expanded checkpoint reduces misses from100% to25%, with2.06% false
stops; it still misses eight required stops. The final checkpoint misses53.125%.
Do not replace the predefined best selection with another epoch after inspecting
miss counts. Adjacent frames from one fixed validation approach are correlated;
these counts are not independent trial success rates or safety probabilities.

CPU prediction review corroborates both validation confusion counts:

- best.pt:8 misses at stored rows105--112; false stops at85 and93; alpha MAE
  0.311897 and25/129 alpha overestimates greater than teacher+0.05.
  Alpha on positive frames ranges0.05690--0.19600.
- last.pt:17 misses, zero false stops; alpha MAE0.191256 and81/129 alpha
  overestimates greater than teacher+0.05. Positive-frame alpha spans
  0.02007--0.77083, including substantial reopening during a required stop.
- Post-checkpoint CPU train evaluation:best misses32/138, false stops30/1095,
  alpha MAE0.46986. On the free runs its alpha MAE is0.7118--0.7131, indicating
  strong unnecessary command attenuation even though stop-class false positives
  are zero there. Its improved validation stop classification does not establish
  useful velocity tracking.
- last fits train with0/138 misses,0/1095 false stops and alpha MAE0.02227,
  while retaining the validation gap. In-training train metrics average changing
  weights across the epoch and need not equal this post-checkpoint evaluation.

Small CPU/GPU regression-metric differences are retained, not asserted to be
bitwise equal; classification counts agree. The plot shows that best.pt predicts
an almost flat low alpha for much of the approach, while last.pt more accurately
fits training but has large validation fluctuations. More epochs alone are not
supported by this experiment. The result supports partial improvement from the
expanded bundle, not reliable generalization or causal attribution to left_open.

Diagnostics:

- Script: `artifacts/p10-safety-data/inspect-expanded-baseline.py`.
- Outputs under `expanded-baseline-1TMDiYmO/cpu-review/`:
  `prediction-audit.json` and `validation-alpha.png` (visually inspected).
- Next work: add genuine training approach variation (initial position/heading
  or controlled motion variation) and audit resulting trajectories/labels.
  Current seeds mainly vary camera corruption, so merely adding seeds does not
  fix coverage. Keep original validation/test roles, frozen locomotion and closed
  P7 rules unchanged; no safety/velocity-tracking acceptance has been reached.

SHA256:

- config.json: `9178497a8c97da3f6094c57ae4ed9091bed071cb499a09ac79ae9f0f8e6163d4`
- metrics.json: `f29e209aa6473c64f3a1461c474a3068632307c7c1de6902e6e5ff6a4ae358e5`
- best.pt: `250970b958049c1a33fc8d3c4515bdecc0fc745edf57575c6551d654feb1b6dd`
- last.pt: `5954c6a9959e96bbcbfca15c8ae1623a43cbe4a75e8dcf54690fa26fc884f290`
- cpu-review/prediction-audit.json:
  `4acf4ed40454f4dd4011d90267addef138874ac02fe51ec66411d996d5f43f29`

Review changes only diagnostics and requirements. CPU inference, source hash
checks, checkpoint/history consistency, diagnostic Ruff checks and git diff
--check pass. No new GPU workload or full-suite pass is claimed.
