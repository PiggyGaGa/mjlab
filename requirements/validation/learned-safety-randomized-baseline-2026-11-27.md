# Randomized-data Student baseline review

Run: `artifacts/p10-safety-data/randomized-baseline-RJQKfb2U/model`.
Decision:30epochs completed. Offline agreement improves substantially at the
final snapshot, but the selected best trades fewer misses for excessive braking.
No checkpoint is accepted for runtime safety/velocity-tracking control from this
review. Preserve the original selection rule, threshold and held-out test.

Configuration matches the planned randomized-data comparison:Student-v2,
history7, seed0, batch32, learning rate3e-4, weight decay1e-4, unsafe-alpha weight4,
strict declared visual isolation. Twelve randomized train datasets contain1745
frames/124 stop labels; original right_open validation129/32; test list empty.
The train-derived positive weight is1621/124=13.07258. Dataset size, optimizer
updates per epoch and derived class weight differ from earlier pilots, so this
is a data-bundle comparison, not a pure causal estimate of randomization alone.

All thirty metric entries are present. best.pt is epoch4, matching minimum
validation loss0.964289; last.pt is epoch30. CPU checkpoint reloads strictly,
dataset lists match config, and every source manifest/chunk still matches the
saved pretrain audit. No original data, checkpoint or threshold was modified;
no held-out test frame/prediction was used.

GPU history metrics on the same validation sequence:

| Run / snapshot | Epoch | Missed labels /32 | False stops /97 | Alpha MAE |
| --- | --- | --- | --- | --- |
| Expanded-data best | 1 | 8 | 2 | 0.311884 |
| Randomized-data best | 4 | 0 | 20 | 0.293283 |
| Expanded-data last | 30 | 17 | 0 | 0.191330 |
| Randomized-data last | 30 | 5 | 0 | 0.057617 |

The initial pilot best/last both missed32/32. The randomized best now misses no
positive labels, but incorrectly stops20/97 negative frames (20.62%). It should
not be described as a successful controller solely on zero missed labels.
Randomized last misses5/32 (15.625%), with no false stops and about70% lower
alpha MAE than the previous last. Across the30 logged epochs none simultaneously
has zero false stops and zero misses. Keep last as a predefined final-snapshot
diagnostic, not a replacement selected post hoc to look better on another metric.
Weighted loss values between runs are not directly comparable because class
weighting changed.

Read-only CPU inference confirms validation confusion counts:

- best.pt:0 misses,20 false stops at stored rows77--96; alpha MAE0.293282,
 17/129 alpha overestimates above teacher+0.05. Train-side post-checkpoint
 evaluation has0/124 misses but236/1621 false stops, alpha MAE0.49823.
 On the four train free clips, mean predicted alpha is only0.3303--0.4755
 versus teacher1, so zero stop-class false positives on free does not imply
 acceptable nominal velocity tracking.
- last.pt:5 misses at97,98,99,100,106; no false stops; alpha MAE0.057622,
 48/129 alpha overestimates above teacher+0.05. Train-side post-checkpoint
 metrics have0/124 misses,0/1621 false stops and alpha MAE0.03699. Free mean
 alpha0.9575--0.9893 is much closer to teacher1, but these are training-side
 observations, not an independent free-space acceptance test.

Transition audit of last.pt distinguishes two residual errors. Teacher stop
labels begin at97; predicted alpha remains0.2030,0.1711,0.1448,0.1319 through
100, and first crosses the stop-class threshold at101. At106 it rises to0.12265
while teacher alpha is0.01808, then drops below threshold again at107. This is
four consecutive late classifications plus a later one-frame reopening on this
stored sequence. It is not a measured physical stopping delay:all predictions
are offline on nominal-command samples, and stop-label threshold0.1 is distinct
from an exactly zero command or the frozen actor's physical low-speed behavior.
Do not infer sensor occlusion/noise or temporal architecture as the unique cause
without further evidence, and do not hide the spike by adjusting the threshold.

The validation-alpha plot was visually inspected. Best broadly attenuates the
command even at the start of the approach; last follows the target much more
closely but retains transition deviations. Adjacent frame counts on a single
shared-map validation approach are correlated, not independent safety trials.
No closed-loop contact/fall/tracking or unseen-map result is established.

Diagnostics reuse `artifacts/p10-safety-data/inspect-expanded-baseline.py` with
`--run artifacts/p10-safety-data/randomized-baseline-RJQKfb2U`. Its original default
still reviews the expanded-data run. Output under randomized run/cpu-review:
prediction-audit.json, validation-alpha.png and validation-transition.csv.
Next work should examine/train stopping transitions on independent training
approaches and improve the protocol's joint safety/tracking selection criteria
before a future fit, while retaining this frozen comparison. Do not merely add
epochs, pick another logged epoch retrospectively or tune on held-out test.

SHA256:

- config.json: `e218b0c4edfcf89ee0caaf0d4386b5ff625950f7430f7061b90d5f68b999ab6d`
- metrics.json: `0ddfb8fd8cc58821fb00a96af1dff28262f182d0917a0ad0fd9950c706a1ba9f`
- best.pt: `127ff717345acf97d8655c925dbe43f434a54372f4ce354b4b66ccede83f3b64`
- last.pt: `4f106ac9c72acbd422bcb8d79433587160ed7d0c732899631bc077db9d7f1420`
- cpu-review/prediction-audit.json:
  `b68bb4557f9425f35068dc6991054e0ff3b1863ecbfb4c57422be795c1500574`

Only diagnostics/requirements changed in this review. CPU inference, provenance,
selection checks, diagnostic Ruff checks and git diff --check passed. No new GPU
workload or full-suite pass is claimed.
