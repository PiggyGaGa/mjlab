# First execution-risk/tracking baseline: GPU result review

User completed `artifacts/p10-safety-data/execution-risk-baseline-7r4oaq3b/`:
30 epochs, status=complete, with the frozen recipe and matched-outcomes-8paxog2s
bundle. This closes the first offline fit experiment. Risk generalization is not
accepted for runtime control or the safe-velocity goal. No extra fit, threshold
change, closed-loop integration or held-out test access occurred in this review.

## Checkpoint selection and validation

The minimum validation masked risk NLL is at epoch1, as specified before fitting;
best.pt correctly retains it. last.pt is epoch30. Do not switch selection to a
different epoch because it happens to have fewer threshold misses.

| Validation metric | Train-constant reference | Best epoch1 | Last epoch30 |
| --- | --- | --- | --- |
| Mean risk NLL, two channels | 0.90343 | 0.72935 | 2.66623 |
| Collision Brier | 0.21148 | 0.16018 | 0.18157 |
| Instability Brier | 0.21148 | 0.16271 | 0.18169 |
| Collision positive-window misses | 450/450 | 399/450 | 385/450 |
| Instability positive-window misses | 450/450 | 402/450 | 385/450 |
| False alarms per channel | 0/1608 | 0/1608 | 0/1608 |

Unknown147 windows per channel remain excluded. A miss is a false-negative
window at the preregistered diagnostic score threshold0.5, not an independent
collision. Best collision/instability miss fractions are 88.67%/89.33%; last is
85.56% for both. Lower aggregate best NLL/Brier than the constant predictor does
not establish adequate hazard detection, calibration or an intervention policy.
Zero false alarms with these miss rates is not a safety result.

Training's online epoch NLL drops from0.07186 to about0.00011, while validation
NLL becomes much worse than the initial selected epoch. These online train metrics
are gathered while weights update, not a separate final-model train evaluation.
Together the reported curves show a substantial train/validation generalization
gap; adding epochs alone is not supported by this run.

## Tracking-error prediction and timing diagnostics

Absolute error of the predicted vx tracking MAE, over1,617 complete validation
windows, in m/s:

| Predicted quantity | Constant | Best | Last |
| --- | --- | --- | --- |
| Candidate-command vx error | 0.06658 | 0.08534 | 0.02779 |
| Desired-command vx error | 0.14082 | 0.05732 | 0.02137 |

Last improves both error predictors relative to the constant reference. Best
improves desired-command error prediction but worsens candidate-command error.
These measure a regression model's accuracy, not improved robot tracking: no
locomotion weights or executed commands changed during offline fitting. All
vy/wz metrics remain in the saved validation reports and independent review.

On nine eventful validation trajectories, best's collision score never reaches
0.5 within the true one-second event window in four trajectories; last has three
such trajectories. Both only flag reset110/candidate2 on the last pre-action
sample, 0.02 s before its recorded contact transition. Other first-alert lead
times and missing alerts are saved per episode. This diagnostic is not a stopping
distance, persistent-alarm test or proof that any alert could have prevented
contact; there is no active runtime gate in these trajectories.

## Integrity verification

The review loads best/last strictly on CPU with weights_only=True and recomputes
train-only normalization from the 8,785 supervised input vectors. It verifies
recorded plan/audit/source identities, dataset records/sample hashes, the original
actor identity and unchanged collection copies. The fresh read-only bundle audit
matches training preflight. Archived validation targets and record order match
the underlying dataset exactly; there is no new model forward pass in this review.

Saved prediction metrics are independently recomputed from logits with float64
softplus-minus-label-times-logit NLL, sigmoid Brier, fixed-threshold confusion
counts and masked tracking errors, both globally and for each validation episode.
Train-derived constant priors/means are also recomputed. Saved JSON, prediction
payloads, checkpoint validation metadata and history agree.

Best checkpoint SHA256:
`f3f4e295d6c3b2d9a23200103b99c9701751ef0430bb5bee95279ff88828cbc1`.
Last checkpoint SHA256:
`1da602eac1936efd6776407e585d2760a5f942b925ea29a79b034ad6ed6597cd`.
Best/last validation-prediction SHA256:
`f02d11d2433f50f89583f72b9c2dfa676cc5cb88c3e54708d8067db6cbb654c0` /
`63561e0f1f3fb9fab8840bed24f067a85051194b80697a76db706014b8d21da8`.

## Mainline decision

Freeze this completed baseline, recipe, selection rule and validation/test roles.
Do not install either risk checkpoint as a controller or tune a threshold on the
observed validation failures. The tracking head contains useful prediction signal,
but does not compensate for inadequate risk detection.

Next data priority is broader independent train starts and actual hazardous
approaches with continuous command coverage, while preserving the held-out
validation and test. The current train set has only three hazardous episodes in
two scenario/reset groups; validation has nine and a much higher hazard rate.
This is a coverage limitation and a plausible contributor, not proof of the only
cause: class distribution, visual/state support and multitask optimization have
not been isolated experimentally. Do not replace independent event coverage with
more copies of overlapping frames, camera noise or longer fitting.

Low-speed/multi-axis locomotion improvement stays deferred. No scene/direction
transfer or whole-task safe-velocity acceptance follows from this experiment.
Artifacts added alongside preserved originals: independent-review.py,
independent-review.json and training-review.png. Validation-only audit and
git diff --check are the checks for this documentation/artifact review; runtime
code is unchanged.
