# Isolated safety-gate data pilot audit

Run: `artifacts/p10-safety-data/isolated-pilot-jOP8lqfN/`.
Status: data pilot audited; suitable for a small offline pipeline baseline, not
evidence of a safe trained/deployed controller. No training has run.

Audit report SHA256:
`963bfa07422fae3677762c5d6c4a38edc4087d94876393b940b1f8da8ee41788`.
All four manifest/chunk hashes were rechecked. Strict dataset loads pass for the
catalog splits; labels/counts match. Frozen actor checkpoint still matches
`cc2a17909d774af9071633b3d27a2d099a4bd9c1419b611fbbbf31a29d80f417`.

| Dataset | Role | Samples | Stop positive | Stop negative |
| --- | --- | --- | --- | --- |
| free | train | 128 | 0 | 128 |
| both_open | train | 450 | 32 | 418 |
| right_open | validation | 129 | 32 | 97 |
| dead_end | test | 264 | 32 | 232 |

Combined train: 578 frames, 32 positive / 546 negative labels. Camera shape is
[7,2,48,64] float16. Features/commands/labels are finite, targets in [0,1] and stop
binary. All declare 3DGS/visible-mesh camera groups [1,2], no collision-only camera
input and separate direct collision-ray supervision in [1,3]. This matches the
collector's default code path; metadata/hashes are not independent pixel proofs.
No identical serialized chunk occurs across splits; temporal/episode independence
is not established. Catalog splits share a map.

Nominal-command collection used one environment, seed42 and no dynamics
randomization. Both_open recorded two nonfoot_ground_contact terminations and
dead_end one; free/right_open none. No fell_over/pelvis_too_low flag was recorded.
All stored base heights span about 0.7535--0.7800 m. This sampling deliberately
approaches obstacles; it is not a safety-controlled demonstration.

Raw sequences were inspected:

- both_open reset rows 0,151,302; fragments have 11,11,10 stop positives.
  Termination flags occur on reset rows 151,302, with episode_step already zero.
- dead_end reset rows 0,138; fragments have 22,10 positives. The termination flag
  occurs on reset row138, with episode_step zero.
- right_open has one fragment with stop-positive rows97--128; free has no positives.

Reset rows contain reset observations while termination flags refer to the prior
episode; do not treat their labels as terminal-state labels. Same-seed resets
repeat similar approaches, so 32 positives are not 32 independent events.
Both_open changes from alpha about0.084/stop-positive at row148 to alpha1 at149
as front-ray clearance changes. This is a recorded teacher target, not permission
to silently relabel it or infer a safe command; its cause is not established here.

Next fixed offline pilot: existing Student v2, seed0, thirty epochs, batch32 and
default optimizer/loss. Only free/both_open train and right_open validation enter
fitting/model selection. Dead_end is not passed to training and no test performance
is used to tune the run. Positive-class weight is derived from train only:
546/32 = 17.0625. This validates the learning pipeline, not a final method.
Archive poor results as well as improvements; independent episodes/seeds and
closed-loop integration/evaluation remain future work.

```bash
bash artifacts/p10-safety-data/run-pilot-baseline.sh
```

The launcher re-audits only train/validation inputs and both classes, then writes
to a fresh run's model/ directory. Logs stay outside model/ to satisfy the
trainer's nonempty-output guard. Legacy datasets/checkpoints, the frozen actor,
rules, scenes and shared runtime are unchanged. No GPU training was run by the
assistant, and no Student is deployed from this audit.

Launcher validation: shell syntax and stubbed command orchestration passed. The
actual train/validation-only data audit and the launcher's exact preflight Python
guard were executed on CPU and passed, without fitting a model. The three-input
audit naturally reports zero test coverage because the test dataset is excluded;
the preflight checks train/validation classes only. No source/runtime change in
this stage required a new GPU test. `git diff --check` passed.
