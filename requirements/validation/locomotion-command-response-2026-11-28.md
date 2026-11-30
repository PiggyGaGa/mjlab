# Frozen locomotion command response: GPU review

Reviewed user-run `artifacts/p10-safety-data/command-response-mv2elmEG/`.
All 24 reports completed at horizon: 18 constant-command episodes of 4 s and
six moving/target/zero episodes of 7 s. Independent review covers 5,700 control
steps and 36 phase windows. No recorded robot-obstacle contact, termination or
nonfinite measured state. Minimum reported root height across episodes: 0.7482 m.
This is successful execution of the diagnostic, not joint safety acceptance.

## Protocol and independent checks

Both frozen actors use one world, free apartment scenario, seed 42, fixed reset,
control dt 0.02 s, full Gaussian asset without a point budget, 64x48 depth,
seven-frame robust camera history and CUDA. No gate, compensation, binary stop,
runtime threshold or new training. Actor-only input uses command slots [96:99].
Catalog command metadata stays at 0.5; the actor receives the explicit profile.

The review independently recomputes every final-one-second mean, temporal
standard deviation and component-wise MAE from the raw trace and compares all
36 windows with summary.csv. All steps receive the specified nominal/executed
command within float32 representation error, with alpha=1 and no intervention.
Every phase and final window is fully observed; none is censored. All 24 reports
share identical recorded build identity, scene hashes, camera and reset settings.
Checkpoint, scene and archived evaluator/response source hashes match local files.

User actor: `g1_velocity/2026-10-24_16-15-47/model_29999.pt`, SHA256
`8ebe3be70a4078e24d07b13bde8be567e7096fd45335c263b8d269b82ac9a5ff`.
Blind reference: `g1_3dgs_safe_velocity_blind/2026-11-12_22-38-51_blind_conservative_seed42_100/model_99.pt`,
SHA256 `cc2a17909d774af9071633b3d27a2d099a4bd9c1419b611fbbbf31a29d80f417`.
Installed build tree hashes: MuJoCo
`d87ce2bc7067b970d9c1d3d442a1dfbb5f0fc118d00ced598de488db9391a566`;
MuJoCo-Warp
`f635c513b1c0da16928ea4b50f88fa4f9b70e243d4069f0f69f716703e11bfe1`.
The latter records installed revision 8ffab7a; this audit does not change packages.

## Constant command from reset

Body-frame forward speeds in m/s, mean over the final 1 s of each 4 s episode:

| Requested vx | User actor actual vx | Blind reference actual vx |
| --- | --- | --- |
| 0 | 0.0001 | 0.0001 |
| 0.05 | 0.0004 | 0.0002 |
| 0.10 | 0.0005 | 0.0004 |
| 0.15 | 0.0002 | 0.0003 |
| 0.20 | 0.0002 | 0.0001 |
| 0.25 | 0.0014 | 0.0008 |
| 0.30 | 0.2077 | 0.1759 |
| 0.40 | 0.3551 | 0.3492 |
| 0.50 | 0.4602 | 0.4559 |

Both actors fail to sustain the tested low nonzero commands. The 0.3 response
also undertracks. These discrete samples do not establish a universal threshold,
a continuous response law or a valid inverse command mapping.

## Moving to slow command to zero

Each episode receives vx=0.5 for 2 s, target vx for 3 s, then zero for 2 s.
Values below are phase-final-one-second means, not complete transient behavior:

| Target vx | User moving / target / zero vx | Blind moving / target / zero vx |
| --- | --- | --- |
| 0.10 | 0.4563 / 0.0021 / 0.0008 | 0.4588 / -0.0002 / 0.0004 |
| 0.20 | 0.4563 / 0.0011 / 0.0049 | 0.4588 / 0.0013 / 0.0072 |
| 0.30 | 0.4563 / 0.1809 / 0.0051 | 0.4588 / 0.1892 / 0.0066 |

The mismatch persists after the robot is already walking. The user actor's
target-window vx MAE is 0.1989 for requested 0.2 and 0.1191 for requested 0.3.
This reproduces the CPU diagnostic with actual GPU scene/camera execution.

Zero command is not instantaneous stopping: after the 0.3 phase the user actor
has transient vx down to -0.1382 m/s and integrates 0.1276 m planar travel during
the 2 s zero phase. Blind reference reaches -0.1341 m/s and 0.1302 m travel.
These are body-frame transient extrema and integrated planar travel, not forward
stopping distances or a collision-free stopping guarantee. Preserve transition
samples when defining execution-outcome supervision and safety metrics.

## Decision and remaining scope

The no-gate response mismatch explains why near-zero measured motion during
earlier Student episodes cannot by itself count as a correct learned stop.
It does not prove the gate caused every tracking error, nor establish that all
velocity policies have this response. Historical training terrain/dynamics and
the current scene may differ despite the checked observation/action interface.

Close the frozen-actor response diagnostic. Safe velocity tracking remains open.
Next mainline is a transferable learning design using command, robot state and
temporal perception with supervision/evaluation from actual execution outcomes.
First establish the locomotion baseline's required command coverage, including
slow speeds, sign/direction changes and moving-state transitions; isolate training
terrain versus scene transfer before choosing locomotion fine-tuning or a learned
correction. Broader directions, reset states, seeds and held-out scenes remain
unverified. Do not fit a hand-tuned cutoff or inverse response from these 24 cases.
No new training, test inference or runtime integration was started by this review.

Artifacts in the run directory:

- `independent-review.json`: per-report hashes and checks described above.
- `command-response-review.png`: constant response and all braking trajectories.
- `summary.csv` / original JSON and logs: preserved user results.

The graph's error bars show temporal variability in a single episode, not
confidence intervals across independent repetitions or proof of steady state.
This task changes validation records only; no runtime or shared-core code changed.
