# GPU support and directional response comparison

Reviewed user results in
`artifacts/p10-safety-data/support-comparison-XpeJlaKO/`.
All 18 episodes complete at horizon, with 22 fully observed phase windows and
3,900 control steps. No recorded obstacle contacts, termination flags or nonfinite
trace states. Minimum root height across runs: 0.7521 m. These are completed
diagnostics, not safety or full command-following acceptance.

## Independent review

`independent-review.py` checks each expected profile, every injected three-axis
command, finite actual motion/position, intervention/contact flags, time exposure
and final windows. It independently recomputes full-run component MAE and all
22 final-one-second command/actual means, temporal standard deviations and MAEs.
No censored final windows are imputed as successful tracking.

All runs use user model_29999, SHA256
`8ebe3be70a4078e24d07b13bde8be567e7096fd45335c263b8d269b82ac9a5ff`,
CUDA, seed 42, one world, fixed free-scenario pose and no auto reset or gate.
Actor slots [96:99] receive the requested command, with only actor input supplied
to the frozen controller. Recorded build identity, camera, original scene hashes,
reset pose and initial root position match across the matrix. Full Gaussian asset
and 64x48 seven-frame camera protocol remain active. Checkpoint, scene files and
archived evaluator/response script hashes match local files.

Installed MuJoCo tree SHA256:
`d87ce2bc7067b970d9c1d3d442a1dfbb5f0fc118d00ced598de488db9391a566`;
MuJoCo-Warp:
`f635c513b1c0da16928ea4b50f88fa4f9b70e243d4069f0f69f716703e11bfe1`.
These match the prior command-response matrix's recorded builds. This task does
not upgrade packages or reconstruct the historical training software environment.

Support records verify the original box is unchanged in scene mode. Plane mode
changes only recorded ground type, size and position to preserve the z=0 top
surface; friction, solver contact parameters, collision masks, condim and
orientation match. Compiled obstacle/contact invariants were already tested in
the preparation task. The plane retains scene obstacles and the same reset/yaw,
so this is a geometry control, not complete historical training reproduction.

## Constant response

Measured body-frame response over the last one second of each four-second hold.
Only the requested axis is shown here; summary.csv retains all three axes.
Translation uses m/s and yaw uses rad/s.

| Requested axis/value | Original box response | Plane response |
| --- | --- | --- |
| vx +0.20 | +0.0002 | +0.0002 |
| vx +0.30 | +0.1981 | +0.2099 |
| vx +0.50 | +0.4602 | +0.4612 |
| vx -0.20 | -0.0001 | -0.0001 |
| vy +0.20 | -0.0006 | -0.0006 |
| vy -0.20 | +0.0014 | +0.0014 |
| wz +0.40 | +0.0251 | +0.0251 |
| wz -0.40 | -0.0313 | -0.0312 |

Replacing support does not restore low-speed translation or the tested yaw
response. At vx=0.3, plane increases mean vx by 0.0118 m/s; both still undertrack.
The scene and plane final-window temporal vx standard deviations there are
0.0289 and 0.0344 m/s. This single matched pair does not establish statistical
significance or eliminate all contact/dynamics effects. The original scene's
0.3 response also differs from the earlier matrix's 0.2077 m/s at the same nominal
seed, so repeated-run variability must not be attributed entirely to support.

## Moving to slow to zero

For the 0.5 -> 0.2 -> 0 command profile, lasting 2/3/2 seconds:

| Phase | Original box final-window vx | Plane final-window vx |
| --- | --- | --- |
| Moving, requested 0.5 | 0.4563 | 0.4569 |
| Slow, requested 0.2 | 0.0011 | 0.0025 |
| Zero | 0.0049 | 0.0046 |

Both supports approach rest during the nonzero 0.2 phase. After zero is requested,
transient vx reaches about -0.0954/-0.0953 m/s, with integrated planar travel
0.0708/0.0705 m during the two-second zero phase. These are not guaranteed stopping
distances, and final-window near-rest is not instantaneous braking.

## Decision

Close the support-shape/directional-response diagnostic. No additional point
budget, renderer, ground-asset or rule-threshold experiments are needed to explain
this matrix. In the tested current configuration, this frozen actor is not yet
an accepted three-axis velocity executor for a learned safety controller.
Safety evaluation cannot credit near-zero actual motion as correct stopping
while nonzero safe commands remain untracked.

The next mainline requirement is a learning-based locomotion baseline that covers
slow forward/reverse/lateral motion, yaw and transitions while preserving ordinary
walking. Define command/state coverage and independent tracking/health acceptance
before fine-tuning. Then use that verified executor when learning perception-based
safe velocity correction with actual execution outcomes. Existing weights and
baselines stay frozen for comparison. Do not infer an inverse command table or
add hard speed cutoffs from these samples. New training has not been started.

Scope limits: one initial pose, scene and seed; four-second constants and one
braking schedule. Longer settling, larger lateral/yaw commands, randomized starts,
other seeds and held-out scenes are not established by this diagnostic. This
does not prove a universal failure of all speeds, policies or environments, nor
resolve every historical training-to-scene difference.

Generated artifacts: `independent-review.json`, `summary.csv`, and
`support-comparison-review.png`. The graph uses temporal variability error bars,
not confidence intervals. Original reports, source snapshots and logs are
preserved. This task changes audit artifacts and requirement records only.
