# Safe-velocity closed-loop resource audit

Run: `artifacts/p10-vision-matrix/safe-velocity-throughput-lZ7Rkrfn/`.
Status: bounded one/four/eight/sixteen-world sampling baseline completed and
audited. Actual PPO training capacity/device-wide peak memory remain unmeasured.

All four reports match the current benchmark source hash, checkpoint hash and
scene/collision provenance on disk. Installed runtime fingerprints are identical
across cases: RTX 3060, Torch 2.14.0+cu130, MuJoCo-Warp revision
`8ffab7a5810bf82ef6156025b6765e5122532cde`. No runtime upgrade was performed.
Frozen checkpoint SHA256:
`cc2a17909d774af9071633b3d27a2d099a4bd9c1419b611fbbbf31a29d80f417`.
Each case retains the complete configured 374,410 splats and 64x48 depth with
visible geometry groups [1,2]. No optimizer updates or point/resolution reductions.

| Scenario | Worlds | Aggregate env steps/s (median) | Steps/s per world | Mean vx MAE vs safe command (m/s) | Mean vx MAE vs nominal (m/s) | Intervention fraction |
| --- | --- | --- | --- | --- | --- | --- |
| free | 1 | 18.990 | 18.990 | 0.08272 | 0.08343 | 2.00% |
| free | 4 | 55.674 | 13.919 | 0.06254 | 0.06459 | 6.62% |
| both_open | 1 | 19.949 | 19.949 | 0.19551 | 0.44771 | 100% |
| both_open | 4 | 59.003 | 14.751 | 0.17913 | 0.44572 | 100% |

Throughput medians are recomputed from three runtime repeats, after fifty-step
warmups. Each measured repeat completed 500 control steps with all tracking samples
finite, failure code zero, no termination flags, overflow zero and no observed
base-obstacle contact. Mode counts sum to 500 for every world/repeat. The four-world
aggregate speedup is about 2.93x (free) / 2.96x (both_open); per-world speed is lower.
SPS includes gate, policy, environment and diagnostic/health-check costs; it is not
pure rendering time. Tracking errors average per-world/per-repeat MAEs equally.
Command velocity is sampled before action, body velocity after the step; latency
and normal response lag remain included.

These are repeated seed42 runs, not independent safety seeds. Free has nonzero
interventions, so this is not zero-intervention tracking acceptance. Both_open has
500 brake-mode steps per world/repeat and no stop-mode samples: it must not be
relabeled a successful stop/recovery outcome. No trajectory outcome evaluator,
minimum-clearance or unseen-layout claim is supplied by these resource reports.
P7's closed rule/36-case decision remains unchanged and is not reopened.

The per-case maxima of device-used memory sampled at repetition endpoints span
approximately 0.889--0.917 GiB. These are whole-device snapshots, including other allocations;
they are not monotonic per-world costs or measured device-wide peaks. Torch peak
allocated memory is approximately 10.13 MiB (one world) / 10.37 MiB (four worlds),
with 30 MiB reserved, excluding Warp/non-Torch allocations. Neither quantity
establishes maximum PPO training capacity. No OOM boundary was reached here.

All raw sample counts, completion flags, diagnostic failure/mode/contact counts,
termination/overflow flags, throughput calculations and stored medians were
checked. Report SHA256 values:

- free-1worlds.json: `4303250772435048d7750d5425c345a2f136a383a8241010eb470bbe8a389ffc`
- free-4worlds.json: `7d35c5363442bba674726d2799f9d1d678c29a43471c9212f45e6fc41345f3d0`
- both_open-1worlds.json: `560bd5e9c880133da6f085e79f3bc24801c5bc531e9160abbbde35f8b106e3a0`
- both_open-4worlds.json: `e08078f3420101a609e49b95f359be72cd0d9c2772663d83c996c6de4952e9ba`

Next: extend the same resource protocol to eight/sixteen worlds, without changing
the frozen policy, gate, scene, depth or repeat lengths. Preserve failures and
review all task-health diagnostics alongside throughput; do not retune the rule
just to make a resource experiment pass. This supplies a bounded sampling-config
comparison for the main safety-policy work, not an unlimited rendering benchmark.
The extended launcher passed shell syntax and a stubbed four-case command check
for eight/sixteen worlds. No GPU workload was launched by those preparation checks;
the user subsequently executed the extension audited below. `git diff --check` passed.

## Eight/sixteen-world extension

Run: `artifacts/p10-vision-matrix/safe-velocity-throughput-UwDQsRRC/`.
All four cases completed three 500-step repeats after fifty-step warmups. Source,
checkpoint/scene/collision hashes and installed runtime fingerprints match the
one/four-world baseline. Camera, complete splat count, gate configuration and other
case parameters match as well. Stored throughput medians, sample counts, per-world
mode counts, completion/termination/overflow and diagnostic failure bits were
rechecked. No termination, nonfinite sample, overflow or base contact was recorded.

| Scenario | Worlds | Aggregate env steps/s (median) | Steps/s per world | Mean vx MAE vs safe (m/s) | Mean vx MAE vs nominal (m/s) | Intervention fraction |
| --- | --- | --- | --- | --- | --- | --- |
| free | 8 | 79.987 | 9.998 | 0.06532 | 0.06679 | 4.70% |
| free | 16 | 125.388 | 7.837 | 0.05811 | 0.05989 | 4.78% |
| both_open | 8 | 102.421 | 12.803 | 0.19241 | 0.44819 | 100% |
| both_open | 16 | 139.668 | 8.729 | 0.17850 | 0.44573 | 100% |

Both_open remains entirely brake-mode with no stop/search/resume/blocked samples.
Free is mostly track-mode with nonzero braking. These observations cannot be
relabeled formal stopping, recovery or zero-intervention success. Error changes
across world counts also involve different per-world initial states; lower mean
error is not evidence that additional worlds improve the controller.

The per-case maximum of sampled device-used memory endpoints is approximately
0.911/0.998 GiB for free eight/sixteen worlds, and 1.081/1.083 GiB for both_open.
Torch allocation peaks are 10.70/11.40 MiB. These remain endpoint/allocator-specific
measurements, not a device-wide peak or PPO training capacity. No OOM limit was
reached; there is no claim of a maximum supported world count.

Report SHA256 values:

- free-8worlds.json: `b800da7cc61054ad844752a9d6cbeb55e48aa5b14f2083a1083bdd9575e2ab19`
- free-16worlds.json: `f6cd7967bf8d7bf93f4bb39e98dbda3ac88efc32d33437a5f4a2801fe34cfa53`
- both_open-8worlds.json: `2c298f4a37e2a40fd315eca2752c6fdfa18be2f74aa0e9291ad57b4fe0e25264`
- both_open-16worlds.json: `a38a626fe39326d17f01a73ddfb7ccb444ea6de044809e252f59bced6e5fb540`

The planned bounded sampling comparison is complete. Sixteen worlds has the highest
aggregate sampling throughput among the tested sizes and is the working candidate
for subsequent main-task data collection. It is not a universal optimum or a safety
guarantee; per-world simulation speed decreases and the two matrix batches were
not randomized crossover trials. Keep the frozen policy/gate/assets unchanged.
Do not prolong this step into an unlimited rendering-capacity search. The next
main-task planning step is to review isolated visual inputs, supervision and
evaluation baselines for a learned safety gate, retaining the closed rule-based
layer as the reference. No new learning run is started by this audit.
