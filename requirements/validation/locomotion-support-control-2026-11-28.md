# Locomotion configuration audit and support control

The completed response matrix motivates isolating scene transfer before choosing
new training. This task adds diagnostic configuration only, with no command
compensation, learned gate modification or change to the checkpoint.

## Saved training versus current evaluation

Read the saved `g1_velocity/2026-10-24_16-15-47/params/env.yaml` with
`yaml.BaseLoader`, without executing Python YAML constructors. Compare selected
serialized fields with `build_config("free", 42)`: actor term order/parameters,
action configuration, robot initial state, articulation/collision configuration
and solver options match. Differences within those selected sections are:

| Field | Saved training | Current evaluation |
| --- | --- | --- |
| sim.nconmax | None | 256 |
| sim.contact_sensor_maxmatch | 64 | 256 |
| actor.enable_corruption | true | false |

Other intended protocol differences remain: original plane terrain versus finite
scene ground box; randomized training reset/commands/startup dynamics/pushes versus
nominal deterministic evaluation; scene spawn yaw 90 degrees versus randomized
training yaw. Solver timestep 0.005, iterations 20, line-search iterations 40,
decimation 4 and the bent-knee initial pose match. This is not proof that historical
binary physics or robot mesh contents are identical.

The saved git log records base 8bb2bc9e and tracked modifications. Its velocity
configuration patch adds the 3DGS wrapper and 20/40 solver budget; it does not
modify the command sampler or reward implementation. Saved command configuration
contains 20% forward-only, 10% standing and 30% heading environments, with broader
vx/vy/yaw ranges. The base sampler clamps forward-only vx to at least 0.3, but
other environment subsets sample broader commands. Therefore this does not prove
that low commands were absent or identify a unique cause of low-speed failure.
Saved pose reward explicitly sets walking_threshold=0.05; do not infer its value
from the reward function's fallback argument or change rewards during evaluation.

## Implemented diagnostic

`measure_locomotion_command_response.py --support scene` is the default and only
records the existing ground. Opt-in `--support plane` composes the existing scene
spec callback, then replaces the named axis-aligned ground box by an infinite
plane at its top surface. Friction, solref, solimp, condim, collision masks and
other scene geometry are preserved. Missing ground or non-quaternion/non-axis-
aligned support boxes fail rather than guessing a plane transform. Both modes
record source and effective support parameters after prior scene hooks run.

The standalone evaluation driver's optional config argument allows the response
probe to pass this configuration without copying its rollout or modifying shared
runtime. Existing callers still build the original configuration. No play/demo,
task defaults, asset files or core scene/terrain code changed. Visual scene and
camera remain active in the real response probe; scenario bounds/contact checks
continue to censor trajectories even with infinite support.

## CPU precheck evidence

Artifacts: `artifacts/p10-safety-data/support-control-precheck-20261128/`, including
review.json, four raw reports and diagnostic source snapshots. Scene references
are the prior CPU prechecks; plane cases execute the same frozen user actor on
the current CPU physics path with synthetic camera and no Gaussian renderer.
Each completes 200 steps/4 s with no recorded contact or termination.

| Requested vx | Scene box final-one-second vx | Plane control vx |
| --- | --- | --- |
| 0.2 | 0.0002392 | 0.0002389 |
| 0.5 | 0.4602460 | 0.4612162 |

The plane alone does not restore low-speed following in this limited probe.
It does not establish all training-to-scene effects or substitute for full GPU
execution. The support top remains z=0, friction [1, 0.005, 0.0001], condim=3,
solref=[0.02, 1] and solimp=[0.9, 0.95, 0.001, 0.5, 2].

## Prepared GPU comparison and verification

Run from the repository root:

```bash
bash scripts/benchmarks/run_locomotion_support_comparison.sh
```

Optional positional arguments select checkpoint and device; defaults use the
user's model_29999 and cuda:0. Eighteen episodes: original support/plane each have
constant vx=0.2/0.3/0.5/-0.2, vy=+/-0.2, yaw=+/-0.4, and 0.5->0.2->0 brake
profiles. All seed 42, fixed reset, no gate, same full 3DGS/camera protocol. No
test catalog scenarios or new training. Output is a new support-comparison-*
directory containing reports, logs and source snapshots. Independent execution
failures are retained and other cases continue, with nonzero final exit status.
Do not compare censored windows as complete responses or zero errors as safety.
This changes support shape while retaining the scene; it is not a complete
restoration of the old training environment. Multi-seed/reset/scene generalization
remains beyond this first diagnostic.

Verified locally: 24 focused tests, make check (format/lint/ty/pyright), shell
syntax and docs build. Tests include compiled support/contact/obstacle invariants,
prior hook composition, invalid supports, actual three-axis launcher arguments
and injected failure continuation. Docs build has one existing external
intersphinx warning; tests have the existing Torch JIT warning. No local GPU
nodes are available. Real GPU matrix remains pending, safe tracking stays open.

Update: the user subsequently completed support-comparison-XpeJlaKO. The formal
GPU matrix has now been independently reviewed; see
`locomotion-support-comparison-2026-11-28.md`. Preparation and CPU results above
remain historical evidence, not the current pending status.
