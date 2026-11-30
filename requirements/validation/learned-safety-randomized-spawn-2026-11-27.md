# Randomized approach collection preparation

Follow-up: the corrected GPU pilot subsequently completed12/12 cases and its
actual pose/label diversity was reviewed. See
`learned-safety-randomized-pilot-2026-11-27.md`. The pending statements below
describe the earlier preparation/device-fix checkpoint.

GPU pilot correction (2026-11-27): randomized-pilot-cGQ4sCfs failed before sample
collection because sim.data.qpos is a CUDA Torch tensor, not a Warp array with a
host-returning numpy method. The collection bridge now detaches and copies qpos
to CPU before converting it to float64 NumPy for the validator. Earlier static
geometry preview did not cover this device transfer. Retry tests now use real
Torch tensors (including requires_grad) and a device-copy guard that forbids
NumPy access before cpu(). Local targeted sampling/boundary tests17 passed;
make check and git diff --check passed. Actual GPU collection after the fix is
still pending. Keep the failed directory;
the same launcher creates a fresh directory on rerun.

Implemented an opt-in collection path for genuine initial-position/heading
variation. Reuses the existing reset_base pose_range / reset_root_state_uniform
hook; does not modify common reset logic, scene defaults, play/demo or P7 rules.
Only train scenarios, one world and first-termination mode are accepted. The
existing deterministic collector path remains available without the flag.

Defaults: spawn-frame x offset[-0.6,0.6]m, y[-0.4,0.4]m, yaw[-60,60]degrees;
existing z offset0.02m and forward command(0.5,0,0) remain fixed. This pilot varies
local approaches, not uniform full-map placement or arbitrary velocity commands.
Reset samples are stochastic within these bounds, not an explicit balanced
near/slow/clear curriculum. Label coverage must be measured before training.

The actual reset qpos is copied to an isolated CPU collision model before any
sample is written. Checks cover allowed root region, robot/environment
penetration (1mm tolerance), a2cm robot/obstacle clearance margin and ten support
rays (five around each named foot site) hitting the existing ground within15cm
from ray origins5cm above each site. Robot geoms are excluded from support rays
on the CPU model copy, since G1 and scene collision geoms share group3. Host/GPU
geometry groups are unchanged. Rejected candidates trigger a normal reset that
clears observation histories; after32 attempts failure is explicit, without
collecting a fallback invalid pose. These are geometric checks, not dynamic
stability, future swept-volume or formal safety guarantees. The helper is scoped
to the current G1/ground contract, not a general terrain planner.

Manifests record sampling bounds, accepted pose, attempts/rejection reasons,
initial teacher labels and validator source SHA256. Chunks additionally record
per-frame world root pose under root_pose_w; existing Student inputs remain
camera/nominal command only. First environment termination ends collection;
crossing the allowed root region also ends sampling before recording the
out-of-region observation, with a separate boundary reason. A nonfinite root
position fails explicitly. Original validation/test datasets remain unchanged.
All splits share the same map; distinct initial poses do not establish unseen-map
generalization or rule out spatially similar train/validation observations.

User-run pilot:

`bash artifacts/p10-safety-data/run-randomized-safety-pilot.sh`

It prepares12 independent collection processes:free/left_open/both_open ×
seeds0/1/2/3. Free is capped at128 steps and obstacle cases at250. Failed cases
retain their logs, successful cases are audited with fixed right_open validation,
and any collection failure returns a nonzero launcher exit status after the
independent cases finish. A pose-review report checks successful training audits,
first-pose consistency and finite recorded poses; reports unique initial poses,
sampled displacement and label counts. No fitting/test inference is performed.
Results go to a new artifacts/p10-safety-data/randomized-pilot-* directory.

Local checks:

- Focused tests:32 passed, one existing Torch JIT warning. Includes real CPU
  MuJoCo cases for valid support, obstacle penetration/proximity, missing support,
  floor penetration and region bounds; bounded retries, train-only activation,
  real compiled G1 standing geometry, unchanged default collection and boundary
  exit without an out-of-region sample.
- Extra CPU geometry preview:the reference G1 pose and39 sampled nearby
  position/heading candidates passed geometry checks. This is a static preview,
  not actual rollout label diversity or frozen-actor performance evidence.
- make check and docs build passed (docs has one external intersphinx warning).
- Shell syntax and stub launcher runs checked12 collection calls plus audit and
  pose review. Injected collection failure was preserved, other cases continued
  and the launcher returned1. No GPU call was executed.
- Pose-review script passed Ruff checks and a synthetic two-frame input exercise.
  git diff --check passed.

Preparation handoff originally awaited the user GPU pilot and pose/label checks;
these are now completed in the follow-up review linked above. Randomized-data
training comparison remains user-run and has not yet produced a result.
No new controller acceptance or runtime Student integration is claimed.
