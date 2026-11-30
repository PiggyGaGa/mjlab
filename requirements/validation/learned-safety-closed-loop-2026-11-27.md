# First joint closed-loop matrix review

Run: `artifacts/p10-safety-data/closed-loop-joint-H0ALRZz7`.
Decision: all16 evaluation processes completed without execution errors. Student
best/last each finished four10-second rollouts with no recorded robot/obstacle
contact or fall termination. Useful free-reference motion is preserved, but
obstacle executed-command tracking is poor. Do not declare the full transferable
safe-velocity-tracking objective achieved or tune a new stopping rule from this
matrix. This is baseline diagnosis, not a new training result.

Protocol verified from reports/traces:one world, seed42,500steps at0.02s, no
automatic reset, matched initial position per scene, nominal(0.5,0,0), full
configured splats,64x48/history7 visible-only camera, actual BVH groups[1,2],
actor-only proprioception with an explicit three-dimensional command slot.
The command applied to the actor is exactly Student alpha times nominal;
binary stop probability does not override it. Rule reference uses the existing
depth-stop adapter on shared robust camera inputs and is not a re-run of the
historical P7 direct-camera protocol. Held-out test is unused.

All source checkpoint/scene hashes match current files. All reports share the
same MuJoCo/MuJoCo-Warp build identities. Recomputed summary metrics match the
stored reports, trace samples are finite, nominal commands and control/trace
counts agree. Inputs/weights were not modified by this review. Single map and
seed, short horizons and deterministic starts do not establish broad safety or
transfer; seed variation would not by itself supply independent layouts.

Observed outcomes:

| Controller | Free | left_open | both_open | right_open |
| --- | --- | --- | --- | --- |
| Nominal |10s, no contact |contact at2.64s |contact at3.02s |contact at2.64s |
| Shared-camera rule |10s, no contact |10s, no contact |10s, no contact |10s, no contact |
| Student best (epoch12) |10s, no contact |10s, no contact |10s, no contact |10s, no contact |
| Student last (epoch30) |10s, no contact |10s, no contact |10s, no contact |10s, no contact |

No fell_over, pelvis_too_low or time_out flags occur. The three nominal obstacle
cases have nonfoot_ground_contact at the contact transition; they stop there, so
absence of a subsequent fall cannot be interpreted as evidence about continuing
the collision. All gated reports finish their horizon without such flags or
region/numerical failures. Contact count means existing found/nonzero-force
history on all robot bodies against non-ground scene obstacles; it is an
observed contact diagnostic, not a minimum-clearance guarantee.

Free reference (whole10seconds, startup included):

| Controller | Nominal vx MAE (m/s) | Executed vx MAE (m/s) | Net XY displacement (m) | Mean alpha |
| --- | --- | --- | --- | --- |
| Nominal |0.05675 |0.05675 |4.41871 |1.0000 |
| Shared-camera rule |0.05692 |0.05653 |4.41734 |0.9992 |
| Student best |0.08796 |0.05539 |4.10983 |0.9321 |
| Student last |0.06805 |0.05474 |4.30727 |0.9724 |

Best/last retain93.01%/97.48% of nominal net displacement, so their contact-free
results are not explained by standing still in every scene. Last has the smaller
nominal-tracking penalty in this reference. Attenuation here remains diagnostic:
the catalog's free path is not a per-frame oracle that braking is unnecessary
everywhere, especially later in the rollout. No false-stop label is invented
from these closed-loop numbers.

Important tracking limitation in obstacle cases, Student last:

| Scene | Whole-episode executed vx MAE (m/s) | Mean executed vx in final2s | Mean measured vx in final2s | Measured planar speed in final2s |
| --- | --- | --- | --- | --- |
| left_open |0.07900 |0.0766 |0.0003 |0.0083 |
| both_open |0.18728 |0.2269 |0.0017 |0.0051 |
| right_open |0.18344 |0.2036 |-0.0032 |0.0062 |

The latter two episodes never have alpha<=0.1:minimum alpha0.2310/0.2339,
respectively, and zero recorded stop-class request steps. Best similarly never
crosses0.1 in both/right. Left last has seven such requests, with mean measured
planar speed0.00399m/s at those steps, but these requests are a small part of the
whole rollout. Low observed physical speed therefore cannot be equated with a
correctly learned binary stop decision. In both/right, finite nonzero commands
are not being tracked by the frozen low-level controller. This is consistent
with a low-command response limitation, but its cause/range requires isolated
command-response testing; do not assign a universal deadzone threshold from
these traces or add an arbitrary zero-command clamp.

The unmodified shared-camera rule also shows the mismatch:final2s commands
roughly0.184--0.210m/s while measured vx is near zero. Thus this cannot be
attributed solely to Student prediction noise or repaired responsibly by another
validation-frame patch. Obstacle nominal-tracking MAE is expected to increase
when braking is appropriate; the material issue is the discrepancy between the
actual gate command and the measured response. Zero executed-command error from
a controller that never moves would also need free-space progress checks.

Artifacts added by this CPU review:

- independent-review.json:provenance, metric consistency, exposure, alpha and
  last-two-second response checks for every case.
- student-last-tracking.png:executed and measured vx with nominal reference for
  all four scenes; visually inspected. No smoothing, thresholding or label
  reconstruction was applied.

Next mainline implication: characterize the frozen locomotion policy's command
response before using high-level commanded speed as a surrogate for actual
motion. Use observed execution/state/contact outcomes to inform the transferable
command-conditioned risk/velocity-policy design. Preserve current weights,
thresholds and held-out evaluation roles. Additional scenes/directions, realistic
command coverage and longer/multiseed runs still require their own evidence.
No new rule-specific training is scheduled by this report.

SHA256:

- evaluator: `fdd59a93c0e617ee2c2f0e3a5b1cdfcd416af517de7cd58b836995798aa8e23f`
- summary.json: `790a76fbc51ced7800c9aee32570cdf1e71de565a6e7e3f5c26823218dbe6f3b`
- summary.csv: `cb92274fea15b2c673736bfb2a31fb53a7dddc948b274da71e925e18331661fd`
- independent-review.json: `cec062b1d8fe28f1971cf4ddf668711a6b7d9a142b8dd691f9d8a57f8936f8a0`
- Individual report/model/scene hashes are retained in independent-review.json.

Only diagnostics/requirements changed. CPU parsing, trace consistency, source
hash verification and plotting completed; git diff --check passed. No new GPU
workload, controller change or test-suite pass is claimed in this result review.
