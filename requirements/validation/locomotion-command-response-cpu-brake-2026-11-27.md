# User velocity policy: CPU moving-to-slow-to-zero response

Continuation requested while no full GPU command-response matrix is present.
Checkpoint is the user's model_29999.pt from g1_velocity/2026-10-24_16-15-47,
SHA2568ebe3be70a4078e24d07b13bde8be567e7096fd45335c263b8d269b82ac9a5ff.
Policy weights and runtime rules are unchanged.

Method:actual CPU MuJoCo-Warp physics in the existing free scene, seed42, the
same collision geometry and frozen actor/normalization. Gaussian rendering is
disabled and camera input replaced by a synthetic fixed tensor, which is not
fed to the blind actor. No visual gate is active. Use the existing response
profile through the same pre-normalization command slot:0.5m/s for2s,0.2 for3s,
zero for2s. All350 control transitions at0.02s are retained. This is a matched
CPU execution diagnostic, not the full-rendered GPU evaluation or transfer proof.

Verified:full7s horizon,350 executed/recorded steps, actual actor commands match
the planned phase values, every phase and final1s window observed, finite states,
no obstacle contact or termination flags. Source checkpoint hash still matches.

| Phase | Command vx | Mean measured vx in final1s | Measured vx std | vx MAE |
| --- | --- | --- | --- | --- |
| Moving,2s |0.5 |0.456319 |0.016197 |0.043681 |
| Target,3s |0.2 |0.001062 |0.003934 |0.198938 |
| Zero,2s |0 |0.004881 |0.010519 |0.009075 |

The earlier from-reset0.2 case ended with mean vx0.000239. Starting the new
0.2 phase already walking does not yield sustained0.2 tracking in this tested
profile:the body decelerates close to rest despite the continuing nonzero
command. The low-command mismatch is reproduced without visual gating or
obstacle contact. Do not attribute it solely to the Student or claim a universal
deadzone/cause. A single command, checkpoint, seed, scene and CPU backend cannot
locate a response boundary or establish multi-direction behavior.

Current forward-only command sampling has a0.3 minimum for its designated
forward-only subset, and the saved training config uses rel_forward_envs0.2.
Other training environments sampled a broader2D/yaw distribution. This is only
distribution context, not proof that all low velocities were excluded or a unique
explanation. The response probe bypasses that sampling branch (rel_forward_envs0)
and records the exact requested0.2 at the actor input; no0.3 compensation was
added. Preserve upstream command behavior and the existing trained policies.

Artifacts under artifacts/p10-safety-data/command-response-cpu-precheck/:

- user_velocity-brake-vx0.2.json:raw trace and complete per-phase metrics.
- user-velocity-response.png:from-reset versus moving-to-slow-to-zero traces,
  visually inspected; no smoothing or fitted cutoff.
- Existing constant-command reports are retained alongside them.

New raw report SHA256:
`64a1ed55dc1687f3243a6ae44b299e122cfdff8dde8b5503a93c41e29692fbec`.

Next:full-rendered GPU sweep with the prepared24-case command-response launcher
to compare policies, commands and initial-motion dependence. The current tool
execution environment has no NVIDIA device nodes and torch.cuda.is_available()
returnsFalse even without the CPU-test visibility override; the user's desktop
GPU runs are separate. Do not request driver changes or pretend a GPU sweep ran.
Mainline remains transferable command-conditioned execution/risk modeling;
avoid hardcoded low-speed threshold fixes.

This continuation changes diagnostics/requirements only. CPU rollout, phase and
input/provenance checks passed; git diff --check passed. No new GPU run, training,
shared-runtime edit or test-suite pass is claimed.
