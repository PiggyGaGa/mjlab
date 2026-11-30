# Randomized approach pilot review

Run: `artifacts/p10-safety-data/randomized-pilot-3ODeaiGi`.
Decision: twelve collections completed successfully; randomized pose and motion
diversity is present and declared input checks pass. Prepare a bounded offline
training comparison with unchanged Student recipe. No fitting, test inference or
runtime gate integration was performed in this review.

| Scenario | Episodes | Frames | Stop alpha<=0.1 | Slow 0.1<alpha<0.95 | Clear alpha>=0.95 |
| --- | --- | --- | --- | --- | --- |
| free | 4 | 512 | 0 | 0 | 512 |
| left_open | 4 | 604 | 70 | 293 | 241 |
| both_open | 4 | 629 | 54 | 278 | 297 |
| Training total | 12 | 1745 | 124 | 571 | 1050 |

Original right_open validation remains129 frames/32 positive labels. Each
scenario now has four unique initial poses. Minimum within-scenario initial XY
separation is0.2423m and minimum heading difference14.06degrees. Left/both headings
are approximately14.062,-20.882,54.395,0.001degrees; free headings are those angles
plus90degrees. This is sampled local heading coverage, not full360degree support.
After subtracting each initial XY position, every pair of trajectories within
the same scenario still differs: the minimum across pairs of maximum aligned
prefix separation is0.2494m (free),0.1382m (left),0.1860m (both). The seed effect
is now actual motion/pose variation rather than camera corruption alone.

Seeds reused across scenarios share relative reset draws; the resulting episodes
are correlated, and some unobstructed motions are translated versions. These are
twelve recorded episodes with four pose variants per scene configuration, not
twelve statistically independent environments. All use the same apartment,
forward command0.5m/s, frozen locomotion actor and nominal dynamics. No claim of
unseen-map or independent spatial validation is made. In particular training
starts may lie close to the original validation approach; fixed split roles do
not make it a new-map test.

Free runs reach128 samples each. Left sample counts are106/169/250/79 with
28/16/0/26 stop labels; both counts117/162/250/100 with8/23/0/23 stop labels.
Six obstacle approaches terminate on nonfoot_ground_contact. The other six
episodes reach their collection step cap. No fell_over, pelvis_too_low, time_out
or outside_allowed_region stop was recorded. Stored root heights range
0.75350--0.78000m. Nominal-command contact trajectories generate supervised
approach labels; they are not accepted safe-control rollouts. Stop labels occur
in six clips and are temporally correlated, not124 independent trials.

All twelve candidates passed initial validation on the first reset, including
the CUDA-to-CPU state-copy path. Each collection has exactly one reset row at0,
no chunk termination flags, and final causes retained in terminal_transition.
No repeated reset episode is present. Per-frame root pose is finite, has the
expected shape and unit quaternion norm, and its first row matches the accepted
manifest pose. Action/sample counts match in every clip.

Audit checks pass for all thirteen datasets (twelve train plus fixed validation):
finite camera/labels, binary stop targets, label ranges, expected shapes,
declared visual isolation and verified chunks; no cross-split identical chunk
hashes. This review independently reloaded chunks and checked manifest/chunk
hashes, recorded pose consistency, collector/validator hashes and actual frozen
actor bytes. Metadata remains a protocol declaration, not proof of every pixel.
All-splits coverage_ready=false is expected because test input is intentionally
excluded. Test frames/predictions were not read for model selection.

Artifacts in the collection directory:

- audit.json and pose-review.json: launcher-produced reports.
- independent-review.json: CPU provenance, boundary and motion checks.
- trajectory-review.png: recorded XY paths and initial-heading arrows, with
  teacher stop frames marked red; visually inspected. No obstacle map is inferred
  from these curves.

Next user-run comparison:

`bash artifacts/p10-safety-data/run-randomized-baseline.sh`

This uses only the twelve randomized train sets and original validation, with
Student-v2,30epochs,batch32,seed0,lr3e-4,weight decay1e-4 and unsafe-alpha weight4.
It reruns input auditing and compares all source hashes against this reviewed
audit before fitting. Outputs go into a fresh randomized-baseline-* directory.
Positive weighting follows the same recipe but becomes1621/124=13.07258. Sample
counts and optimizer updates per epoch also change; do not attribute any future
improvement solely to pose randomization. Original and expanded baselines remain
references. Check selected best and final snapshots separately, including false
stops and unnecessary free-space slowing, not only missed stops. No improvement
is claimed before fitting. The original thresholds and selection rule stay fixed.

Launcher syntax and real CPU re-audit/preflight passed with the final GPU trainer
stubbed; its recorded arguments match twelve train inputs and one validation,
with no test. An injected audit issue returned1 before the stubbed trainer was
called. Original data/audit files were unchanged. No shared runtime or trainer
code changed in this review.

SHA256:

- audit.json: `1f2aa4be13390560b4138813d6c38f80dc4224101224b2ec9c9f4420b452c186`
- pose-review.json: `4303ab06903f7b546d77f19b5f2e80c9d5c5ebfcd0898c912cf68391904f5fe1`
- independent-review.json: `2f127e8e6e2000dcd4fe61ec1a6a50488d7f57f1d6bbb9c2ce09311f7af0beb3`
- collector: `f676d0429414a62be7a7055ba5cb1bbfbee425da00c2e3cf45167ef8c4e783cd`
- validator: `a78004bbe72aeb94a3c91e5ea4a21b96392ccf52bc659c43603147fd199be4a9`
- frozen actor: `cc2a17909d774af9071633b3d27a2d099a4bd9c1419b611fbbbf31a29d80f417`

git diff --check passed. No new GPU fitting or full-test-suite pass is claimed.
