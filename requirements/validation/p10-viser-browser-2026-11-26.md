# P10 static Viser/browser protocol

Date: 2026-11-26. Status: static desktop protocol executed and audited successfully;
Viser optimization closed at the user's request within the current scope.
Unmeasured extensions below are deferred; broader P10 acceptance remains open.

This adds a dedicated static, single-world browser experiment using the existing
manifest loader, normalized Gaussian loader, Scene compiler and MjlabViserScene.
It does not modify play/demo, shared viewers, policy code, camera sensors or
installed browser/Viser dependencies. No policy or physics stepping is performed.
The Python side compiles scene geometry on CPU; the browser renders using its
own graphics backend. Full P10 performance acceptance remains open.

Measurements are split deliberately:

- Gaussian CPU normalization, scene spec/compile and Viser scene construction.
- Packed Gaussian buffer bytes in the installed Viser schema; these exclude
  WebSocket headers/compression and are not actual network-byte accounting.
- Connection to user-confirmed visible scene, including loading and human reaction.
  There is no reliable Gaussian upload-complete acknowledgement in this protocol;
  this delay must not be called pure upload or GPU allocation time.
- 100 stationary server scene updates/flushes, including deduplication, not dynamic
  robot transport or client acknowledgement.
- Four hidden/visible/hidden/visible phases, each with two discarded PNG requests
  and ten retained fixed-camera render-response timings at 640x480. The captured
  frames and raw timings are preserved with hashes and medians.

The installed Viser client supports Gaussian splats in its get-render path.
Requests include browser render scheduling, PNG encoding, transfer, server-side
decode and wrapper thread overhead. They are not display FPS or pure GPU time.
The hidden control retains Gaussian buffers already loaded in the browser and is
not a fresh no-asset baseline. Static data/deduplication is not full play throughput.
Each get-render call has an external timeout because the upstream synchronous API
otherwise waits indefinitely. Timeout aborts the benchmark and closes the server;
the blocked request uses a daemon thread so it cannot keep the process alive.

Desktop command (generic entry point):

```bash
uv run --no-sync scripts/benchmarks/measure_viser_3dgs.py \
  --scene-manifest src/mjlab/asset_zoo/3dgs/apartment/manifest.json \
  --output /tmp/p10-viser-browser.json
```

Open the printed localhost URL in exactly one browser tab, select a view containing
the Gaussian room, optionally enter browser/GPU notes, then click
`Scene visible - Start measurement`. Keep the tab foreground and avoid camera or
window interaction during measurement. The camera pose/fov and viewport are
recorded and frozen for requests. The server closes when all four phases finish.
No browser client means timeout/failure, not a passed server-only run.

`passed` means the requested responses completed with valid shapes/types, not
visual equivalence, verified GPU FPS or a pure upload measurement. Images need
inspection to confirm visible/hidden states. Failed or disconnected clients are
reported; partial timings survive in the failed report. CPU/server stages do not
represent cold disk access, because provenance hashing warms file caches.

Deferred follow-ups after scope closure include extended dynamic Viser/play throughput,
browser upload-complete instrumentation and genuine browser/GPU frame timing.
Those quantities were not established by these response-latency measurements;
they no longer block the user's current Viser optimization scope.

Local apartment launcher:

```bash
bash artifacts/p10-vision-matrix/run-viser-browser.sh
```

It creates a fresh `viser-browser-XXXXXXXX` directory with `report.json`, `run.log`
and sibling `report.images` captures. Python CUDA devices are hidden because this
protocol uses a CPU scene; browser graphics runs separately. The launcher does not
install packages or change driver settings. Browser/GPU information is user-noted,
not automatically detected; unknown metadata does not establish hardware context.

Local validation completed before desktop handoff:

- Focused benchmark, Viser update-policy and conversion tests: 30 passed, with
  one existing Torch JIT deprecation warning.
- `make check`: Ruff formatting/lint, ty and pyright all passed.
- `make docs`: succeeded, with one unreachable external intersphinx inventory
  warning from the restricted network.
- Real CPU apartment initialization loaded 374,410 splats and packed 11,981,120
  Gaussian bytes. With no browser and a 0.25-second ready timeout, it wrote an
  explicitly failed report and shut down as expected. This validates initialization
  and the failure path, not desktop rendering or performance acceptance.
- Launcher shell syntax and stubbed command invocation passed; no desktop/GPU
  workload was started by these checks. Shared play/demo/viewer files are unchanged.

Desktop evidence: `artifacts/p10-vision-matrix/viser-browser-hdpWTDqW/`.
The report has status `passed`; all four phases completed ten samples each after
two warmups, at 640x480 with a fixed camera. Report, input, benchmark source and
all image hashes were checked against the local files. Recomputed medians match.
Report SHA256: `da027129791edf3a65f0fbba9c251c68123d2cdf0b3c18026a9f3151f320c902`.

| Phase | Gaussian visibility | Median PNG roundtrip | Range |
| --- | --- | --- | --- |
| 0 | hidden | 117.437 ms | 109.775–356.636 ms |
| 1 | visible | 151.407 ms | 133.584–166.335 ms |
| 2 | hidden | 117.203 ms | 102.491–125.482 ms |
| 3 | visible | 152.263 ms | 123.256–391.090 ms |

Paired median differences are 33.970 ms and 35.060 ms. The average of the two
visible phase medians is 151.835 ms versus 117.320 ms hidden: a 34.515 ms (29.4%)
increase in this response-latency protocol. These are two pairs from one session,
not independent runs or evidence of a historical performance improvement. Individual
requests reached 356.636/391.090 ms; median reporting does not remove those tails.

The two hidden images have identical hashes. Visual inspection of phase 0 and
both visible captures confirms that hiding removes the apartment while retaining
the red/blue scene geometry; both visible images show the apartment from the same
view. This checks the intended control states, not exact image equivalence or a
formal occlusion regression.

The run loaded 374,410 splats with 11,981,120 packed bytes. CPU normalization was
121.970 ms, scene build/compile 5.821 ms, server scene setup 179.782 ms, and the
100 stationary server updates/flush took 35.336 ms in total. Manual visibility
confirmation took 10.427 seconds after connection, including human reaction.
Browser notes remain `unknown`; this run does not verify the browser's GPU backend.
Installed versions are Viser 1.0.27, mjviser 0.0.14 and MuJoCo 3.16.0+3dgs.
Do not convert these PNG response timings into display FPS or pure GPU render time.
