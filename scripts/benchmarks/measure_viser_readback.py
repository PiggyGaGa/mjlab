"""Compare direct and packed CUDA pose readback, not simulation Actual RT."""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import torch

from mjlab.viewer.viser.readback import readback_arrays


def run(args, report):
  if not torch.cuda.is_available():
    raise RuntimeError("CUDA is required; a CPU-only run is not GPU acceptance")
  device = torch.device(args.device)
  report["gpu"] = torch.cuda.get_device_name(device)
  report["torch"] = torch.__version__
  report["cuda_runtime"] = torch.version.cuda
  report["cases"] = []
  with torch.inference_mode():
    for worlds in args.worlds:
      for decor in (False, True):
        shapes = {"xpos": (worlds, 40, 3), "xmat": (worlds, 40, 3, 3)}
        if decor:
          shapes.update(
            mocap_pos=(worlds, 1, 3),
            mocap_quat=(worlds, 1, 4),
            qpos=(worlds, 36),
            qvel=(worlds, 35),
            ctrl=(worlds, 29),
          )
        arrays = {
          name: torch.arange(
            int(torch.tensor(shape).prod().item()), device=device, dtype=torch.float32
          ).reshape(shape)
          for name, shape in shapes.items()
        }
        arrays["xmat"] = arrays["xmat"].transpose(-1, -2)
        direct = readback_arrays(arrays)
        packed = readback_arrays(arrays, batch_cuda=True)
        if any(direct[name].tobytes() != packed[name].tobytes() for name in arrays):
          raise AssertionError("Packed pose data differs from direct readback")
        case = {
          "worlds": worlds,
          "decor": decor,
          "bytes": sum(
            value.numel() * value.element_size() for value in arrays.values()
          ),
          "fields": len(arrays),
          "bitwise_equal": True,
          "direct_seconds": [],
          "packed_seconds": [],
        }
        report["cases"].append(case)
        for iteration in range(args.warmup + args.samples):
          # Alternate order to reduce systematic warmup/clock/order bias.
          order = (False, True) if iteration % 2 == 0 else (True, False)
          for batch in order:
            torch.cuda.synchronize(device)
            started = time.perf_counter()
            readback_arrays(arrays, batch_cuda=batch)
            seconds = time.perf_counter() - started
            if iteration >= args.warmup:
              case["packed_seconds" if batch else "direct_seconds"].append(seconds)
        case["direct_median_seconds"] = statistics.median(case["direct_seconds"])
        case["packed_median_seconds"] = statistics.median(case["packed_seconds"])
        case["direct_over_packed"] = (
          case["direct_median_seconds"] / case["packed_median_seconds"]
        )
        print(
          f"worlds={worlds} decor={decor}: direct/packed={case['direct_over_packed']:.3f}",
          flush=True,
        )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--worlds", type=int, nargs="+", default=[1, 16, 256])
  parser.add_argument("--warmup", type=int, default=20)
  parser.add_argument("--samples", type=int, default=100)
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args()
  if min(args.worlds) < 1 or args.samples < 1 or args.warmup < 0:
    parser.error("Worlds/samples must be positive and warmup nonnegative")
  if torch.device(args.device).type != "cuda":
    parser.error("The benchmark requires a CUDA device")
  if args.output.exists():
    parser.error("Output already exists")
  args.output.parent.mkdir(parents=True, exist_ok=True)
  helper = Path(__file__).resolve().parents[2] / "src/mjlab/viewer/viser/readback.py"
  report = {
    "scope": "Synthetic blocking CUDA readback, not end-to-end Actual RT or browser FPS",
    "helper_sha256": hashlib.sha256(helper.read_bytes()).hexdigest(),
    "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "arguments": {
      k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
    },
  }
  try:
    run(args, report)
    report["status"] = "passed"
  except Exception as error:
    report.update(status="failed", error=repr(error))
    raise
  finally:
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
  main()
