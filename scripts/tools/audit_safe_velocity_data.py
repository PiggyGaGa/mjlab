"""Read-only visual safety dataset inventory; declarations are not pixel proofs."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from mjlab.tasks.depth_vision.student import (
  SafeVelocityVisionDataset,
  validate_visual_isolation,
)
from mjlab.tasks.velocity.config.g1.safe_velocity_scenarios import (
  SAFE_VELOCITY_SCENARIO_CATALOG,
)


def audit_directory(directory: Path, *, verify_chunks: bool) -> dict:
  directory = directory.expanduser().resolve()
  manifest_path = directory / "manifest.json"
  manifest = json.loads(manifest_path.read_text())
  if not isinstance(manifest, dict):
    raise ValueError("Dataset manifest must be a JSON object")
  row = {
    "directory": str(directory),
    "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
    "schema_version": manifest.get("schema_version"),
    "scenario": manifest.get("scenario", {}),
    "declared_samples": manifest.get("samples"),
    "visual_input": manifest.get("visual_input"),
    "issues": [],
    "chunks_verified": False,
    "mainline_candidate": False,
  }
  try:
    validate_visual_isolation(manifest)
    row["isolation"] = "declared_isolated"
  except ValueError as error:
    row["isolation"] = (
      "unknown" if manifest.get("visual_input") is None else "unverified"
    )
    row["issues"].append(str(error))
  try:
    scenario = SAFE_VELOCITY_SCENARIO_CATALOG.scenario(row["scenario"].get("id"))
    if scenario.split != row["scenario"].get("split"):
      raise ValueError("Manifest split does not match the frozen scenario catalog")
  except ValueError as error:
    row["issues"].append(str(error))
  if manifest.get("schema_version") != 2:
    row["issues"].append("Unsupported dataset schema; preserve as legacy inventory")
    return row
  hashes = {}
  for chunk in manifest.get("chunks", []):
    path = (directory / chunk["file"]).resolve()
    if not path.is_relative_to(directory):
      raise ValueError("Chunk path leaves the dataset directory")
    if verify_chunks:
      hashes[chunk["file"]] = hashlib.sha256(path.read_bytes()).hexdigest()
  row["chunk_sha256"] = hashes
  if verify_chunks:
    data = SafeVelocityVisionDataset([directory])
    labels = data.teacher_labels
    finite = all(
      torch.isfinite(value).all().item()
      for value in (data.camera, labels, data.nominal_command)
    )
    binary_stop = bool(((labels[:, 3] == 0) | (labels[:, 3] == 1)).all().item())
    label_range = bool(((labels >= 0) & (labels <= 1)).all().item())
    row.update(
      chunks_verified=True,
      loaded_samples=len(data),
      camera_shape=list(data.camera.shape[1:]),
      finite=finite,
      binary_stop=binary_stop,
      labels_in_unit_range=label_range,
      stop_positive_count=int((labels[:, 3] == 1).sum().item()),
      stop_negative_count=int((labels[:, 3] == 0).sum().item()),
    )
    if not finite or not binary_stop or not label_range:
      row["issues"].append(
        "Nonfinite values or invalid teacher label range/binary stop"
      )
  row["mainline_candidate"] = (
    row["isolation"] == "declared_isolated" and verify_chunks and not row["issues"]
  )
  return row


def audit(directories: list[Path], *, verify_chunks: bool) -> dict:
  resolved = [path.expanduser().resolve() for path in directories]
  if len(set(resolved)) != len(resolved):
    raise ValueError("Duplicate dataset directories would double-count samples")
  rows = []
  for path in resolved:
    try:
      rows.append(audit_directory(path, verify_chunks=verify_chunks))
    except (ValueError, OSError, KeyError, RuntimeError, TypeError) as error:
      rows.append(
        {
          "directory": str(path),
          "mainline_candidate": False,
          "isolation": "unknown",
          "issues": [repr(error)],
          "chunks_verified": False,
        }
      )
  split_hashes: dict[str, set[str]] = {}
  for row in rows:
    split = row.get("scenario", {}).get("split", "unknown")
    for digest in row.get("chunk_sha256", {}).values():
      split_hashes.setdefault(digest, set()).add(split)
  duplicated = [digest for digest, splits in split_hashes.items() if len(splits) > 1]
  if duplicated:
    for row in rows:
      if set(row.get("chunk_sha256", {}).values()) & set(duplicated):
        row["issues"].append("Exact serialized chunk content appears across splits")
        row["mainline_candidate"] = False
  coverage = {}
  for split in ("train", "validation", "test"):
    candidates = [
      row
      for row in rows
      if row["mainline_candidate"] and row.get("scenario", {}).get("split") == split
    ]
    coverage[split] = {
      "samples": sum(row.get("loaded_samples", 0) for row in candidates),
      "stop_positive_count": sum(
        row.get("stop_positive_count", 0) for row in candidates
      ),
      "stop_negative_count": sum(
        row.get("stop_negative_count", 0) for row in candidates
      ),
    }
  return {
    "schema_version": 1,
    "scope": "Dataset inventory and declared-protocol checks, not safety or pixel-isolation proof",
    "datasets": rows,
    "isolated_candidates": sum(row["mainline_candidate"] for row in rows),
    "unknown_isolation_count": sum(row["isolation"] == "unknown" for row in rows),
    "cross_split_identical_chunk_hashes": duplicated,
    "candidate_split_coverage": coverage,
    "coverage_ready_for_baseline_training": all(
      item["stop_positive_count"] > 0 and item["stop_negative_count"] > 0
      for item in coverage.values()
    ),
    "limitations": [
      "Missing visual_input stays unknown; no automatic legacy relabeling",
      "Metadata declarations are not a retrospective proof of pixels",
      "Chunk hashes do not rule out shared frames or overlapping temporal windows",
      "Catalog splits share a scene, so they do not test unseen-map generalization",
      "Teacher agreement and class coverage do not establish closed-loop safety",
    ],
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--dataset", type=Path, action="append", required=True)
  parser.add_argument("--verify-chunks", action="store_true")
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args()
  if args.output.exists():
    parser.error("Output already exists")
  report = audit(args.dataset, verify_chunks=args.verify_chunks)
  args.output.parent.mkdir(parents=True, exist_ok=True)
  args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
  print(
    f"Audited {len(report['datasets'])} datasets; declared-isolated candidates: "
    f"{report['isolated_candidates']}; coverage ready: "
    f"{report['coverage_ready_for_baseline_training']}"
  )
  print(args.output)


if __name__ == "__main__":
  main()
