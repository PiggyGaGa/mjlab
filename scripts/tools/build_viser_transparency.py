"""Build/install the Viser client fix for transparent meshes over Gaussian splats.

uv run scripts/tools/build_viser_transparency.py

Requires Node.js >=24 and npm. Re-run after reinstalling/upgrading Viser.
Only the active environment's browser bundle is replaced; Python APIs stay intact.
"""

import argparse
import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path

import viser


def patch_redundant_splat_sorts(source: str) -> str:
  """Reuse interactive sort results only for bit-identical depth-sort inputs."""
  anchors = {
    "  const prevVisiblesRef = React.useRef<boolean[]>([]);": (
      "  const prevVisiblesRef = React.useRef<boolean[]>([]);\n"
      "  // mjlab: cache sort inputs, not full screen-space transforms.\n"
      "  const prevSortDepthRef = React.useRef<Float32Array>(new Float32Array(0));\n"
      "  const prevSortBufferVersionRef = React.useRef<number>(-1);"
    ),
    "      if (groupsMovedWrtCam) {\n        // Gaussians need to be re-sorted.": (
      "      const sortInputsChanged =\n"
      "        prevSortBufferVersionRef.current !== currentBufferVersionRef.current ||\n"
      "        prevSortDepthRef.current.length !== Tz_camera_groups.length ||\n"
      "        !Tz_camera_groups.every((v, i) => v === prevSortDepthRef.current[i]);\n"
      "      if (groupsMovedWrtCam && (blockingSort || sortInputsChanged)) {\n"
      "        // Identical depth inputs give the same order; keep drawing every frame."
    ),
    "      if (groupsMovedWrtCam || visibilitiesChanged) {": (
      "      if (groupsMovedWrtCam && (blockingSort || sortInputsChanged)) {\n"
      "        prevSortDepthRef.current = Tz_camera_groups.slice();\n"
      "        prevSortBufferVersionRef.current = currentBufferVersionRef.current;\n"
      "      }\n"
      "      if (groupsMovedWrtCam || visibilitiesChanged) {"
    ),
  }
  if "mjlab: cache sort inputs" in source or any(
    source.count(anchor) != 1 for anchor in anchors
  ):
    raise RuntimeError("Unsupported or already patched Viser Gaussian sort source")
  for anchor, replacement in anchors.items():
    source = source.replace(anchor, replacement)
  return source


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--reuse-identical-splat-sorts",
    action="store_true",
    help="Also skip redundant interactive sorts with identical depth inputs",
  )
  parser.add_argument(
    "--check", action="store_true", help="Check source compatibility only"
  )
  args = parser.parse_args()
  client = Path(viser.__file__).resolve().parent / "client"
  source_path = Path("src/Splatting/GaussianSplats.tsx")
  source = (client / source_path).read_text()
  original = "renderOrder={10000.0 /*Generally, we want to render last.*/}"
  replacement = (
    "renderOrder={-10000.0 /*Before transparent meshes, after opaque meshes.*/}"
  )
  if source.count(original) != 1:
    raise RuntimeError(
      f"Unsupported Viser {viser.__version__}: Gaussian render stage changed. "
      "Review the client source before adapting this patch."
    )
  patched = source.replace(original, replacement)
  if args.reuse_identical_splat_sorts:
    patched = patch_redundant_splat_sorts(patched)
  if args.check:
    print(f"Viser {viser.__version__} source is compatible; no files changed.")
    return
  npm = shutil.which("npm")
  if npm is None:
    raise RuntimeError("Node.js >=24 and npm are required to build the Viser client")
  with tempfile.TemporaryDirectory(prefix="mjlab-viser-") as work:
    build_root = Path(work) / "client"
    shutil.copytree(
      client,
      build_root,
      ignore=shutil.ignore_patterns("node_modules", "build", ".git"),
    )
    (build_root / source_path).write_text(patched)
    subprocess.run(
      [npm, "ci", "--cache", str(Path(work) / "npm-cache"), "--no-audit"],
      cwd=build_root,
      check=True,
    )
    subprocess.run([npm, "run", "build"], cwd=build_root, check=True)
    built = build_root / "build/index.html"
    # Viser serves a single-file client bundle. Replace atomically after building.
    destination = client / "build/index.html"
    if args.reuse_identical_splat_sorts:
      backup = destination.with_suffix(".before-sort-reuse.html")
      if backup.exists():
        raise FileExistsError(
          f"Preserve or restore the existing backup first: {backup}"
        )
      shutil.copyfile(destination, backup)
      print(f"Original browser bundle saved to: {backup}")
    staged = destination.with_suffix(".mjlab.tmp")
    shutil.copyfile(built, staged)
    staged.replace(destination)
  print(f"Installed Viser {viser.__version__} transparency client: {destination}")
  print(f"Bundle SHA256: {hashlib.sha256(destination.read_bytes()).hexdigest()}")
  print("Restart the viewer and reload the browser page to use the new bundle.")


if __name__ == "__main__":
  main()
