#!/usr/bin/env bash
# Matched current-build contact-geometry/command coverage diagnostic; no training.
set -euo pipefail
repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$repo_dir"
checkpoint=${1:-logs/rsl_rl/g1_velocity/2026-10-24_16-15-47/model_29999.pt}
device=${2:-cuda:0}
test -f "$checkpoint"
export UV_NO_SYNC=1
export UV_CACHE_DIR=${UV_CACHE_DIR:-"$repo_dir/artifacts/p10-safety-data/uv-cache"}
export MPLCONFIGDIR=${MPLCONFIGDIR:-"$repo_dir/artifacts/p10-safety-data/mpl-cache"}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-4}
mkdir -p artifacts/p10-safety-data
output=$(mktemp -d "$repo_dir/artifacts/p10-safety-data/support-comparison-XXXXXXXX")
cp -- "${BASH_SOURCE[0]}" "$output/launcher.sh"
cp -- scripts/benchmarks/measure_locomotion_command_response.py "$output/response-source.py"
cp -- scripts/benchmarks/evaluate_safe_velocity_closed_loop.py "$output/evaluator-source.py"
echo "Support comparison: $output"
errors=0
for support in scene plane; do
  for probe in forward020 forward030 forward050 reverse020 left020 right020 yawleft040 yawright040 brake020; do
    profile=constant
    vx=0; vy=0; wz=0
    case "$probe" in
      forward020) vx=0.2 ;;
      forward030) vx=0.3 ;;
      forward050) vx=0.5 ;;
      reverse020) vx=-0.2 ;;
      left020) vy=0.2 ;;
      right020) vy=-0.2 ;;
      yawleft040) wz=0.4 ;;
      yawright040) wz=-0.4 ;;
      brake020) profile=brake; vx=0.2 ;;
    esac
    name="$support-$probe-seed42"
    if uv run --no-sync python scripts/benchmarks/measure_locomotion_command_response.py \
      --checkpoint "$checkpoint" --profile "$profile" --command "$vx" "$vy" "$wz" \
      --support "$support" --seed 42 --device "$device" --output "$output/$name.json" \
      2>&1 | tee "$output/$name.log"; then
      echo "Recorded $name"
    else
      errors=$((errors + 1))
      echo "Execution error: $name; preserving report and continuing"
    fi
  done
done
echo "Reports: $output; execution errors: $errors. Inspect phase windows and stop reasons; no safety acceptance or training."
test "$errors" -eq 0
