#!/usr/bin/env bash
set -euo pipefail
repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$repo_dir"
checkpoint=${1:-logs/rsl_rl/g1_velocity/2026-10-24_16-15-47/model_29999.pt}
test -f "$checkpoint"
export UV_NO_SYNC=1
export UV_CACHE_DIR=${UV_CACHE_DIR:-"$repo_dir/artifacts/p10-safety-data/uv-cache"}
export MPLCONFIGDIR=${MPLCONFIGDIR:-"$repo_dir/artifacts/p10-safety-data/mpl-cache"}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
mkdir -p artifacts/p10-safety-data
output=$(mktemp -d "$repo_dir/artifacts/p10-safety-data/execution-outcome-pilot-XXXXXXXX")
cp -- "${BASH_SOURCE[0]}" "$output/launcher.sh"
cp -- scripts/benchmarks/collect_safe_velocity_execution_data.py "$output/collector-source.py"
cp -- scripts/benchmarks/evaluate_safe_velocity_closed_loop.py "$output/evaluator-source.py"
cp -- src/mjlab/tasks/depth_vision/outcomes.py "$output/outcomes-source.py"
echo "Execution-outcome pilot: $output"
errors=0
for scenario in free left_open both_open; do
  for seed in 0 1 2 3; do
    name="$scenario-seed$seed"
    if uv run --no-sync python scripts/benchmarks/collect_safe_velocity_execution_data.py \
      --checkpoint "$checkpoint" --scenario "$scenario" --seed "$seed" \
      --steps 300 --horizon-s 1 --device cuda:0 --output-dir "$output/$name" \
      2>&1 | tee "$output/$name.log"; then
      echo "Recorded $name"
    else
      errors=$((errors + 1))
      echo "Execution error: $name; preserving results and continuing"
    fi
  done
done
echo "Reports: $output; execution errors: $errors. Review coverage before training; no model fitting or safety acceptance."
test "$errors" -eq 0
