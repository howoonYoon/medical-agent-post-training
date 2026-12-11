#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
: "${1:?Usage: smoke_test.sh e3|e4 --data-dir ... --model-dir ... --runs-dir ... --run-id ...}"
experiment=$1
shift
args=(--config "$repo/configs/smoke_sft.yaml" --experiment "$experiment" --smoke "$@")
pause_step=${MEDAGENT_SMOKE_PAUSE_STEP:-3}
exit_code=0
bash "$repo/scripts/train_sft.sh" train "${args[@]}" --stop-after-step "$pause_step" || exit_code=$?
if [[ $exit_code -ne 75 ]]; then
  printf 'Smoke phase 1 failed to pause at checkpoint step %s (exit %s).\n' "$pause_step" "$exit_code" >&2
  if [[ $exit_code -eq 0 ]]; then exit 1; fi
  exit "$exit_code"
fi
exec bash "$repo/scripts/train_sft.sh" train "${args[@]}" --resume auto --expect-resume-step "$pause_step"
