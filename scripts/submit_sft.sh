#!/usr/bin/env bash
# Batch payload template. Add the site's verified scheduler directives here.
# Request one GPU (16 GB), a walltime of 03:30:00, and the site's GPU queue/resources.
# Export the run variables using the site's verified submission mechanism.
set -euo pipefail

: "${MEDAGENT_DATA_ROOT:?Set the SAN data root}"
: "${MEDAGENT_SFT_PYTHON:?Set the absolute Python from the SFT environment}"
: "${SFT_DATA_DIR:?Set the verified Step 5 output directory}"
: "${QWEN_MODEL_DIR:?Set the verified Step 1 snapshot path}"
: "${SFT_EXPERIMENT:?Select e3 or e4}"
: "${SFT_RUN_ID:?Set the run ID}"
repo=${MEDAGENT_REPO:-$HOME/medical-agent-post-training}
cd "$repo"
base="$MEDAGENT_DATA_ROOT/medical-agent-post-training"
export HF_HOME=${HF_HOME:-$base/model_cache}
export HF_HUB_CACHE=${HF_HUB_CACHE:-$HF_HOME/hub}
export HF_XET_CACHE=${HF_XET_CACHE:-$HF_HOME/xet}
case "$SFT_EXPERIMENT" in
  e3) config=configs/clean_sft.yaml ;;
  e4) config=configs/failure_sft.yaml ;;
  *) printf 'SFT_EXPERIMENT must be e3 or e4\n' >&2; exit 2 ;;
esac
if [[ ! $SFT_RUN_ID =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$ ]]; then
  printf 'Invalid SFT_RUN_ID\n' >&2; exit 2
fi
action=${SFT_ACTION:-train}
case "$action" in
  smoke|train|reload) ;;
  *) printf 'SFT_ACTION must be smoke, train or reload\n' >&2; exit 2 ;;
esac
logs="$base/runs/logs"
mkdir -p "$logs"
exec >> "$logs/$action-$SFT_EXPERIMENT-$SFT_RUN_ID.log" 2>&1
args=(--data-dir "$SFT_DATA_DIR" --model-dir "$QWEN_MODEL_DIR" --runs-dir "$base/runs" --run-id "$SFT_RUN_ID")
if [[ -n ${QWEN_MODEL_REPORT:-} ]]; then args+=(--model-report "$QWEN_MODEL_REPORT"); fi
case "$action" in
  smoke) exec bash scripts/smoke_test.sh "$SFT_EXPERIMENT" "${args[@]}" ;;
  train)
    if [[ -n ${SFT_RESUME:-} ]]; then args+=(--resume "$SFT_RESUME"); fi
    exec bash scripts/train_sft.sh train --config "${SFT_CONFIG:-$config}" "${args[@]}" ;;
  reload) exec bash scripts/train_sft.sh reload --config "${SFT_CONFIG:-$config}" "${args[@]}" ;;
esac
