#!/usr/bin/env bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -l gpu=true
#$ -l tmem=16G
#$ -l h_rt=04:30:00
# Select a GPU type and override resource defaults through qsub when needed.
set -euo pipefail

# Jobs already queued with the previous Beaker scripts still call this entry point.
if [[ ${1:-} == --beaker-smoke ]]; then
  export MEDAGENT_DATA_ROOT="${MEDAGENT_DATA_ROOT:-/SAN/ioo/HORIZON/howoon/data}"
  export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
  base="$MEDAGENT_DATA_ROOT/medical-agent-post-training"
  if [[ ${3:-} == a100_80 ]]; then
    python_bin="$base/sft-cu124-sm80-venv/bin/python"
  else
    python_bin="${MEDAGENT_SFT_PYTHON:-$base/sft-cu124-venv/bin/python}"
  fi
  exec "$python_bin" src/medagent/training/smoke.py "${2:?Select e3 or e4}" --beaker-job
fi

if [[ ${1:-} == e3 || ${1:-} == e4 ]]; then
  export MEDAGENT_REPO="${MEDAGENT_REPO:-${SGE_O_WORKDIR:-$PWD}}"
  export MEDAGENT_DATA_ROOT="${MEDAGENT_DATA_ROOT:-/SAN/ioo/HORIZON/howoon/data}"
  base="$MEDAGENT_DATA_ROOT/medical-agent-post-training"
  export MEDAGENT_SFT_PYTHON="${MEDAGENT_SFT_PYTHON:-$base/sft-cu124-sm61-venv/bin/python}"
  export SFT_DATA_DIR="${SFT_DATA_DIR:-$base/processed/sft-AsKYDav1/full}"
  export QWEN_MODEL_DIR="${QWEN_MODEL_DIR:-$base/model_cache/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e}"
  SFT_EXPERIMENT=$1
  SFT_RUN_ID="${SFT_RUN_ID:-${JOB_ID:?Submit with qsub or set SFT_RUN_ID}}"
fi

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
logs="$PWD/logs"
mkdir -p "$logs"
log_path="$logs/$action-$SFT_EXPERIMENT-$SFT_RUN_ID.log"
exec 3>&1 >> "$log_path" 2>&1
printf 'SFT log: %s\n' "$log_path" >&3
exec 3>&-
args=(--data-dir "$SFT_DATA_DIR" --model-dir "$QWEN_MODEL_DIR" --runs-dir "$base/runs" --run-id "$SFT_RUN_ID")
if [[ -n ${QWEN_MODEL_REPORT:-} ]]; then args+=(--model-report "$QWEN_MODEL_REPORT"); fi
case "$action" in
  smoke) exec bash scripts/smoke_test.sh "$SFT_EXPERIMENT" "${args[@]}" ;;
  train)
    if [[ -n ${SFT_RESUME:-} ]]; then args+=(--resume "$SFT_RESUME"); fi
    exec bash scripts/train_sft.sh train --config "${SFT_CONFIG:-$config}" "${args[@]}" ;;
  reload) exec bash scripts/train_sft.sh reload --config "${SFT_CONFIG:-$config}" "${args[@]}" ;;
esac
