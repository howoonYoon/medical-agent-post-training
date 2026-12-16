#!/usr/bin/env bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -l gpu=true
#$ -l tmem=16G
#$ -l h_rt=05:30:00
set -euo pipefail

mode=${1:?Use smoke, full, grpo, audit or recovery-pilot}
case "$mode" in
  smoke|full|grpo|audit|recovery-pilot) ;;
  *) printf 'Use smoke, full, grpo, audit or recovery-pilot\n' >&2; exit 2 ;;
esac

cd "${MEDAGENT_REPO:-${SGE_O_WORKDIR:-$PWD}}"
base="${MEDAGENT_DATA_ROOT:-/SAN/ioo/HORIZON/howoon/data}/medical-agent-post-training"
export MEDAGENT_SFT_PYTHON="${MEDAGENT_SFT_PYTHON:-$base/sft-cu124-sm61-venv/bin/python}"
export HF_HOME="${HF_HOME:-$base/model_cache}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
prepared="${STEP2_FULL:-$base/processed/step2-6DppSwNZ/full}"
data="${SFT_DATA_DIR:-$base/processed/sft-AsKYDav1/full}"
model="${QWEN_MODEL_DIR:-$HF_HUB_CACHE/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e}"
e3_run="${EVAL_E3_RUN_ID:-8030032}"
e4_run="${EVAL_E4_RUN_ID:-8030033}"
baseline_id="${EVAL_BASELINE_ID:-$e3_run-$e4_run-greedy}"
eval_id=$baseline_id
eval_mode=$mode
extra=()
if [[ $mode == grpo || $mode == audit || $mode == recovery-pilot ]]; then
  eval_id="$baseline_id-grpo"
  eval_mode=full
  extra+=(--baseline-dir "$base/runs/validation/$baseline_id/full")
  if [[ $mode != audit ]]; then
    extra+=(--grpo-dir "${EVAL_GRPO_DIR:-$base/runs/grpo/$e4_run/train}")
  else
    extra+=(--audit-only)
  fi
  if [[ $mode == recovery-pilot ]]; then
    extra+=(--prior-grpo-dir "${EVAL_PRIOR_GRPO_DIR:-$base/runs/validation/$eval_id/full}"
            --recovery-dir "${EVAL_RECOVERY_DIR:-$base/runs/grpo/$e4_run/recovery-pilot}")
    eval_id="$baseline_id-recovery-pilot"
  fi
fi
eval_id="${EVAL_RUN_ID:-$eval_id}"
if [[ ! $eval_id =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$ || ! $baseline_id =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$ ]]; then
  printf 'Invalid EVAL_RUN_ID or EVAL_BASELINE_ID\n' >&2
  exit 2
fi
output="$base/runs/validation/$eval_id/$eval_mode"
args=(--mode "$eval_mode" --prepared-dir "$prepared" --data-dir "$data" --model-dir "$model" --runs-dir "$base/runs"
      --output-dir "$output" --e3-run-id "$e3_run" --e4-run-id "$e4_run"
      --time-budget-seconds "${EVAL_TIME_BUDGET_SECONDS:-15000}" "${extra[@]}")
if [[ -n ${QWEN_MODEL_REPORT:-} ]]; then args+=(--model-report "$QWEN_MODEL_REPORT"); fi
if [[ ${EVAL_PREFLIGHT:-0} == 1 ]]; then args+=(--preflight); fi
exec bash scripts/train_sft.sh evaluate "${args[@]}"
