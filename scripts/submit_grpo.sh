#!/usr/bin/env bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -l gpu=true
#$ -l tmem=16G
#$ -l h_rt=05:30:00
set -euo pipefail

phase=${1:?Use pilot, train or recovery-pilot}
experiment=${2:-both}
episodes=180
generations=2
case "$phase" in
  pilot) steps=5; prompts=1; save_steps=1 ;;
  train) steps=25; prompts=6; save_steps=5 ;;
  recovery-pilot) steps=5; prompts=2; save_steps=1; episodes=96; generations=4; experiment=recovery-pilot ;;
  *) printf 'Use pilot, train or recovery-pilot\n' >&2; exit 2 ;;
esac

cd "${MEDAGENT_REPO:-${SGE_O_WORKDIR:-$PWD}}"
base="${MEDAGENT_DATA_ROOT:-/SAN/ioo/HORIZON/howoon/data}/medical-agent-post-training"
export MEDAGENT_SFT_PYTHON="${MEDAGENT_SFT_PYTHON:-$base/sft-cu124-sm61-venv/bin/python}"
export HF_HOME="${HF_HOME:-$base/model_cache}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
prepared="${STEP2_FULL:-$base/processed/step2-6DppSwNZ/full}"
data="${SFT_DATA_DIR:-$base/processed/sft-AsKYDav1/full}"
model="${QWEN_MODEL_DIR:-$HF_HUB_CACHE/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e}"
e4_run="${GRPO_E4_RUN_ID:-8030033}"
run_id="${GRPO_RUN_ID:-$e4_run}"
if [[ ! $run_id =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$ ]]; then
  printf 'Invalid GRPO_RUN_ID\n' >&2
  exit 2
fi
args=(--experiment "$experiment" --prepared-dir "$prepared" --data-dir "$data" --model-dir "$model"
      --runs-dir "$base/runs" --output-dir "$base/runs/grpo/$run_id/$phase" --e4-run-id "$e4_run"
      --steps "${GRPO_STEPS:-$steps}" --save-steps "${GRPO_SAVE_STEPS:-$save_steps}" --episodes "${GRPO_EPISODES:-$episodes}"
      --prompts-per-step "${GRPO_PROMPTS_PER_STEP:-$prompts}" --generations "${GRPO_GENERATIONS:-$generations}"
      --temperature "${GRPO_TEMPERATURE:-0.8}" --beta "${GRPO_BETA:-0.04}"
      --learning-rate "${GRPO_LEARNING_RATE:-5e-6}" --seed "${GRPO_SEED:-42}" --precision "${GRPO_PRECISION:-fp16}"
      --time-budget-seconds "${GRPO_TIME_BUDGET_SECONDS:-11700}")
if [[ -n ${QWEN_MODEL_REPORT:-} ]]; then args+=(--model-report "$QWEN_MODEL_REPORT"); fi
if [[ ${GRPO_PREFLIGHT:-0} == 1 ]]; then args+=(--preflight); fi
exec bash scripts/train_sft.sh grpo "${args[@]}"
