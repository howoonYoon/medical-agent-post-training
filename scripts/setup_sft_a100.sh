#!/bin/bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export MEDAGENT_DATA_ROOT="${MEDAGENT_DATA_ROOT:-/SAN/ioo/HORIZON/howoon/data}"
base="$MEDAGENT_DATA_ROOT/medical-agent-post-training"
bootstrap_python=${MEDAGENT_BOOTSTRAP_PYTHON:-$base/sft-cu124-venv/bin/python}

MEDAGENT_BOOTSTRAP_PYTHON="$bootstrap_python" \
  MEDAGENT_SFT_VENV="$base/sft-cu124-sm80-venv" \
  MEDAGENT_BNB_COMPUTE_CAPABILITY=80 MEDAGENT_BNB_WHEEL= \
  exec bash "$repo/scripts/setup_bnb_toolchain.sh"
