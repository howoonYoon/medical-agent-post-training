#!/bin/bash
#$ -S /bin/bash
#$ -N sft-smoke-e3
#$ -cwd
#$ -j y
#$ -l gpu=true
#$ -l tmem=16G
#$ -l h_rt=01:00:00

set -euo pipefail
export MEDAGENT_DATA_ROOT="${MEDAGENT_DATA_ROOT:-/SAN/ioo/HORIZON/howoon/data}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
base="$MEDAGENT_DATA_ROOT/medical-agent-post-training"
"${MEDAGENT_SFT_PYTHON:-$base/sft-cu124-venv/bin/python}" src/medagent/training/smoke.py e3 --beaker-job
