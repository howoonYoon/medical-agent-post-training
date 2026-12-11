#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
: "${MEDAGENT_DATA_ROOT:?Set MEDAGENT_DATA_ROOT to the SAN data root}"
base="$MEDAGENT_DATA_ROOT/medical-agent-post-training"
python_bin=${MEDAGENT_BOOTSTRAP_PYTHON:-python}
venv=${MEDAGENT_SFT_VENV:-$base/sft-cu124-venv}
"$python_bin" -c 'import platform,sys; assert (3,10) <= sys.version_info[:2] <= (3,13), "Use Python 3.10–3.13"; print(platform.python_version(), platform.libc_ver())'
mkdir -p "$base"
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-$base/pip_cache}
[[ -x "$venv/bin/python" ]] || "$python_bin" -m venv "$venv"
python_bin="$venv/bin/python"
"$python_bin" -m pip install --index-url https://download.pytorch.org/whl/cu124 'torch==2.6.0+cu124'
"$python_bin" -m pip install -r "$repo/requirements-sft.lock"
"$python_bin" -m pip check
"$python_bin" -m pip freeze > "$venv/installed.lock"
printf 'MEDAGENT_SFT_PYTHON=%s\n' "$python_bin"
