#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH="$repo/src${PYTHONPATH:+:$PYTHONPATH}"
exec "${MEDAGENT_SFT_PYTHON:-python}" "$repo/src/medagent/training/smoke.py" "$@"
