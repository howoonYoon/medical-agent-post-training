#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo"
export PYTHONPATH="$repo/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python_bin=${MEDAGENT_SFT_PYTHON:-python}
python_dir=$(dirname -- "$(command -v "$python_bin")")
toolchain_record="$python_dir/../bnb_toolchain.path"
if [[ -f $toolchain_record ]]; then
  IFS= read -r toolchain < "$toolchain_record"
  if [[ -z $toolchain || ! -d $toolchain/lib ]]; then
    printf 'The configured bitsandbytes toolchain library directory is missing.\n' >&2
    exit 1
  fi
  export LD_LIBRARY_PATH="$toolchain/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
if [[ $# -eq 0 || $1 == -* ]]; then set -- train "$@"; fi
case "$1" in
  evaluate) shift; exec "$python_bin" -m medagent.evaluation.validation "$@" ;;
  grpo) shift; exec "$python_bin" -m medagent.training.grpo "$@" ;;
esac
exec "$python_bin" -m medagent.training.sft "$@"
