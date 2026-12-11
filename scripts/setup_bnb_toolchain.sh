#!/usr/bin/env bash
# Build the pinned bitsandbytes wheel with a private CUDA toolchain on older Linux hosts.
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
: "${MEDAGENT_DATA_ROOT:?Set MEDAGENT_DATA_ROOT to the SAN data root}"
base="$MEDAGENT_DATA_ROOT/medical-agent-post-training"
prefix=${MEDAGENT_BNB_TOOLCHAIN:-$base/bnb-cu124-toolchain}
venv=${MEDAGENT_SFT_VENV:-$base/sft-cu124-venv}
bootstrap=${MEDAGENT_BOOTSTRAP_PYTHON:-$(command -v python)}
conda_bin=${CONDA_EXE:-conda}
toolchain_lock="$repo/configs/bnb-cu124-linux-64.explicit.txt"

if [[ ! -d $prefix/conda-meta ]]; then
  if [[ -e $prefix || -L $prefix ]]; then
    printf 'Toolchain path exists without Conda metadata: %s\n' "$prefix" >&2
    exit 1
  fi
  if [[ $(uname -s) != Linux || $(uname -m) != x86_64 ]]; then
    printf 'The pinned bitsandbytes toolchain targets Linux x86_64.\n' >&2
    exit 1
  fi
  if [[ ! -r $toolchain_lock ]]; then
    printf 'Missing explicit Conda package list: %s\n' "$toolchain_lock" >&2
    exit 1
  fi
  mkdir -p "$(dirname -- "$prefix")"
  # @EXPLICIT keeps large channel indexes and dependency solving off the login node.
  CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-$base/conda_pkgs}" \
    "$conda_bin" create --yes --prefix "$prefix" --no-default-packages --file "$toolchain_lock"
fi

prefix=$(cd -- "$prefix" && pwd -P)
for binary in nvcc cmake x86_64-conda-linux-gnu-g++; do
  if [[ ! -x $prefix/bin/$binary ]]; then
    printf 'Toolchain is missing %s under %s/bin.\n' "$binary" "$prefix" >&2
    exit 1
  fi
done

PATH="$prefix/bin:$PATH" LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  CUDACXX="$prefix/bin/nvcc" CUDAToolkit_ROOT="$prefix" CMAKE_GENERATOR='Unix Makefiles' \
  CXX="$prefix/bin/x86_64-conda-linux-gnu-g++" CUDAHOSTCXX="$prefix/bin/x86_64-conda-linux-gnu-g++" \
  MEDAGENT_BOOTSTRAP_PYTHON="$bootstrap" MEDAGENT_SFT_VENV="$venv" MEDAGENT_BUILD_BNB=1 \
  bash "$repo/scripts/setup_env.sh"

printf '%s\n' "$prefix" > "$venv/bnb_toolchain.path"
