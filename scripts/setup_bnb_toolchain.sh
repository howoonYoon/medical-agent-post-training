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
cuda_channel=nvidia/label/cuda-12.4.1

if [[ ! -d $prefix/conda-meta ]]; then
  if [[ -e $prefix || -L $prefix ]]; then
    printf 'Toolchain path exists without Conda metadata: %s\n' "$prefix" >&2
    exit 1
  fi
  mkdir -p "$(dirname -- "$prefix")"
  "$conda_bin" create --yes --prefix "$prefix" --override-channels --strict-channel-priority --no-default-packages \
    -c "$cuda_channel" -c conda-forge \
    'cuda-nvcc=12.4.131' 'cuda-cudart-dev=12.4.127' 'cuda-driver-dev=12.4.127' \
    'libcublas-dev=12.4.5.8' 'libcusparse-dev=12.3.1.170' 'libnvjitlink=12.4.127' \
    'gxx_linux-64=11.4.0' 'sysroot_linux-64=2.17' 'cmake=3.31.8' make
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
