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
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-$base/conda_pkgs}"

if [[ ! -r $toolchain_lock ]]; then
  printf 'Missing explicit Conda package list: %s\n' "$toolchain_lock" >&2
  exit 1
fi
mkdir -p "$base"

if [[ ! -d $prefix/conda-meta ]]; then
  if [[ -e $prefix || -L $prefix ]]; then
    printf 'Toolchain path exists without Conda metadata: %s\n' "$prefix" >&2
    exit 1
  fi
  if [[ $(uname -s) != Linux || $(uname -m) != x86_64 ]]; then
    printf 'The pinned bitsandbytes toolchain targets Linux x86_64.\n' >&2
    exit 1
  fi
  mkdir -p "$(dirname -- "$prefix")"
  # @EXPLICIT keeps large channel indexes and dependency solving off the login node.
  "$conda_bin" create --yes --prefix "$prefix" --no-default-packages --file "$toolchain_lock"
elif [[ ! -s $prefix/lib/libcudadevrt.a || ! -s $prefix/lib/libcudart_static.a ]]; then
  # Older copies of this toolchain lack the archives needed by nvcc's compiler check.
  static_package=$(grep -E '/cuda-cudart-static-[0-9]+\.[0-9]+\.[0-9]+-[0-9]+\.tar\.bz2#[0-9a-f]{32}$' "$toolchain_lock")
  static_lock=$(mktemp "$base/bnb-cudart-static-XXXXXXXX")
  trap 'rm -f -- "$static_lock"' EXIT
  printf '@EXPLICIT\n%s\n' "$static_package" > "$static_lock"
  "$conda_bin" install --yes --prefix "$prefix" --file "$static_lock"
fi

if [[ ! -s $prefix/lib/libcudadevrt.a || ! -s $prefix/lib/libcudart_static.a ]]; then
  printf 'Missing CUDA static runtime libraries in %s/lib.\n' "$prefix" >&2
  exit 1
fi

prefix=$(cd -- "$prefix" && pwd -P)
for binary in nvcc cmake x86_64-conda-linux-gnu-g++; do
  if [[ ! -x $prefix/bin/$binary ]]; then
    printf 'Toolchain is missing %s under %s/bin.\n' "$binary" "$prefix" >&2
    exit 1
  fi
done

build_bnb=1
if [[ -n ${MEDAGENT_BNB_WHEEL:-} ]]; then
  build_bnb=0
fi
PATH="$prefix/bin:$PATH" LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  CUDACXX="$prefix/bin/nvcc" CUDAToolkit_ROOT="$prefix" CMAKE_GENERATOR='Unix Makefiles' \
  CXX="$prefix/bin/x86_64-conda-linux-gnu-g++" CUDAHOSTCXX="$prefix/bin/x86_64-conda-linux-gnu-g++" \
  MEDAGENT_BOOTSTRAP_PYTHON="$bootstrap" MEDAGENT_SFT_VENV="$venv" MEDAGENT_BUILD_BNB="$build_bnb" \
  bash "$repo/scripts/setup_env.sh"

printf '%s\n' "$prefix" > "$venv/bnb_toolchain.path"
