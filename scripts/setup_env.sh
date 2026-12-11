#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
: "${MEDAGENT_DATA_ROOT:?Set MEDAGENT_DATA_ROOT to the SAN data root}"
base="$MEDAGENT_DATA_ROOT/medical-agent-post-training"
python_bin=${MEDAGENT_BOOTSTRAP_PYTHON:-python}
venv=${MEDAGENT_SFT_VENV:-$base/sft-cu124-venv}
"$python_bin" -c 'import platform,sys; assert (3,10) <= sys.version_info[:2] <= (3,13), "Use Python 3.10 to 3.13"; print(platform.python_version(), platform.libc_ver())'
mkdir -p "$base"
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-$base/pip_cache}
[[ -x "$venv/bin/python" ]] || "$python_bin" -m venv "$venv"
python_bin="$venv/bin/python"
bnb_version=0.48.2
bnb_wheel=${MEDAGENT_BNB_WHEEL:-}
if [[ ${MEDAGENT_BUILD_BNB:-0} == 1 ]]; then
  if [[ -n $bnb_wheel ]]; then
    printf 'Set either MEDAGENT_BUILD_BNB or MEDAGENT_BNB_WHEEL.\n' >&2
    exit 2
  fi
  for tool in git cmake nvcc; do
    if ! command -v "$tool" >/dev/null; then
      printf 'bitsandbytes source build requires %s on PATH. Load the site CUDA 12.4 toolchain and CMake >= 3.22.1.\n' "$tool" >&2
      exit 1
    fi
  done
  if ! nvcc --version | grep -E 'release 12\.4([,[:space:]]|$)' >/dev/null; then
    printf 'Use CUDA Toolkit 12.4 (nvcc), matching the pinned cu124 PyTorch runtime.\n' >&2
    exit 1
  fi
  arch=${MEDAGENT_BNB_COMPUTE_CAPABILITY:-86}
  if [[ ! $arch =~ ^[0-9]{2,3}(\;[0-9]{2,3})*$ ]]; then
    printf 'Use numeric CUDA compute capabilities such as 86 or 80;86.\n' >&2
    exit 2
  fi
  build=$(mktemp -d "$base/bnb-build-XXXXXXXX")
  source_dir=${MEDAGENT_BNB_SOURCE_DIR:-$build/source}
  if [[ -z ${MEDAGENT_BNB_SOURCE_DIR:-} ]]; then
    git clone --depth 1 --branch "$bnb_version" https://github.com/bitsandbytes-foundation/bitsandbytes.git "$source_dir"
  fi
  if ! revision=$(cd -- "$source_dir" && git rev-parse HEAD); then
    printf 'Could not read the bitsandbytes checkout revision.\n' >&2
    exit 1
  fi
  if [[ $revision != b48ecdb3c7fe7bc0c467a015177258b35dfbc3ce ]]; then
    printf 'Unexpected bitsandbytes source revision: %s\n' "$revision" >&2
    exit 1
  fi
  CMAKE_BUILD_PARALLEL_LEVEL=${CMAKE_BUILD_PARALLEL_LEVEL:-2} "$python_bin" -m pip wheel --no-deps --wheel-dir "$build/wheels" \
    --config-settings=cmake.define.COMPUTE_BACKEND=cuda --config-settings=cmake.define.CUDA_VERSION=124 \
    --config-settings="cmake.define.COMPUTE_CAPABILITY=$arch" "$source_dir"
  shopt -s nullglob
  wheels=("$build"/wheels/bitsandbytes-"$bnb_version"-*.whl)
  shopt -u nullglob
  if [[ ${#wheels[@]} -ne 1 ]]; then
    printf 'Expected one bitsandbytes wheel under %s/wheels.\n' "$build" >&2
    exit 1
  fi
  bnb_wheel=${wheels[0]}
fi

install_inputs=(-r "$repo/requirements-sft.lock")
if [[ -n $bnb_wheel ]]; then
  if [[ ! -f $bnb_wheel || ${bnb_wheel##*/} != bitsandbytes-"$bnb_version"-*.whl ]]; then
    printf 'MEDAGENT_BNB_WHEEL must be a local bitsandbytes %s wheel.\n' "$bnb_version" >&2
    exit 2
  fi
  "$python_bin" -c 'import sys, zipfile; z=zipfile.ZipFile(sys.argv[1]); sys.exit(0 if "bitsandbytes/libbitsandbytes_cuda124.so" in z.namelist() else "Wheel is missing the CUDA 12.4 bitsandbytes shared library")' "$bnb_wheel"
  printf 'Using bitsandbytes wheel %s\n' "$bnb_wheel"
  install_inputs+=("$bnb_wheel")
fi

"$python_bin" -m pip install --index-url https://download.pytorch.org/whl/cu124 'torch==2.6.0+cu124'
if ! "$python_bin" -m pip install --only-binary=:all: "${install_inputs[@]}"; then
  if [[ -z $bnb_wheel ]]; then
    printf 'If pip could not select bitsandbytes %s, check getconf GNU_LIBC_VERSION. The public Linux wheel needs glibc 2.24+. See the server runbook for MEDAGENT_BUILD_BNB=1.\n' "$bnb_version" >&2
  fi
  exit 1
fi
"$python_bin" -m pip check
"$python_bin" -m pip freeze > "$venv/installed.lock"
printf 'MEDAGENT_SFT_PYTHON=%s\n' "$python_bin"
