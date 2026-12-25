#!/bin/bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here/.."
export LC_ALL=C MACOSX_DEPLOYMENT_TARGET=10.9
export JOBS="${JOBS:-$(sysctl -n hw.ncpu)}"
unset SDKROOT CPATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH LIBRARY_PATH
export PYTHON3="${PYTHON3:-$(command -v python3)}"
export PATH=/usr/bin:/bin:/usr/sbin:/sbin
"$here/toolchain/bootstrap.sh"
tools="$here/toolchain/build"
export PATH="$tools/seed/bin:$tools/bin:$PATH"
cmake -S . -B build/mavericks -G Ninja \
    -DCMAKE_C_COMPILER="$tools/bin/static-runtime-cc" \
    -DCMAKE_CXX_COMPILER="$tools/bin/static-runtime-c++" \
    -DCMAKE_OSX_DEPLOYMENT_TARGET=10.9 -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PROJECT_llama.cpp_INCLUDE="$here/mavericks.cmake" \
    -DBUILD_SHARED_LIBS=OFF -DGGML_METAL=OFF -DGGML_OPENCL=OFF \
    -DGGML_OPENMP=OFF -DGGML_CCACHE=OFF -DGGML_NATIVE=OFF \
    -DLLAMA_OPENSSL=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF \
    "$@"
cmake --build build/mavericks -j "$JOBS" --target llama-app llama-simple llama-completion \
    llama-bench llama-quantize llama-cli llama-server test-backend-ops test-opencl-weights
