#!/usr/bin/env bash
# Build the video worker separately so its GGML cannot collide with llama.cpp.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
export ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
arch=${1:-}
if [[ -z "$arch" ]]; then
    echo "Usage: scripts/linux/build-video-hip.sh gfx1201" >&2
    exit 2
fi
python3 "$root/scripts/prepare-backends.py" --backend diffusion
cmake -S "$root/backends/stable-diffusion.cpp" -B "$root/build-video-hip" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$ROCM_PATH" \
    -DCMAKE_C_COMPILER="$ROCM_PATH/llvm/bin/clang" \
    -DCMAKE_CXX_COMPILER="$ROCM_PATH/llvm/bin/clang++" \
    -DCMAKE_HIP_COMPILER="$ROCM_PATH/llvm/bin/clang++" \
    -DCMAKE_HIP_ARCHITECTURES="$arch" -DGPU_TARGETS="$arch" \
    -DSD_HIPBLAS=ON -DSD_WEBP=ON -DSD_WEBM=ON \
    -DSD_SERVER_BUILD_FRONTEND=OFF -DSD_OPENSSL=OFF
cmake --build "$root/build-video-hip" --target sd-server sd-cli --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
