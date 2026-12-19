#!/usr/bin/env bash
# Builds an optimized CUDA llama.cpp (llama-server, llama-bench) for Muse Glimmer 1.5 on RTX 4090 (sm_89).
#
# Base: ggml-org/llama.cpp @ $BASE (includes Glimmer 1.5 vision/video, PR #35153)
# Patches applied in order from ./patches:
#   0001: PR #35154 — --cache-type-k-swa / --cache-type-v-swa (hybrid Q4_1 global / F16 SWA KV)
#   0002: PR #31802 — fused quantized MMA FlashAttention dequantization (q8_0/q4_0/f8_e4m3)
#   0003: PR #35113 — per-row q4_1/q5_0/q5_1/bf16 KV fallback converter
#   0004: custom    — 16-byte-aligned fused Q4_1 MMA FlashAttention + AVX2 direct Top-K + clone guard
#
# Environment variables (all optional):
#   CUDA_ARCH=89       CUDA compute capability (89 = RTX 4090 / Ada; 86 = RTX 3090; 120 = RTX 5090)
#   USE_DOCKER=auto    auto = use native nvcc if present, else build in $IMAGE; 1 = force Docker; 0 = native
#   IMAGE=nvidia/cuda:13.2.1-devel-ubuntu24.04
#
# Output: llama.cpp/bin/{llama-server,llama-bench} (and llama.cpp/lib/ CUDA runtime libs for Docker builds).
set -euo pipefail

D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$D"

BASE="${BASE:-e922afc6e}"
CUDA_ARCH="${CUDA_ARCH:-89}"
USE_DOCKER="${USE_DOCKER:-auto}"
IMAGE="${IMAGE:-nvidia/cuda:13.2.1-devel-ubuntu24.04}"

mkdir -p llama.cpp/bin llama.cpp/lib

if [ ! -d llama.cpp/src/.git ]; then
  git clone --filter=blob:none https://github.com/ggml-org/llama.cpp llama.cpp/src
fi

git -C llama.cpp/src fetch -q https://github.com/ggml-org/llama.cpp master
git -C llama.cpp/src checkout -q -f -B glimmer-4090 "$BASE"
git -C llama.cpp/src clean -fd ggml/src/ggml-cuda/

for patch in "$D"/patches/*.patch; do
  echo "Applying $(basename "$patch")..."
  git -C llama.cpp/src apply "$patch"
done

if [ "$USE_DOCKER" = auto ]; then
  if command -v nvcc >/dev/null 2>&1; then
    USE_DOCKER=0
  else
    USE_DOCKER=1
  fi
fi

CMAKE_ARGS=(
  -DCMAKE_BUILD_TYPE=Release
  -DCMAKE_CXX_FLAGS="-O3 -march=native"
  -DGGML_CUDA=ON
  -DGGML_NATIVE=ON
  -DGGML_CUDA_FA_QUANTS="f16-f16;bf16-bf16;q4_0-q4_0;q8_0-q8_0;q4_1-q4_1"
  -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH"
  -DBUILD_SHARED_LIBS=OFF
  -DLLAMA_CURL=OFF
  -DLLAMA_BUILD_TESTS=OFF
)

if [ "$USE_DOCKER" = 1 ]; then
  echo "Building in Docker ($IMAGE) for sm_${CUDA_ARCH}..."
  docker run --rm -v "$D/llama.cpp:/work" -w /work/src "$IMAGE" bash -c '
    set -euo pipefail
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq && apt-get install -y -qq cmake git build-essential >/dev/null
    git config --global --add safe.directory /work/src
    cmake -S . -B /work/build \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_FLAGS="-O3 -march=native" \
      -DGGML_CUDA=ON -DGGML_NATIVE=ON \
      -DGGML_CUDA_FA_QUANTS="f16-f16;bf16-bf16;q4_0-q4_0;q8_0-q8_0;q4_1-q4_1" \
      -DCMAKE_CUDA_ARCHITECTURES="'"$CUDA_ARCH"'" \
      -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF
    cmake --build /work/build -j"$(nproc)" --target llama-server llama-bench
    cp -f /work/build/bin/llama-server /work/build/bin/llama-bench /work/bin/
    for lib in libcudart libcublas libcublasLt; do
      cp -Pf /usr/local/cuda/lib64/$lib.so* /work/lib/
    done
    chown -R '"$(id -u):$(id -g)"' /work
  '
else
  echo "Building natively with $(nvcc --version | tail -n 1) for sm_${CUDA_ARCH}..."
  cmake -S llama.cpp/src -B llama.cpp/build "${CMAKE_ARGS[@]}"
  cmake --build llama.cpp/build -j"$(nproc)" --target llama-server llama-bench
  cp -f llama.cpp/build/bin/llama-server llama.cpp/build/bin/llama-bench llama.cpp/bin/
fi

echo "Build complete: $D/llama.cpp/bin/llama-server"
