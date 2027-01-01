#!/usr/bin/env bash
# Build INTELLECT-4 for RTX PRO 6000 Blackwell (default) or H100 Hopper.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
rev=165d8a2fefaffe02335ca2c98a225c6b1158b04a
work=${1:-"$here/out"}
mode=${2:-all}
arch=${CUDA_ARCH:-120}
case "$arch" in
    120|90) ;;
    *) echo "CUDA_ARCH must be 120 (Blackwell) or 90 (Hopper)" >&2; exit 2 ;;
esac
case "$mode" in
    all|prepare|compile) ;;
    *) echo "usage: $0 [directory [prepare|compile]]" >&2; exit 2 ;;
esac
mkdir -p "$work"
cd "$work"
if [[ "$mode" != compile ]]; then
    # Never apply the graph edits to the operator's own checkout.
    mkdir upstream
    repo=${LLAMA_CPP_REPO:-}
    if [[ -z "$repo" ]]; then
        repo=$PWD/source.git
        git init -q --bare "$repo"
        git -C "$repo" fetch --depth=1 https://github.com/ggml-org/llama.cpp.git "$rev"
    fi
    git -C "$repo" archive "$rev" CMakeLists.txt LICENSE cmake ggml src include \
        common vendor tools/CMakeLists.txt convert_hf_to_gguf.py | tar -xf - -C upstream
    python3 "$here/patch_llama_gpu.py" upstream "$here/gpu_trace_daemon.cpp"
    # Keep llama.cpp's optional tools off. Register only this target.
    printf 'add_subdirectory(tools/i4-gpu-daemon)\n' >> upstream/CMakeLists.txt
    printf '%s\n' "$rev" > revision
    if [[ "$mode" == prepare ]]; then exit 0; fi
fi
[[ "$(cat revision)" == "$rev" ]]
cmp "$here/gpu_trace_daemon.cpp" upstream/tools/i4-gpu-daemon/gpu_trace_daemon.cpp
cmp "$here/observe.hpp" upstream/tools/i4-gpu-daemon/observe.hpp
cmake -S upstream -B build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="${arch}-real" \
    -DGGML_CUDA=ON -DGGML_NATIVE=OFF -DGGML_CUDA_NCCL=OFF -DGGML_CUDA_GRAPHS=ON \
    -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF \
    -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_MTMD=OFF \
    -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF
cmake --build build --target i4-gpu-daemon --parallel "${JOBS:-7}"
daemon=i4-gpu-daemon-sm${arch}
install -m 755 build/bin/i4-gpu-daemon "$daemon"
sha256sum "$daemon" | tee "$daemon.sha256"
