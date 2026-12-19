#!/usr/bin/env bash
# Phase 0: 隔离拉取支持 minicpm5_moe 的 llama.cpp，移植层切分补丁并交叉编译 arm64-android。
# 用法:
#   bash 00_rebase_and_build.sh checkout   # 拉取独立源码目录并尝试 git apply -3
#   bash 00_rebase_and_build.sh check      # 校验补丁反向可应用性及 minicpm5_moe 模型文件
#   bash 00_rebase_and_build.sh build      # Docker NDK 交叉编译 lib/*.so 与 llama-split
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
LLAMA_SPLIT_DIR="${LLAMA_SPLIT_DIR:-${REPO_ROOT}/../llama-split}"
PATCH_FILE="${PATCH_FILE:-${REPO_ROOT}/patches/llama-layer-split-minicpm5.patch}"
WORK_DIR="${WORK_DIR:-${REPO_ROOT}/work/llama.cpp-minicpm5}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/dist}"
LLAMA_REF="${LLAMA_REF:-79513e8}"
DOCKER_IMAGE="${DOCKER_IMAGE:-ghcr.io/snapdragon-toolchain/arm64-android:v0.8}"

ACTION="${1:-check}"

ensure_patch_file() {
  if [[ ! -f "${PATCH_FILE}" ]]; then
    echo "ERROR: patch file not found: ${PATCH_FILE}" >&2
    exit 1
  fi
}

cmd_checkout() {
  ensure_patch_file
  if [[ -d "${WORK_DIR}/.git" ]]; then
    echo "[info] existing checkout found at ${WORK_DIR}"
  else
    mkdir -p "$(dirname "${WORK_DIR}")"
    git clone https://github.com/ggml-org/llama.cpp.git "${WORK_DIR}"
  fi

  git -C "${WORK_DIR}" fetch origin "${LLAMA_REF}" --depth 1 || true
  git -C "${WORK_DIR}" checkout "${LLAMA_REF}"
  echo "[info] HEAD=$(git -C "${WORK_DIR}" rev-parse --short HEAD)"

  if ! grep -rn "minicpm5" "${WORK_DIR}/src/models" >/dev/null 2>&1; then
    echo "WARNING: current ref does not appear to contain minicpm5 model code under src/models/." >&2
    echo "         Set LLAMA_REF to a commit/tag that includes minicpm5_moe before proceeding." >&2
  fi

  echo "[info] applying ${PATCH_FILE} with --3way ..."
  if ! git -C "${WORK_DIR}" apply --3way "${PATCH_FILE}"; then
    echo "STOP: patch conflicts detected. Resolve conflicts in ${WORK_DIR}, then also add" >&2
    echo "      LLAMA_LAYER_SPLIT loop skipping in the minicpm5_moe model file under src/models/." >&2
    echo "      After verifying, export a clean diff to ${SCRIPT_DIR}/patches/llama-layer-split-minicpm5.patch." >&2
    exit 2
  fi
  echo "[ok] patch applied cleanly (still verify minicpm5_moe layer skipping manually)."
}

cmd_check() {
  ensure_patch_file
  if [[ ! -d "${WORK_DIR}/.git" ]]; then
    echo "ERROR: ${WORK_DIR} not found. Run: bash $0 checkout" >&2
    exit 1
  fi
  echo "[info] HEAD=$(git -C "${WORK_DIR}" rev-parse --short HEAD)"
  echo "[info] minicpm5 files under src/models/:"
  grep -rln "minicpm5" "${WORK_DIR}/src/models" || echo "  (none found)"
  echo "[info] checking LLAMA_LAYER_SPLIT references in src/models/:"
  grep -rln "LLAMA_LAYER_SPLIT\|ls_first\|ls_last" "${WORK_DIR}/src/models" || echo "  (none found)"
  echo "[info] checking reverse patch applicability:"
  if git -C "${WORK_DIR}" apply --reverse --check "${PATCH_FILE}" 2>/dev/null; then
    echo "[ok] patch matches current working tree"
  else
    echo "[note] working tree differs from base patch (expected after rebase/minicpm5_moe edits)."
    echo "       Export updated patch with: git -C '${WORK_DIR}' diff > '${SCRIPT_DIR}/patches/llama-layer-split-minicpm5.patch'"
  fi
}

cmd_build() {
  if [[ ! -d "${WORK_DIR}/.git" ]]; then
    echo "ERROR: ${WORK_DIR} not found. Run: bash $0 checkout" >&2
    exit 1
  fi
  if ! command -v docker >/dev/null 2>&1; then
    echo "ERROR: docker not found in PATH" >&2
    exit 1
  fi
  mkdir -p "${OUT_DIR}/lib" "${OUT_DIR}/bin"

  echo "[info] step 1/2: cross-compiling llama.cpp libs (arm64-android + Hexagon) via ${DOCKER_IMAGE}"
  docker run --rm --platform linux/amd64 \
    -v "${WORK_DIR}:/src" \
    -v "${OUT_DIR}:/out" \
    "${DOCKER_IMAGE}" bash -lc '
      set -euo pipefail
      cmake -G Ninja -S /src -B /tmp/build-arm64 \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_TOOLCHAIN_FILE=/opt/android-ndk-r29/build/cmake/android.toolchain.cmake \
        -DANDROID_ABI=arm64-v8a \
        -DANDROID_PLATFORM=android-28 \
        -DCMAKE_C_FLAGS="-march=armv8.7a+fp16+dotprod+i8mm -fvectorize -ffp-model=fast -fno-finite-math-only -D_GNU_SOURCE" \
        -DCMAKE_CXX_FLAGS="-march=armv8.7a+fp16+dotprod+i8mm -fvectorize -ffp-model=fast -fno-finite-math-only -D_GNU_SOURCE" \
        -DBUILD_SHARED_LIBS=ON \
        -DGGML_HEXAGON=ON \
        -DHEXAGON_SDK_ROOT="${HEXAGON_SDK_ROOT}" \
        -DHEXAGON_TOOLS_ROOT="${HEXAGON_TOOLS_ROOT}" \
        -DPREBUILT_LIB_DIR=android_aarch64 \
        -DGGML_OPENMP=OFF \
        -DGGML_LLAMAFILE=OFF \
        -DGGML_OPENCL=OFF \
        -DLLAMA_OPENSSL=OFF \
        -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_SERVER=OFF
      cmake --build /tmp/build-arm64 --target llama ggml ggml-base ggml-cpu ggml-hexagon htp-v73 -j"$(nproc)"
      find /tmp/build-arm64 -name "lib*.so*" -exec cp -f {} /out/lib/ \;
      mkdir -p /out/include
      cp -f /src/include/*.h /src/ggml/include/*.h /out/include/
    '

  echo "[info] step 2/2: cross-compiling llama-split driver against /out/include and /out/lib"
  docker run -i --rm --platform linux/amd64 \
    -v "${OUT_DIR}:/pkg:ro" \
    -v "${LLAMA_SPLIT_DIR}:/src:ro" \
    "${DOCKER_IMAGE}" bash -c '
      set -euo pipefail
      CC=/opt/android-ndk-r29/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android28-clang++
      "$CC" -O2 -std=c++17 /src/llama-split.cpp -I/src -I/pkg/include -L/pkg/lib \
        -lllama -lggml -lggml-base -ldl -o /tmp/llama-split
      base64 -w0 /tmp/llama-split
    ' < /dev/null | base64 -d > "${OUT_DIR}/bin/llama-split.new"
  chmod +x "${OUT_DIR}/bin/llama-split.new"
  mv "${OUT_DIR}/bin/llama-split.new" "${OUT_DIR}/bin/llama-split"

  echo "[ok] build artifacts:"
  ls -lh "${OUT_DIR}/bin/llama-split" "${OUT_DIR}/lib/"
}

case "${ACTION}" in
  checkout) cmd_checkout ;;
  check)    cmd_check ;;
  build)    cmd_build ;;
  *)
    echo "Usage: bash $0 {checkout|check|build}" >&2
    exit 1
    ;;
esac
