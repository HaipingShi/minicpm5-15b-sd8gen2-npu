#!/usr/bin/env bash
# Phase 1: 下载 openbmb/MiniCPM5-15B-A2.5B-GGUF（支持断点续传与可选 Q4_0 对照）。
# 用法:
#   bash 01_download_minicpm5.sh                  # 默认仅下载 Q4_K_M
#   QUANT=both bash 01_download_minicpm5.sh       # 同时下载 Q4_K_M 与 Q4_0
#   DRY_RUN=1 QUANT=both bash 01_download_minicpm5.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
MODEL_DIR="${MODEL_DIR:-${REPO_ROOT}/models}"
HF_REPO="${HF_REPO:-openbmb/MiniCPM5-15B-A2.5B-GGUF}"
HF_BASE="${HF_BASE:-https://huggingface.co/${HF_REPO}/resolve/main}"
QUANT="${QUANT:-Q4_K_M}"
DRY_RUN="${DRY_RUN:-0}"
ARIA2="${ARIA2:-$(command -v aria2c || echo /opt/homebrew/bin/aria2c)}"

mkdir -p "${MODEL_DIR}"

files=()
case "${QUANT}" in
  Q4_K_M) files=("MiniCPM5-15B-A2.5B-Q4_K_M.gguf") ;;
  Q4_0)   files=("MiniCPM5-15B-A2.5B-Q4_0.gguf") ;;
  both)   files=("MiniCPM5-15B-A2.5B-Q4_K_M.gguf" "MiniCPM5-15B-A2.5B-Q4_0.gguf") ;;
  *)
    echo "ERROR: unsupported QUANT='${QUANT}' (use Q4_K_M, Q4_0, or both)" >&2
    exit 1
    ;;
esac

download_one() {
  local fname="$1"
  local url="${HF_BASE}/${fname}"
  local out="${MODEL_DIR}/${fname}"

  echo "[$(date '+%Y-%m-%d %H:%M:%S')] Target: ${out}"
  echo "  URL: ${url}"
  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "  [dry-run] skipped download"
    return 0
  fi

  if [[ -x "${ARIA2}" ]]; then
    "${ARIA2}" -x 16 -s 16 -k 4M -c --file-allocation=none --summary-interval=10 \
      -d "${MODEL_DIR}" -o "${fname}" "${url}"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download "${HF_REPO}" "${fname}" --local-dir "${MODEL_DIR}"
  else
    echo "ERROR: neither aria2c nor huggingface-cli found." >&2
    exit 1
  fi

  if [[ ! -s "${out}" ]]; then
    echo "ERROR: downloaded file missing or empty: ${out}" >&2
    exit 1
  fi

  local bytes
  bytes="$(stat -f%z "${out}" 2>/dev/null || stat -c%s "${out}")"
  echo "[ok] ${fname}: ${bytes} bytes"
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "${out}" > "${out}.sha256"
    cat "${out}.sha256"
  elif command -v sha256sum >/dev/null 2>&1; then
    sha256sum "${out}" > "${out}.sha256"
    cat "${out}.sha256"
  fi
}

for f in "${files[@]}"; do
  download_one "${f}"
done

echo "[ok] completed. Verify exact Q4_0 availability on Hugging Face if 404 (otherwise quantize locally)."
