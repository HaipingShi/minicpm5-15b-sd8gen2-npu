#!/system/bin/sh
# Phase 2: 手机端纯 CLI 冒烟脚本（不启动 HTTP 网关，不覆盖生产 /data/local/tmp/llama.cpp）。
# 推送后在设备上执行:
#   sh /data/local/tmp/llama-split-minicpm5/03_cli_smoke.sh \
#     /data/local/tmp/models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf "5,10,16,22" 1024 ".*output\.weight=htp"
set -eu

WORK_DIR="${WORK_DIR:-/data/local/tmp/llama-split-minicpm5}"
MODEL="${1:-/data/local/tmp/models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf}"
SPLIT="${2:-}"
CTX="${3:-1024}"
ROUTE="${4:-.*output\\.weight=htp}"
EMBD="${EMBD:-2048}"
BATCH="${BATCH:-64}"
SLOTS="${SLOTS:-1}"
N_PRED="${N_PRED:-32}"
THREADS="${THREADS:-4}"
PROMPT="${PROMPT:-The capital of France is}"
LOG_FILE="${WORK_DIR}/smoke_$(date +%Y%m%d_%H%M%S).log"

if [ ! -x "${WORK_DIR}/bin/llama-split" ]; then
  echo "ERROR: ${WORK_DIR}/bin/llama-split not found or not executable" >&2
  exit 1
fi
if [ ! -f "${MODEL}" ]; then
  echo "ERROR: model not found: ${MODEL}" >&2
  exit 1
fi
if [ -z "${SPLIT}" ]; then
  echo "Usage: sh $0 <model.gguf> <split_csv> [ctx] [route]" >&2
  exit 1
fi

cd "${WORK_DIR}"
export LD_LIBRARY_PATH=./lib
export ADSP_LIBRARY_PATH=./lib

echo "=== PRE-RUN MEMINFO ===" | tee "${LOG_FILE}"
grep -E "MemTotal|MemAvailable|SwapFree" /proc/meminfo | tee -a "${LOG_FILE}"
echo "MODEL=${MODEL} SPLIT=${SPLIT} CTX=${CTX} EMBD=${EMBD} BATCH=${BATCH} SLOTS=${SLOTS} ROUTE=${ROUTE}" | tee -a "${LOG_FILE}"

START_NS=$(date +%s%N 2>/dev/null || echo 0)
set +e
./bin/llama-split \
  -m "${MODEL}" \
  -p "${PROMPT}" \
  -c "${CTX}" \
  -n "${N_PRED}" \
  -t "${THREADS}" \
  --split "${SPLIT}" \
  --embd "${EMBD}" \
  --batch "${BATCH}" \
  --slots "${SLOTS}" \
  --route "${ROUTE}" \
  2>&1 | tee -a "${LOG_FILE}"
RC=$?
set -e
END_NS=$(date +%s%N 2>/dev/null || echo 0)

echo "=== POST-RUN SUMMARY ===" | tee -a "${LOG_FILE}"
grep -E "MemAvailable" /proc/meminfo | tee -a "${LOG_FILE}"
echo "EXIT_CODE=${RC}" | tee -a "${LOG_FILE}"
if [ "${START_NS}" != "0" ] && [ "${END_NS}" != "0" ]; then
  ELAPSED_MS=$(( (END_NS - START_NS) / 1000000 ))
  echo "WALL_MS=${ELAPSED_MS}" | tee -a "${LOG_FILE}"
fi

FASTRPC_ERR=$(grep -ci "fastrpc_mmap failed" "${LOG_FILE}" || true)
HEX_LINES=$(grep -ciE "ggml-hex|HTP0" "${LOG_FILE}" || true)
FALLBACK_LINES=$(grep -ciE "fallback|unsupported.*htp|cpu.*mul_mat_id" "${LOG_FILE}" || true)
echo "FASTRPC_MMAP_ERRORS=${FASTRPC_ERR}" | tee -a "${LOG_FILE}"
echo "HEXAGON_LOG_LINES=${HEX_LINES}" | tee -a "${LOG_FILE}"
echo "POSSIBLE_FALLBACK_LINES=${FALLBACK_LINES}" | tee -a "${LOG_FILE}"
echo "LOG_FILE=${LOG_FILE}"
exit "${RC}"
