# MiniCPM5-15B-A2.5B on Snapdragon 8 Gen 2 (Hexagon v73)

Reproducible patch, scripts, and benchmark results for running OpenBMB's **`MiniCPM5-15B-A2.5B-Q4_K_M`** (`8.49 GiB` sparse MoE, 28 layers, 160 routed + 1 shared experts, Top-16) across **6 Hexagon `v73` FastRPC processes** via `llama-split` on a 24 GB Snapdragon 8 Gen 2 (`SM8550`, Realme GT5 `RMX3823`).

## Key Measured Results (`--split 5,9,14,19,24`)

| Metric | Value | Notes |
|---|---|---|
| Short-prompt Decode (`ctx=1024`) | **`14.68 ~ 15.95 t/s`** | All 6 stages `splits = 1`, `fastrpc_mmap failed = 0` |
| `lm_head` HTP vs CPU (`--route '.*output\.weight=htp'`) | **`+79%`** (`8.88 → 15.95 t/s`) | Avoids `splits = 11` host/DSP ping-pong in Stage F |
| Max Verified Context | **`32768`** (6-stage real fill) / **`131072`** (8-stage cold-start only) | 6-stage `32K` (`31,982` tok filled): **`424.16~424.54 s`**, **`76.02 t/s`** PP, **`8.07~8.16 t/s`** TG, single needle `CODE=7646` matched, `0` errors; 8-stage `128K` (`--split 4,7,10,13,17,21,25`): cold-start & 6-tok decode OK (`1883.81 MiB`, `4.37 GiB` `MemAvailable`), **full-batch fill aborts at Stage H (`AEE_EINTERRUPTED` / `0x0000002e`)** |
| Long Prefill (`2387` tok, `ctx=8192`) | **`~4.0×`** PP / **`2.27×`** TG vs `CPU_SINGLE` | `wall 35.90 s` vs `126.37 s` (`CPU_SINGLE`) / `221.20 s` (`CPU_6STAGE`) |
| Accuracy Check (`2387` tok recall) | `CPU_SINGLE`/`CPU_6STAGE`: **`K26=898`** / `HTP_6STAGE`: **`K26=971`** | Drift isolated to Hexagon `v73` path ([`ggml-org/llama.cpp#35209`](https://github.com/ggml-org/llama.cpp/issues/35209)) |

> **Scope note**: Real **6-stage `32K` full-batch fill** (`31,982` tokens, 50% depth single needle) is now verified end-to-end; it does **not** contradict [`ggml-org/llama.cpp#35209`](https://github.com/ggml-org/llama.cpp/issues/35209) (multi-distractor `K26=898 → 971` drift). On **8-stage `128K`**, both `--batch 64` (`512/31982` tok) and `--batch 16` (`128/974` tok) abort on Stage H with `dspqueue_read failed: 0x0000002e` (`AEE_EINTERRUPTED`). `Q4_0` comparison, 8-stage `64K` bisection, and operator-level bisection of `#35209` are not yet completed. Upstream PR: [`billtarr/llama-split#2`](https://github.com/billtarr/llama-split/pull/2).

## Repository Layout

```text
patches/llama-layer-split-minicpm5.patch   # Minimal llama.cpp@79513e8 patch (6 files, +195/-28)
scripts/
  00_rebase_and_build.sh                   # Checkout, apply patch, Docker NDK + htp-v73 build
  01_download_minicpm5.sh                  # Download openbmb/MiniCPM5-15B-A2.5B-GGUF
  02_plan_and_inspect.py                   # Inspect GGUF layer bytes & invoke plan_split.py
  03_cli_smoke.sh                          # On-device pure CLI smoke & fallback check
  04_bench_matrix.py                       # ADB matrix runner + GPT-2 BPE UTF-8 decoder
configs/matrix_p3*.json                    # Benchmark matrix definitions
results/                                   # Measured Markdown tables & sanitized split plan
docs/
  technical_report.md                      # Full Chinese engineering report & debugging notes
  pr_llama_split.md                        # Draft PR description for billtarr/llama-split
  issue_llama_cpp_hexagon.md               # Draft bug report for ggml-org/llama.cpp
```

## Quick Reproduce

Prerequisites: Docker (for `ghcr.io/snapdragon-toolchain/arm64-android:v0.8`), `adb`, Python 3, a local checkout of [`billtarr/llama-split`](https://github.com/billtarr/llama-split), and a Snapdragon 8 Gen 2 device with enough free RAM (`>12 GiB` available recommended).

```bash
export LLAMA_SPLIT_DIR=/path/to/llama-split

# 1. Checkout llama.cpp@79513e8, apply patch, cross-compile libs + htp-v73 + llama-split
bash scripts/00_rebase_and_build.sh checkout
bash scripts/00_rebase_and_build.sh build

# 2. Download model and plan splits
QUANT=Q4_K_M bash scripts/01_download_minicpm5.sh
PYTHONPATH=work/llama.cpp-minicpm5/gguf-py python3 scripts/02_plan_and_inspect.py \
  models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf --plan-split "$LLAMA_SPLIT_DIR/plan_split.py" \
  --out-json results/plan_q4km_summary.json

# 3. Push isolated runtime (skip libc++_shared.so; use the ROM copy in /system_ext/lib64)
adb shell "mkdir -p /data/local/tmp/llama-split-minicpm5/bin /data/local/tmp/llama-split-minicpm5/lib /data/local/tmp/models"
adb push dist/bin/llama-split /data/local/tmp/llama-split-minicpm5/bin/
for so in libllama.so libggml.so libggml-base.so libggml-cpu.so libggml-hexagon.so libggml-htp-v73.so; do
  adb push "dist/lib/${so}" "/data/local/tmp/llama-split-minicpm5/lib/${so}"
done
adb push scripts/03_cli_smoke.sh /data/local/tmp/llama-split-minicpm5/
adb push models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf /data/local/tmp/models/

# 4. Run smoke test and benchmark matrix
adb shell "su -c 'sh /data/local/tmp/llama-split-minicpm5/03_cli_smoke.sh /data/local/tmp/models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf 5,9,14,19,24 1024 \".*output\\\\.weight=htp\"'"
PYTHONPATH=work/llama.cpp-minicpm5/gguf-py python3 scripts/04_bench_matrix.py \
  --config configs/matrix_p3.json --gguf-local models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf \
  --out-dir results
```

## License

Scripts, configs, and docs in this repository are provided under the MIT License; the patch targets `ggml-org/llama.cpp` (MIT). Model weights are not included and remain governed by `openbmb/MiniCPM5-15B-A2.5B-GGUF`.
