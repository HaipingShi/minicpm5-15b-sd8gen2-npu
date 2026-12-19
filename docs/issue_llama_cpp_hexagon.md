# Draft Issue for `ggml-org/llama.cpp`

**Target Repository**: `ggml-org/llama.cpp`  
**Suggested Title**: `Eval bug: [ggml-hexagon] Accuracy drift on long-context recall (2387 tokens) for MiniCPM5-15B-A2.5B Q4_K_M on Hexagon v73 (SM8550)`

---

### Name and Version

- **Commit**: `ggml-org/llama.cpp@79513e8` (`models : apply the attention output gate to the strided view, drop the cont (#35118)`)
- **Build toolchain**: `ghcr.io/snapdragon-toolchain/arm64-android:v0.8` (Android NDK `r29`, Hexagon SDK `6.7.0.0`, `PREBUILT_LIB_DIR=android_aarch64`, `ANDROID_PLATFORM=android-28`, `GGML_HEXAGON=ON`, `GGML_OPENCL=OFF`, `GGML_OPENMP=OFF`, `GGML_LLAMAFILE=OFF`, `LLAMA_OPENSSL=OFF`, `-march=armv8.7a+fp16+dotprod+i8mm`)
- **HTP skel**: `libggml-htp-v73.so` compiled from the same `79513e8` tree (with SWIV section)

### Operating systems

Other? (Android / arm64-v8a)

### GGML backends

Hexagon

### Hardware

Realme GT5 240W (`RMX3823`), Snapdragon 8 Gen 2 (`SM8550` / Hexagon `v73`), 24 GB LPDDR5X

### Models

`openbmb/MiniCPM5-15B-A2.5B-GGUF` — `MiniCPM5-15B-A2.5B-Q4_K_M.gguf`
- Size: `9,115,883,936` bytes (`8.49 GiB`)
- SHA256: `658e7b698a9ad0a7bd061b9a676a48c5c6acc0cf8bb98e327d6b3c8b306cf523`
- Architecture: `minicpm5_moe` (28 layers: layer 0 dense, layers 1–27 MoE with 160 routed + 1 shared expert, Top-16, `n_embd=2048`, `head_count=32`, `head_count_kv=2`, `head_dim=128`)

### Problem description & steps to reproduce

On Snapdragon 8 Gen 2 (`SM8550` / Hexagon `v73`), running `MiniCPM5-15B-A2.5B-Q4_K_M.gguf` on `HTP0` produces accurate recall on a `676`-token structured prompt (`K07=511`), but exhibits a deterministic value drift on a `2387`-token prompt with the same structure: returning **`K26=971`** instead of **`K26=898`**.

Because `8.49 GiB` exceeds the `v73` per-process ~`2048 MiB` FastRPC VA window, `HTP0` execution uses a 6-stage multi-process layer split (`llama-split`). To rule out the split/hidden-state handoff itself, we also ran the **exact same 6-stage split on CPU only**, and both `CPU_SINGLE` and `CPU_6STAGE` produced the **exact same 32 token IDs**, accurately returning **`K26=898`**.

#### Controlled 3-Way Comparison (`ctx=8192`, `n_pred=31~32`, `temp=0.0`, `batch=64`)

The prompt consists of 26 indexed Chinese/English technical records (`[段落01]` .. `[段落26]`), each carrying a tag `K{i:02d}={i*73%1000:03d}` (so `[段落07]` has `K07=511` and `[段落26]` has `K26=898`), wrapped in the model's ChatML non-thinking template (`<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`). Total prompt length: **`2387` tokens** (38 chunked prefill batches of 64).

| Mode | Split | Route / Backend | `Wall` | `PP` (t/s) | `TG` (t/s) | Recalled Value (Expected `K26=898`) |
|---|---|---|---|---|---|---|
| `CPU_SINGLE` | none | CPU (4 threads) | `126.37 s` | `22.80` | `6.36` | **`K26=898` (exact)** |
| `CPU_6STAGE` | `5,9,14,19,24` | CPU (4 threads; `model_mib=0.0, kv_mib=0.0`) | `221.20 s` | Stage A `12.57` | `5.53` | **`K26=898` (exact)** |
| `HTP_6STAGE` | `5,9,14,19,24` | `HTP0` + `.*output\.weight=htp` (`splits=1` per stage) | `35.90 s` (mean of 2 runs) | Stage A `104.98` (e2e ~`90.6`) | `14.41` | **`K26=971` (drift, reproducible 2/2)** |

Notably, `971 == (27 * 73) % 1000`, which looks like a small attention/precision shift rather than random garbage. All 6 stages logged `splits = 1` and `0` `fastrpc_mmap failed` errors (peak `HTP0` at `ctx=8192`: Stage D & E `1730.58 MiB`).

#### Additional Observations

- On the shorter **7-block (`676` tokens)** version of the exact same prompt template, `HTP_6STAGE` accurately returned **`K07=511`**.
- On a short logic prompt (`"第47天/第47天"`), `HTP_6STAGE` matched `CPU_SINGLE` at both `ctx=1024` and `ctx=32768`.
- On a C `SPSC` ring-buffer coding prompt (`n_pred=256`, `ctx=1024`), `CPU_SINGLE` kept `head` (producer) / `tail` (consumer) consistent, whereas `HTP_6STAGE` flipped `tail`/`head` roles between the struct comment and `spsc_push()` body (both truncated before `__atomic_store_n`).
- Note on `llama-completion`: because `MiniCPM5-15B-A2.5B-Q4_K_M.gguf` (`8.49 GiB`) cannot fit inside a single Hexagon `v73` FastRPC VA window (~`2048 MiB`), single-process `llama-completion` on `HTP0` cannot load the full model. That is why we reproduced it via the minimal 6-stage `llama-split` patch and controlled against `CPU_6STAGE`.

#### Reproduction Steps

Scripts, minimal patch, and configs to reproduce all three runs are available at https://github.com/HaipingShi/minicpm5-15b-sd8gen2-npu :
- Patch: `patches/llama-layer-split-minicpm5.patch` (6 files, `+195/-28` on `79513e8`)
- Configs: `configs/matrix_p3.json` (`htp_prefill_2048`), `configs/matrix_p3_followup.json` (`cpu_single_prefill_2048`), `configs/matrix_p3_cpu6_2048.json` (`cpu_split_prefill_2048`)
- Runner: `scripts/04_bench_matrix.py`

#### Open Questions

- Have maintainers seen similar long-context drift on `v73` with `Q4_K_M` MoE (`MUL_MAT_ID`) or `FLASH_ATTN_EXT` / HMX FP16 accumulation?
- Is there a recommended env flag or op-level trace option (`GGML_HEXAGON_OPTRACE` / disabling HMX for specific ops) to quickly bisect whether this originates in attention, MoE gating/matmul, or `Q4_K_M` dequantization? I can run targeted follow-up tests on `SM8550` (`v73`) and report back.

### First Bad Commit

Not bisected yet; observed on `79513e8` (`minicpm5_moe` support was merged via PR #32644 / `886773f`).

### Relevant log output

<details>
<summary>Logs</summary>

```console
=== cpu_single_prefill_2048 (n_prompt=2387, n_gen=32, ctx=8192, rc=0) ===
pp_ms=104636.3  pp_tps=22.8  tg_tps=6.36  wall_s=126.365
token_ids=[130063, 7766, 40905, 1649, 80, 106445, 1061, 82, 1519, 367, 4971, 4669, 81246, 62813, 519, 653, 1061, 50, 18889, 396, 130073, 130073, 8, 220, 2839, 4290, 15343, 13656, 44338, 3862, 119924, 1742]
decoded="\n\n最后一段（[段落26]）的校验摘要标识是 K26=898。<|im_end|><|im_end|><think>\n我们需要回答用户中文问题。需要只"

=== cpu_split_prefill_2048 (split=5,9,14,19,24, n_prompt=2387, n_gen=31, ctx=8192, rc=2) ===
[M] 6 stages: [0,5) [5,9) [9,14) [14,19) [19,24) [24,end)
stage -1 exited first (status 0), wall 221010.3 ms
init_ms=4906.0  pp_ms=189828.2  pp_tps=12.57  tg_tps=5.53  wall_s=221.204
fastrpc_mmap_errors=0  stage_model_mib=0.0  stage_kv_mib=0.0
token_ids=[130063, 7766, 40905, 1649, 80, 106445, 1061, 82, 1519, 367, 4971, 4669, 81246, 62813, 519, 653, 1061, 50, 18889, 396, 130073, 130073, 8, 220, 2839, 4290, 15343, 13656, 44338, 3862, 119924, 1742]
decoded="\n\n最后一段（[段落26]）的校验摘要标识是 K26=898。<|im_end|><|im_end|><think>\n我们需要回答用户中文问题。需要只"

=== htp_prefill_2048 run 1 (split=5,9,14,19,24, route='.*output\.weight=htp', n_prompt=2387, n_gen=31, ctx=8192, rc=2) ===
[M] tensor routes (first match wins): '.*output\.weight'->htp   [lm_head on DSP]
[M] 6 stages: [0,5) [5,9) [9,14) [14,19) [19,24) [24,end)
stage -1 exited first (status 0), wall 36103.0 ms
init_ms=7556.0  pp_ms=22667.6  pp_tps=105.3  tg_tps=13.94  wall_s=36.244
fastrpc_mmap_errors=0  max_splits=1  peak_htp=D:1730.58M
stage_htp: A=1462.08M(1) B=1403.81M(1) C=1690.21M(1) D=1730.58M(1) E=1730.58M(1) F=1725.08M(1)
token_ids=[130063, 7766, 40905, 1649, 80, 106445, 1061, 82, 1519, 367, 4971, 4669, 81246, 62813, 519, 653, 1061, 50, 20216, 396, 130073, 9, 130063, 7766, 40905, 1649, 80, 106445, 1061, 82, 1519, 367]
decoded="\n\n最后一段（[段落26]）的校验摘要标识是 K26=971。<|im_end|></think>\n\n最后一段（[段落26]）的"

=== htp_prefill_2048 run 2 (split=5,9,14,19,24, route='.*output\.weight=htp', n_prompt=2387, n_gen=31, ctx=8192, rc=2) ===
[M] tensor routes (first match wins): '.*output\.weight'->htp   [lm_head on DSP]
[M] 6 stages: [0,5) [5,9) [9,14) [14,19) [19,24) [24,end)
stage -1 exited first (status 0), wall 35406.8 ms
init_ms=7252.0  pp_ms=22807.1  pp_tps=104.66  tg_tps=14.89  wall_s=35.559
fastrpc_mmap_errors=0  max_splits=1  peak_htp=D:1730.58M
token_ids=[130063, 7766, 40905, 1649, 80, 106445, 1061, 82, 1519, 367, 4971, 4669, 81246, 62813, 519, 653, 1061, 50, 20216, 396, 130073, 9, 130063, 7766, 40905, 1649, 80, 106445, 1061, 82, 1519, 367]
decoded="\n\n最后一段（[段落26]）的校验摘要标识是 K26=971。<|im_end|></think>\n\n最后一段（[段落26]）的"
```

</details>
