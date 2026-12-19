# Draft Pull Request for `billtarr/llama-split`

**Target Repository**: `billtarr/llama-split`  
**Suggested PR Title**: `feat: add minimal llama.cpp@79513e8 layer-split patch for MiniCPM5-15B-A2.5B (minicpm5_moe) and fix mixed-input hidden-state corruption`

---

## Summary

This PR adds a minimal, standalone patch (`patches/llama-layer-split-minicpm5.patch`, **6 files, `+195 / -28`**) rebased on `ggml-org/llama.cpp@79513e8` to support **`minicpm5_moe`** (`openbmb/MiniCPM5-15B-A2.5B-GGUF`, 28 layers: 1 dense + 27 MoE, `n_embd=2048`, 160 routed + 1 shared experts, Top-16) across 6 independent Hexagon `v73` FastRPC processes on Snapdragon 8 Gen 2 (`SM8550`).

Compared to the older `7d7f028` patch (15 files, `+758 / -82`), this patch omits experimental `ggml-hexagon.cpp` `mapbudget` streaming and `gemma4 PLE` `TENSOR_DIM0_SLICE` changes so it stays minimal and easy to review alongside the existing patch.

## Root Cause & Fix

When porting only the `LLAMA_LAYER_SPLIT` layer loops onto `llama.cpp@79513e8`, the initial 6-stage run loaded cleanly (`splits=1`, `0` `fastrpc_mmap` errors, `17.38 t/s`) but emitted garbled tokens on **both** `CPU_6STAGE` and `HTP_6STAGE`.

Bisecting with `--dump` / `--inject` on a 2-stage CPU split (`--split 14`) confirmed:
- Stage A `[0,14)` dumped valid `6 × 2048` float32 hidden states (`49,152` bytes, zero NaN/Inf/zeros).
- Passing that tensor into Stage B `[14,28)` via `--inject` produced mismatched top-5 logits (`442:10.6064` vs single-process `8181:15.7669`).
- On `79513e8`, `build_inp_embd()` introduces a 3-way `has_mixed` path (`inp_mixed_tokens`, `inp_mixed_slots`, `inp_mixed_embd`). Non-first stages that still call `build_inp_embd()` expose uninitialized mixed tensors in `ggml_build_forward_select` and also redundantly load `tok_embd` (`143.44 MiB` per stage).

**Fix**:
1. `src/llama-graph.{h,cpp}`: restore `llm_graph_input_inject` (with `can_reuse` checking `embd->ne[1] == params.ubatch.n_tokens`) and `build_inp_inject()`; zero unused `mixed_tokens` / `mixed_slots` buffers on non-mixed ubatches; guard `out_ids->buffer == nullptr`.
2. `src/models/minicpm5-moe.cpp`: skip `tok_embd` allocation when `ls_first > 0` and feed layers from `build_inp_inject()` (reduces per-stage input tensors from `8` to `5`); guard `output_norm` / `lm_head` on `ls_last == n_layer` with `res->t_logits = nullptr` on intermediate stages.
3. `src/llama-model.{h,cpp}` & `src/llama-kv-cache.cpp`: minimal `LLAMA_LAYER_SPLIT=first:last` parser, `done_getting_tensors(bool)`, and KV layer range filtering with cross-stage `share`/`reuse` guards.

## Diff Stat

```text
 src/llama-graph.cpp         | 64 ++++++++++++++++++++++++++++++++++++++++++++-
 src/llama-graph.h           | 16 ++++++++++++
 src/llama-kv-cache.cpp      | 42 +++++++++++++++++++++++------
 src/llama-model.cpp         | 43 +++++++++++++++++++++++++++++-
 src/llama-model.h           | 12 ++++++++-
 src/models/minicpm5-moe.cpp | 46 ++++++++++++++++++++------------
 6 files changed, 195 insertions(+), 28 deletions(-)
```

## On-Device Verification (Realme GT5 `RMX3823`, SM8550 / Hexagon `v73`, 24 GB RAM)

Build: `ghcr.io/snapdragon-toolchain/arm64-android:v0.8` (NDK `r29`, Hexagon SDK `6.7.0.0`, `htp-v73` skel built from the same `79513e8` tree; `libc++_shared.so` loaded from ROM).  
Model: `MiniCPM5-15B-A2.5B-Q4_K_M.gguf` (`9,115,883,936` bytes).

### Short-prompt consistency (`"The capital of France is"`, `ctx=1024`)

| Run | Split | Prefill (6 tok) | Decode | Output Check |
|---|---|---|---|---|
| `CPU_SINGLE` | none | `19.7 t/s` | `10.70 t/s` | `" Paris. Paris is the largest city in France and serves as the country's political"` |
| `CPU_2STAGE` | `14` | `41.1 t/s` | `11.01 t/s` | **16/16 exact token match** vs `CPU_SINGLE` |
| `CPU_6STAGE` | `5,9,14,19,24` | `111.1 t/s` | `8.49 t/s` | **16/16 exact token match** vs `CPU_SINGLE` |
| `HTP_6STAGE` | `5,9,14,19,24` (`.*output\.weight=htp`) | `73.3 t/s` | **`15.58 t/s`** | Coherent English (`" Paris. Paris is known for its rich history..."`), `splits=1`, `0` `fastrpc_mmap` errors |

### Benchmark matrix highlights (`--split 5,9,14,19,24 --embd 2048 --batch 64 --slots 1`)

- `lm_head` routing (`ctx=1024`, ChatML, 3 prompts median): `htp_lmhead_1k` **`14.68 ~ 15.95 t/s`** (`splits=1`) vs `cpu_lmhead_1k` **`8.88 ~ 8.89 t/s`** (`splits=11`) — **`~+79%`** throughput gain.
- Context ladder (`1K → 32K`, `logic` prompt): all runs completed with **`fastrpc_mmap_errors = 0`** and **`splits = 1`**; at `ctx=32768`, peak `HTP0` was `1850.58 MiB` (Stages D & E) at `14.74 t/s`.
- Long-context recall (`2387` tok, `ctx=8192`): both `CPU_SINGLE` (`wall 126.37 s`) and `CPU_6STAGE` (`wall 221.20 s`) accurately recalled `K26=898`, verifying the split patch introduces no drift across 38 chunked prefill batches. (`HTP_6STAGE` ran in `35.90 s` but returned `K26=971`, which we plan to file as a separate `ggml-hexagon` accuracy issue.)

## Notes / Known Scope

- Targets `minicpm5_moe` only; does not modify `qwen3.cpp` / `qwen35.cpp` / `gemma4.cpp` (existing `7d7f028` patch remains untouched).
- `llama-split` CLI still exits on `eos_token_id` only (does not stop on `<|im_end|>`) and still emits `rc=2` when a non-zero child exits before stage 0 in `waitpid(-1)`. Both are pre-existing behaviors outside this patch's scope.
