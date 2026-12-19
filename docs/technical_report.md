# 骁龙 8 Gen 2 (Hexagon v73) 全 NPU 部署 MiniCPM5-15B-A2.5B 实战：6 段流水线突破 2GB FastRPC 窗口、`15.95 t/s` 基准与长文本精度边界

> **实测日期**：2026-12-19  
> **硬件平台**：Realme GT5 240W (`RMX3823`，骁龙 8 Gen 2 `SM8550` / Hexagon `v73` HTP，24 GB LPDDR5X，1 TB UFS 4.0)  
> **推理引擎**：`ggml-org/llama.cpp@79513e8` + `llama-split` 多进程流水线 + 最小化层切分补丁 [`llama-layer-split-minicpm5.patch`](../patches/llama-layer-split-minicpm5.patch)（交叉编译工具链：`ghcr.io/snapdragon-toolchain/arm64-android:v0.8`，Android NDK `r29`，Hexagon SDK `6.7.0.0`，目标 `android-28`）  
> **目标模型**：[`openbmb/MiniCPM5-15B-A2.5B-GGUF`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF) `MiniCPM5-15B-A2.5B-Q4_K_M.gguf`（`9,115,883,936` 字节 / `8.49 GiB`，SHA256：`658e7b698a9ad0a7bd061b9a676a48c5c6acc0cf8bb98e327d6b3c8b306cf523`）

---

## 一、结论速览（TL;DR）

- **全 NPU 流水线、真实 `32K` 满批填充与 `128K` 边界**：6 段 `--split 5,9,14,19,24 --embd 2048 --batch 64 --slots 1 --route '.*output\.weight=htp'` 不仅通过 **`ctx=1024` 至 `ctx=32768`** 阶梯测试（`splits = 1`、`fastrpc_mmap failed = 0`），而且经 `--serve` 协议实测**真实填满 `31,982` tokens（500 chunk）并准确命中 50% 深度单针 `CODE=7646`**（耗时 `424.16~424.54 s`，端到端 prefill **`76.02 t/s`**，满载 decode **`8.07~8.16 t/s`**，电池 `31.1 → 37.1°C`）。扩至 8 段 `--split 4,7,10,13,17,21,25`（`V2_MAX_STAGE=8` 上限）后，**`ctx=131072` 单槽 FP16 KV（`3584 MiB`）冷启动分配与 6-tok 短解码通过**（常驻后 `MemAvailable = 4.37 GiB`，峰值 `HTP0 = 1883.81 MiB`，`14.06 t/s`），但**真实满批填充在 `--batch 64` 与 `--batch 16` 下均于 Stage H 触发 `dspqueue_read failed: 0x0000002e`（`AEE_EINTERRUPTED`）中止**。
- **吞吐表现**：短文场景 decode 中位数达 **`14.68 ~ 15.95 t/s`**（相对同机 9B Dense 基线 `Qwen3.5-9B Q6_K` 约 `5.5 t/s` 提升约 **`2.8×`**，相对同模型 CPU 单进程 `10.97 t/s` 提升约 **`1.4×`**）；`2387` tokens 长文本场景下，端到端 prefill 估算约 **`90.6 t/s`**（对比 CPU 单进程 `22.80 t/s` 约 **`4.0×`**），decode **`14.41 t/s`**（对比 CPU 单进程 `6.36 t/s` 约 **`2.27×`**）。
- **两项关键工程发现**：
  1. **`lm_head` 必须显式卸载到 HTP**：不加 `--route '.*output\.weight=htp'` 时，末段因 `output.weight`（`209.18 MiB`）落 CPU 触发 **`splits = 11`** 图往返切分，decode 降至 **`8.88 t/s`**（低于 CPU 单进程 `10.97 t/s`）；卸载到 HTP 后回升至 **`15.49 ~ 15.95 t/s`**（约 **`+79%`**）。
  2. **修复 `llama.cpp@79513e8` 混批分支导致的切分乱码，并诚实隔离出 `v73` 长文本精度边界**：通过补齐 `build_inp_inject()`，`CPU_SINGLE`、`CPU_2STAGE`、`CPU_6STAGE` 在短文上实现 `16/16` 逐 token 一致，且在 `2387` tok 长文上均准确召回校验码 `K26=898`；同一配置下 `HTP_6STAGE` 输出 `K26=971`（偏差，严格源自 Hexagon `v73` 后端计算路径）。

---

## 二、为什么选择 `MiniCPM5-15B-A2.5B` 与骁龙 8 Gen 2 的硬件约束

### 1. GGUF 实读模型结构

基于 `llama.cpp` 自带 `gguf-py` 对 `MiniCPM5-15B-A2.5B-Q4_K_M.gguf` 的实读元数据（见 [plan_q4km_summary.json](../results/plan_q4km_summary.json)）：

| 字段 | 实测值 |
|---|---|
| `general.architecture` | `minicpm5_moe` |
| 层数 `block_count` | `28`（`dense_layer_indices: [0]` 最小 **`45.33 MiB`**；`moe_layer_count: 27` 最大 **`328.65 MiB`**） |
| 隐藏维度 `embedding_length` | `2048` |
| 注意力头 `head_count` / `head_count_kv` | `32` / `2`（GQA） |
| 专家配置 `expert_count` / `expert_used_count` | `160` 路由专家 + `1` 共享专家 / Top-`16` |
| `token_embd.weight` | `143.44 MiB`（首段 CPU 驻留，非首段可跳过加载） |
| `output.weight` (`lm_head`) | `209.18 MiB` |
| FP16 KV Cache 估算 | `28.0 MiB / 1K ctx` |

### 2. 骁龙 8 Gen 2 (`SM8550` / Hexagon `v73`) 硬约束

- 单 Linux 进程仅暴露 1 个 cDSP Domain（`ggml-hexagon.cpp` 对 `arch < 75` 强制 `opt_ndev = 1`）。
- 单个 FastRPC PD 会话的可用 IOVA 地址窗口约 `2048 MiB`（本机经验安全预算为首段 `1500 MiB`、中段 `1800 MiB`、末段 `1950 MiB`），无法单进程装下 `8.49 GiB` 权重。
- 在 8 Gen 2 内核驱动上，`fastrpc_munmap` 不会真正归还 DSP 侧页表，因此无法依赖单进程动态换入换出，需要**先 `fork()` 后初始化后端**的多进程按层流水线（`llama-split`）。
- 该机型（24 GB 物理内存）在关闭 `zram`/内存拓展且停用其他常驻推理进程后，实测 `MemAvailable` 约为 **`17.07 ~ 17.48 GiB`**，可驻留 `8.49 GiB` 权重而无需盘上 offload。

---

## 三、补丁移植与乱码排查复盘（核心工程贡献）

旧版 `llama-split` 补丁基线为 `llama.cpp@7d7f028`（2026-11-08），尚未包含 `minicpm5_moe`（由 PR #32644 合入上游，本地浅克隆 `master` 基线为 `79513e8`）。

### 1. 初版移植踩坑：6 段切分输出乱码

初版仅移植了 `LLAMA_LAYER_SPLIT` 层循环跳过，未改动 `build_inp_embd()`。在 P2 首次真机冒烟（`prompt="The capital of France is"`）中，6 段全 NPU 虽然跑出 `17.38 t/s` 且零 `fastrpc_mmap failed`，但输出为 `<|fim_prefix|>` 乱码。

通过以下二分实验逐层锁定根因：

1. **后端二分**：同机跑 `CPU_SINGLE`（`10.70 t/s`）正确输出 `" Paris. Paris is the largest city in France and serves as the country's political"`；跑 `CPU_6STAGE`（`8.58 t/s`）同样输出乱码 → 排除 Hexagon `v73` 作为主因，锁定在层切分或隐藏态交接路径。
2. **隐藏态切片（`--dump` / `--inject`）**：在 2 段 CPU（`--split 14`）导出 Stage A `[0,14)` 的 `6 × 2048` float 隐藏态（`49,152` 字节，无 `NaN`/`Inf`/全零），`s0_14.bin` 分布正常（`tok 0 std=4.649`，`tok 1..5 std=0.26~0.32`）；再通过 `--inject` 喂给 Stage B `[14,28)` 得到错误 top-5（`442:10.6064 ...`，预期 `8181:15.7669`），且与 2 段在线结果 `304` 也不一致。
3. **代码定位**：`llama.cpp@79513e8` 在 `build_inp_embd()` 中引入了三路 `has_mixed` 分支（`inp_mixed_tokens` / `inp_mixed_slots` / `inp_mixed_embd`）。非首段继续调用 `build_inp_embd()` 时，会在计算图中暴露未初始化的 `mixed` 张量，并在 `ggml_build_forward_select` 路径下污染隐藏态，同时每段多加载 `143.44 MiB` 的 `tok_embd`。

### 2. 最小修复补丁（[`llama-layer-split-minicpm5.patch`](../patches/llama-layer-split-minicpm5.patch)，6 文件，`+195 / -28`）

相比旧版 69 KB 补丁，本次剔除了 `ggml-hexagon.cpp` 的流式实验代码与 `gemma4 PLE` 专用切片，仅保留 `minicpm5_moe` 所需的最小改动：

| 文件 | 变更 | 职责 |
|---|---|---|
| `src/llama-model.h` / `.cpp` | `+55 / -2` | 解析 `LLAMA_LAYER_SPLIT=first:last`；向 `LLAMA_LOAD_LOCALS` 注入 `ls_first`/`ls_last`；允许 `ml.done_getting_tensors(true)` |
| `src/llama-kv-cache.cpp` | `+42 / -8` | 仅分配 `[ls_first, ls_last)` 层的 KV Cache，保护跨段 `share`/`reuse` 查找越界 |
| `src/llama-graph.h` / `.cpp` | `+79 / -1` | 恢复 `llm_graph_input_inject`（`can_reuse` 校验 `embd->ne[1] == n_tokens`）与 `build_inp_inject()`；纯 `embd` ubatch 清零 `tokens` 与未使用的 `mixed_tokens`/`mixed_slots`；保护 `out_ids->buffer == nullptr` |
| `src/models/minicpm5-moe.cpp` | `+31 / -15` | 非首段跳过 `tok_embd` 加载并改走 `build_inp_inject()`（实测 `input tensors` 由 `8` 降至 `5`）；非末段跳过 `output_norm` / `lm_head` 并置 `res->t_logits = nullptr` |

修复后短文验证结果（`prompt="The capital of France is"`，`ctx=1024`）：

- `CPU_SINGLE`：`10.70 t/s` — `" Paris. Paris is the largest city in France and serves as the country's political"`
- `CPU_2STAGE`（`--split 14`）：`11.01 t/s` — 与 `CPU_SINGLE` **16/16 逐 token 一致**
- `CPU_6STAGE`（`--split 5,9,14,19,24`）：`8.49 t/s` — 与 `CPU_SINGLE` **16/16 逐 token 一致**
- `HTP_6STAGE`（`--split 5,9,14,19,24`）：**`15.58 t/s`** — `" Paris. Paris is known for its rich history, iconic landmarks, and vibrant culture. It is the largest city in France and serves as the country's political,"`

---

## 四、完整基准矩阵（Realme GT5 实测中位数）

原始数据：[bench_p3_main.md](../results/bench_p3_main.md)、[bench_p3_followup.md](../results/bench_p3_followup.md)、[bench_p3_cpu6_2048.md](../results/bench_p3_cpu6_2048.md)。

### 1. 模式与 `lm_head` 落点对照（`ctx=1024`，`n_pred=127~128`，ChatML 非思考模板）

| 模式 | `lm_head` | `logic` TG | `code` TG | `tool_json` TG | Stage A/S PP | `Init` | `Wall` | `Max splits` |
|---|---|---|---|---|---|---|---|---|
| `cpu_single_1k` | CPU | `10.96 t/s` | `10.97 t/s` | `10.97 t/s` | `25.7~26.0 t/s` | — | `25.27~27.53 s` | `0` |
| **`htp_lmhead_1k`** | **HTP** | **`15.49 t/s`** | **`15.95 t/s`** | **`14.68 t/s`** | **`406.57~426.62 t/s`** | `6.33~7.19 s` | **`17.05~17.66 s`** | **`1`** |
| `cpu_lmhead_1k` | CPU | `8.88 t/s` | `8.89 t/s` | `8.88 t/s` | `290.53~375.45 t/s` | `6.78~8.16 s` | `24.32~24.97 s` | **`11`** |

> 说明：多段模式下 `Stage A PP` 仅统计 Stage A 自身 chunk prefill 速率；端到端流水线 prefill 速率见第 3 节长文本对照。

### 2. 上下文阶梯实测（`--split 5,9,14,19,24 --route '.*output\.weight=htp'`，`logic`）

| `ctx` | 峰值 `HTP0`（段） | `Max splits` | `fastrpc_err` | `TG` (t/s) | `Init` (s) | 电池温度 (°C) |
|---|---|---|---|---|---|---|
| `1024` | `F: 1697.08 MiB` | `1` | `0` | `15.49` | `6.65` | `31.9` |
| `4096` | `D: 1710.58 MiB` | `1` | `0` | `14.68` | `7.41` | `37.7` |
| `8192` | `D: 1730.58 MiB` | `1` | `0` | `15.96` | `7.06` | `38.2` |
| `16384` | `D: 1770.58 MiB` | `1` | `0` | `15.35` | `8.26` | `38.7` |
| **`32768`** | **`D: 1850.58 MiB`** | **`1`** | **`0`** | **`14.74`** | `8.63` | `39.2` |

`ctx=32768` 时 6 段 `HTP0` 明细（`--batch 64 --slots 1`）：

| 段 | 层范围 | 模型缓冲 | KV 缓冲 | 计算缓冲 | 总计 | `splits` |
|---|---|---|---|---|---|---|
| A | `[0,5)` | `1405.58 MiB` | `160.00 MiB` | `16.50 MiB` | `1582.08 MiB` | `1` |
| B | `[5,9)` | `1355.81 MiB` | `128.00 MiB` | `16.00 MiB` | `1499.81 MiB` | `1` |
| C | `[9,14)` | `1634.21 MiB` | `160.00 MiB` | `16.00 MiB` | `1810.21 MiB` | `1` |
| D | `[14,19)` | `1674.58 MiB` | `160.00 MiB` | `16.00 MiB` | `1850.58 MiB` | `1` |
| E | `[19,24)` | `1674.58 MiB` | `160.00 MiB` | `16.00 MiB` | `1850.58 MiB` | `1` |
| F | `[24,28)` + `lm_head` | `1659.70 MiB` | `128.00 MiB` | `33.38 MiB` | `1821.08 MiB` | `1` |

连续运行 36 轮（约 13.5 分钟），电池温度由 `29.4°C` 升至 `40.5°C`，decode 维持在 `14.4 ~ 16.0 t/s` 区间，未观察到明显热降频。

#### 补测 A：6 段 `ctx=32768` 真实满批填充与单针召回（`--serve`，`--batch 64`）

由于 `llama-split` 当前 CLI 仅支持 `-p`（受 `MAX_ARG_STRLEN = 128 KiB` 限制且无 `-f` 参数），改用内置 `--serve` 文本 TCP 协议（`TOKN` / `GEN` / `P` / `E`）经本地端口转发直连 6 段 `ctx=32768 --batch 64 --slots 1` 服务（常驻监听后 `MemAvailable = 7.23 GiB`），连续实测两轮真实 **`31,982` tokens**（500 chunk，重复日志 50% 深度嵌入唯一校验码）+ 32 out：

| 用例 | `n_prompt` | `TTFT` / `Wall` | 端到端 `PP` | 端到端 `TG` | 召回结果 | `MemAvailable` | 电池温度 |
|---|---|---|---|---|---|---|---|
| `1K` 对照 | `974` | `9.98 s` / `12.18 s` | `97.55 t/s` | `14.15 t/s` | **`CODE=7473`（命中）** | `7.05 → 7.06 GiB` | `31.1 → 31.1°C` |
| `32K` 首轮压测 | `31,982` | — / `424.16 s` | —（Stage A 见下表） | **`8.16 t/s`** | *(首轮未抓 `P` 行)* | `7.08 → 7.07 GiB` | `26.7 → 33.8°C` |
| `32K` 次轮召回 | `31,982` | `420.70 s` / `424.54 s` | **`76.02 t/s`** | **`8.07 t/s`** | **`CODE=7646`（命中）** | `7.06 → 7.09 GiB` | `31.1 → 37.1°C` |

`32K` 首轮 Stage A 真实 prefill 速率衰减曲线（每 chunk 64 tok；A–F 全程 `splits = 1`、`fastrpc_mmap failed = 0`、`ggml_abort = 0`）：

| 累计进度 | 单 chunk 耗时 | 瞬时速率 |
|---|---|---|
| `512 / 31982`（流水线满载） | `614.3 ms` | `104.2 t/s` |
| `1024 / 31982` | `639.1 ms` | `100.1 t/s` |
| `4096 / 31982` | `679.1 ms` | `94.2 t/s` |
| `8192 / 31982` | `742.5 ms` | `86.2 t/s` |
| `12288 / 31982` | `792.7 ms` | `80.7 t/s` |
| `16384 / 31982` | `825.7 ms` | `77.5 t/s` |
| `20480 / 31982` | `902.0 ms` | `71.0 t/s` |
| `24576 / 31982` | `947.0 ms` | `67.6 t/s` |
| `28672 / 31982` | `1000.1 ms` | `64.0 t/s` |
| `31936 / 31982`（~32K） | `1037.3 ms` | **`61.7 t/s`** |

整体呈平缓线性增长（每增加 `1K` KV 约增 `~13.7 ms/chunk`），500 个 chunk 后内存无明显增长。

> **口径说明**：本轮 `32K` 为重复日志中嵌入**单一唯一校验码**，验证了 6 段 `HTP0` 在 `32K` 真实满填下的 KV 写入、注意力检索、内存与温控稳定性；它**不推翻**下文 `ggml-org/llama.cpp#35209` 在 26 段高干扰多条目（`K01..K26`）场景下观察到的 `K26=898 → 971` 数值漂移。

#### 补测 B：8 段 `ctx=131072` 单槽冷启动分配与满批填充崩溃边界（`--split 4,7,10,13,17,21,25`）

由于 6 段在 `ctx=64K/128K` 下 5 层段的 KV 会使单进程 `HTP0` 突破 ~`2048 MiB` FastRPC VA 窗口，在相同 `RMX3823` 设备上以 `--split 4,7,10,13,17,21,25 --ctx 131072 --batch 64 --slots 1 --route '.*output\.weight=htp'` 先跑了冷启动分配与 6-token 短解码探针（`n_pred=8`）：

| 段 | 层范围 | 模型缓冲 | KV 缓冲 (FP16) | 计算缓冲 | 总计 | `splits` | `fastrpc_err` |
|---|---|---|---|---|---|---|---|
| A | `[0,4)` (4L) | `1086.81 MiB` | `512.00 MiB` | `16.50 MiB` | **`1615.31 MiB`** | `1` | `0` |
| B | `[4,7)` (3L) | `996.67 MiB` | `384.00 MiB` | `16.00 MiB` | **`1396.67 MiB`** | `1` | `0` |
| C | `[7,10)` (3L) | `996.67 MiB` | `384.00 MiB` | `16.00 MiB` | **`1396.67 MiB`** | `1` | `0` |
| D | `[10,13)` (3L) | `996.67 MiB` | `384.00 MiB` | `16.00 MiB` | **`1396.67 MiB`** | `1` | `0` |
| E | `[13,17)` (4L) | `1315.44 MiB` | `512.00 MiB` | `16.00 MiB` | **`1843.44 MiB`** | `1` | `0` |
| F | `[17,21)` (4L) | `1355.81 MiB` | `512.00 MiB` | `16.00 MiB` | **`1883.81 MiB`** | `1` | `0` |
| G | `[21,25)` (4L) | `1355.81 MiB` | `512.00 MiB` | `16.00 MiB` | **`1883.81 MiB`** | `1` | `0` |
| H | `[25,28)` + `lm_head` (3L) | `1300.56 MiB` | `384.00 MiB` | `32.88 MiB` | **`1717.44 MiB`** | `1` | `0` |

- **并发 PD 与短解码**：8 个 Hexagon `v73` FastRPC PD 进程全部拉起成功，总耗时 **`11.05 s`**（`model load 4913 ms`、`ctx init 3759 ms`）；峰值 F/G **`1883.81 MiB`**（距 ~`2048 MiB` 窗口余约 `164 MiB`）；短解码 `prefill 6/6 tok in 79.0 ms (75.9 t/s)`，`decode 7 tok in 498.0 ms (14.06 t/s)`；退出后 `MemAvailable = 10.34 GiB`，随后在 `--serve` 常驻监听实测 `MemAvailable` 为 **`4.37 GiB`**（`--batch 64`，相对启动前 `17.50 GiB` 实占约 **`13.1 GiB`**）/ **`4.57 GiB`**（`--batch 16`）。
- **真实满批填充崩溃边界（二分复现）**：改为 `--serve` 喂入多 chunk 长文本时，两组实验均精准崩溃在末段 Stage H：

  | `--batch` | 目标 prompt | Stage H `compute buffer` | Stage A 崩溃前推进 | 第 8 chunk 速率 | Stage H 崩溃位置 |
  |---|---|---|---|---|---|
  | `64` | `31,982` tok | `32.88 MiB` | `8` chunks（`512/31982` tok） | `542.5 ms`（`118.0 t/s`） | `ggml-hexagon.cpp:1945: dspqueue_read failed: 0x0000002e` |
  | `16` | `974` tok | `8.22 MiB` | `8` chunks（`128/974` tok） | `338.2 ms`（`47.3 t/s`） | 同一行、同一错误码、同一调用栈 |

  - 经 Hexagon SDK `6.7.0.0` 头文件（`/opt/hexagon/6.7.0.0/incs/stddef/AEEStdErr.idl:108`）确认：`0x0000002e`（`46`）为 **`AEE_EINTERRUPTED`**（`Waitable call is interrupted`）。`ggml-hexagon.cpp:1938-1946` 仅对 `AEE_EEXPIRED` / `AEE_EWOULDBLOCK` 重试，收到 `AEE_EINTERRUPTED` 即触发 `GGML_ABORT`。
  - **机制判断**：将 `batch` 降至 `16`（计算缓冲缩为 1/4）仍精准崩溃，且两次均在 Stage A 刚发满 **8 个 chunk**（即第 1 个满批 chunk 抵达 Stage H）时退出，已排除 `compute buffer` 溢出。在 8 段 `ctx=131072` 配置下，当前仅能表述为**冷启动分配与 6-tok 短解码通过，真实满批长文本填充不可用**；且按 6 段 `32K` 实测速率粗推，即使修好崩溃，真填满 `128K` 仍属数十分钟量级。

### 3. 长 Prompt Prefill 吞吐与三方终局对照（`ctx=8192`，`n_pred=31~32`）

| Case | 模式 | `n_prompt` | `Wall` | `PP` (t/s) | `TG` (t/s) | 召回结果（期待值） |
|---|---|---|---|---|---|---|
| `htp_prefill_512` | `HTP_6STAGE` | `676` | `18.80 s` | Stage A `138.78`（端到端估算 ~`80`） | `15.24` | **`K07=511`（准确，期待 `511`）** |
| `cpu_single_prefill_2048` | `CPU_SINGLE` | `2387` | `126.37 s` | `22.80` | `6.36` | **`K26=898`（准确，期待 `898`）** |
| `cpu_split_prefill_2048` | `CPU_6STAGE` | `2387` | `221.20 s` | Stage A `12.57` | `5.53` | **`K26=898`（准确，期待 `898`）** |
| `htp_prefill_2048` | `HTP_6STAGE` | `2387` | **`35.90 s`** | Stage A **`104.98`**（端到端估算 ~`90.6`） | **`14.41`** | **`K26=971`（偏差，期待 `898`）** |

---

## 五、质量观察与已知边界

### 1. 基础能力测试（GPT-2 字节级 BPE 逆映射解码）

- **`logic`（睡莲问题）**：`CPU_SINGLE`、`HTP 1K`、`HTP 32K` 均正确回答 **第 47 天 / 第 47 天**。
- **`tool_json`（北京明天天气）**：`HTP_6STAGE` 输出合法 JSON `{"tool":"get_weather","args":{"city":"北京","date":"明天"}}`（忠实于输入）；`CPU_SINGLE` 输出合法 JSON 但虚构了日期 `"2026-04-04"`。
- **`prefill_512`（`676` tok）**：`HTP_6STAGE` 准确召回 `K07=511`（`7 × 73 % 1000 = 511`）。

### 2. 诚实披露的限制与待定位问题

1. **Hexagon `v73` 长文本精度漂移（`K26=898 → 971`）**：`CPU_SINGLE` 与 `CPU_6STAGE` 在 `2387` tokens（38 个 chunk）上均准确输出 `K26=898`，排除了层切分补丁与跨段传输问题；`HTP_6STAGE` 输出 `K26=971`（`= 27 × 73 % 1000`），说明偏差严格源自 Hexagon `v73` 推理路径（`libggml-hexagon.so` + `libggml-htp-v73.so`）。**尚未进一步二分到单个算子或具体层**，疑似与 FP16/HMX 累加精度或 `Q4_K_M` kernel 舍入有关。
2. **`code` 题（`n_pred=256`）截断与角色错位**：两路模型因输出较长的中文注释均在写出 `__atomic_store_n` 前截断；其中 `CPU_SINGLE` 结构体与 `head`/`tail` 加载语义一致（仅注释误写 `release`），而 `HTP_6STAGE` 出现结构体注释（`head`=生产者）与函数体实现（把 `tail` 当生产者、`head` 当消费者）自相矛盾。
3. **CLI 停机 token 与退出码**：`llama-split` CLI 路径目前仅按 `eos_token_id`（`</s>`）停止，未识别 `<|im_end|>`，因此在 `<|im_end|>` 后仍继续吐出 `<think>` 片段；此外表格中部分多段运行返回 `rc=2` 系父进程 `waitpid(-1)` 先收到非 0 号子进程退出的已知逻辑（见 `llama-split.cpp:2524-2544`），相关运行均完整生成 127/255/31 tokens 且无 `fastrpc_mmap` 错误。
4. **8 段 `ctx=131072` 满批填充触发 `AEE_EINTERRUPTED`**：如第四节补测 B 所示，`--batch 64` 与 `--batch 16` 均在 Stage H 处理首个满批 chunk 时触发 `dspqueue_read failed: 0x0000002e` 并 `ggml_abort`；尚待用 8 段 `ctx=65536` 或 KV 量化进一步夹逼 DSP 侧触发条件。
5. **未覆盖项**：`Q4_0` 量化对照（更契合 HTP 原生计算）、`prefill_2048` 算子级精度定位（已提 [`ggml-org/llama.cpp#35209`](https://github.com/ggml-org/llama.cpp/issues/35209)）、`32K` 高干扰多针召回、8 段 `ctx=65536` 夹逼以及 `128K` 下 `q8_0`/`q4_0` KV 量化验证均待后续补充。

---

## 六、复现步骤与文件索引

```bash
# P0: 检出 llama.cpp@79513e8、应用补丁并 Docker NDK 交叉编译 (含 htp-v73)
LLAMA_SPLIT_DIR=/path/to/llama-split LLAMA_REF=79513e8 bash scripts/00_rebase_and_build.sh checkout
LLAMA_SPLIT_DIR=/path/to/llama-split bash scripts/00_rebase_and_build.sh build

# P1: 下载模型并生成切分规划
QUANT=Q4_K_M bash scripts/01_download_minicpm5.sh
PYTHONPATH=work/llama.cpp-minicpm5/gguf-py python3 scripts/02_plan_and_inspect.py \
  models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf --plan-split /path/to/llama-split/plan_split.py \
  --out-json results/plan_q4km_summary.json

# P2: 推送隔离目录（跳过 libc++_shared.so，使用 ROM 自带版本）并冒烟
adb push dist/bin/llama-split /data/local/tmp/llama-split-minicpm5/bin/
for so in libllama.so libggml.so libggml-base.so libggml-cpu.so libggml-hexagon.so libggml-htp-v73.so; do
  adb push "dist/lib/${so}" "/data/local/tmp/llama-split-minicpm5/lib/${so}"
done
adb push scripts/03_cli_smoke.sh /data/local/tmp/llama-split-minicpm5/
adb shell "su -c 'sh /data/local/tmp/llama-split-minicpm5/03_cli_smoke.sh /data/local/tmp/models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf 5,9,14,19,24 1024 \".*output\\\\.weight=htp\"'"

# P3: 完整基准矩阵与归因补测
PYTHONPATH=work/llama.cpp-minicpm5/gguf-py python3 scripts/04_bench_matrix.py \
  --config configs/matrix_p3.json --gguf-local models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf \
  --out-dir results
```

| 资产路径 | 说明 |
|---|---|
| `patches/llama-layer-split-minicpm5.patch` | 最小化 `minicpm5_moe` 层切分补丁（6 文件，`+195/-28`） |
| `scripts/00_rebase_and_build.sh` ～ `scripts/04_bench_matrix.py` | 全流程构建、下载、规划、冒烟与压测脚本 |
| `configs/matrix_p3*.json` | 主矩阵与归因补测配置文件 |
| `results/bench_p3_*.md`、`results/plan_q4km_summary.json` | 实测汇总表与切分规划摘要 |
