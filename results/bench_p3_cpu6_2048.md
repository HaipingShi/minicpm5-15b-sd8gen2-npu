# MiniCPM5-15B-A2.5B llama-split CLI 基准矩阵汇总

| Case | Mode | Split | Route | Ctx | Prompt | n_p | n_g | Exit | Init (ms) | Wall (s) | PP (t/s) | TG (t/s) | Peak HTP0 | Max splits | fastrpc_err | Temp (°C) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cpu_split_prefill_2048 | cpu-split | `5,9,14,19,24` | `cpu` | 8192 | prefill_2048 | 2387 | 31 | 2 | 4906.0 | 221.20 | 12.57 | 5.53 | A:1.5M | 20 | 0 | 29.3 |
