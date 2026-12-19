# MiniCPM5-15B-A2.5B llama-split CLI 基准矩阵汇总

| Case | Mode | Split | Route | Ctx | Prompt | n_p | n_g | Exit | Init (ms) | Wall (s) | PP (t/s) | TG (t/s) | Peak HTP0 | Max splits | fastrpc_err | Temp (°C) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cpu_single_prefill_2048 | cpu-single | `single` | `cpu` | 8192 | prefill_2048 | 2387 | 32 | 0 | — | 126.37 | 22.8 | 6.36 | — | 0 | 0 | 28.6 |
| cpu_single_code_256 | cpu-single | `single` | `cpu` | 1024 | code | 50 | 256 | 0 | — | 38.92 | 25.4 | 10.78 | — | 0 | 0 | 29.3 |
| htp_lmhead_code_256 | htp-split | `5,9,14,19,24` | `.*output\.weight=htp` | 1024 | code | 50 | 255 | 2 | 6864.0 | 26.93 | 406.17 | 14.81 | F:1697.08M | 1 | 0 | 29.9 |
