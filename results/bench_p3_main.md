# MiniCPM5-15B-A2.5B llama-split CLI 基准矩阵汇总

| Case | Mode | Split | Route | Ctx | Prompt | n_p | n_g | Exit | Init (ms) | Wall (s) | PP (t/s) | TG (t/s) | Peak HTP0 | Max splits | fastrpc_err | Temp (°C) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cpu_single_1k | cpu-single | `single` | `cpu` | 1024 | logic | 55 | 128 | 0 | — | 27.53 | 25.85 | 10.96 | — | 0 | 0 | 29.55 |
| cpu_single_1k | cpu-single | `single` | `cpu` | 1024 | code | 50 | 128 | 0 | — | 25.66 | 25.7 | 10.97 | — | 0 | 0 | 30.3 |
| cpu_single_1k | cpu-single | `single` | `cpu` | 1024 | tool_json | 52 | 128 | 0 | — | 25.27 | 26.0 | 10.97 | — | 0 | 0 | 31.1 |
| htp_lmhead_1k | htp-split | `5,9,14,19,24` | `.*output\.weight=htp` | 1024 | logic | 55 | 127 | 2 | 6652.0 | 17.46 | 421.78 | 15.49 | F:1697.08M | 1 | 0 | 31.9 |
| htp_lmhead_1k | htp-split | `5,9,14,19,24` | `.*output\.weight=htp` | 1024 | code | 50 | 127 | 2 | 6333.0 | 17.05 | 426.62 | 15.95 | F:1697.08M | 1 | 0 | 33.0 |
| htp_lmhead_1k | htp-split | `5,9,14,19,24` | `.*output\.weight=htp` | 1024 | tool_json | 52 | 127 | 0 | 7185.0 | 17.66 | 406.57 | 14.68 | F:1697.08M | 1 | 0 | 33.9 |
| cpu_lmhead_1k | htp-split | `5,9,14,19,24` | `cpu-lmhead` | 1024 | logic | 55 | 127 | 0 | 6779.0 | 24.97 | 364.24 | 8.88 | D:1669.2M | 11 | 0 | 35.1 |
| cpu_lmhead_1k | htp-split | `5,9,14,19,24` | `cpu-lmhead` | 1024 | code | 50 | 127 | 2 | 8161.0 | 24.88 | 290.53 | 8.89 | D:1669.2M | 11 | 0 | 36.2 |
| cpu_lmhead_1k | htp-split | `5,9,14,19,24` | `cpu-lmhead` | 1024 | tool_json | 52 | 127 | 2 | 7918.0 | 24.32 | 375.45 | 8.88 | D:1669.2M | 11 | 0 | 37.1 |
| htp_lmhead_4k | htp-split | `5,9,14,19,24` | `.*output\.weight=htp` | 4096 | logic | 55 | 127 | 2 | 7409.5 | 18.54 | 432.41 | 14.68 | D:1710.58M | 1 | 0 | 37.7 |
| htp_lmhead_8k | htp-split | `5,9,14,19,24` | `.*output\.weight=htp` | 8192 | logic | 55 | 127 | 2 | 7055.0 | 17.44 | 420.28 | 15.96 | D:1730.58M | 1 | 0 | 38.2 |
| htp_lmhead_16k | htp-split | `5,9,14,19,24` | `.*output\.weight=htp` | 16384 | logic | 55 | 127 | 2 | 8263.5 | 18.67 | 355.44 | 15.35 | D:1770.58M | 1 | 0 | 38.65 |
| htp_lmhead_32k | htp-split | `5,9,14,19,24` | `.*output\.weight=htp` | 32768 | logic | 55 | 127 | 2 | 8625.0 | 19.75 | 408.3 | 14.74 | D:1850.58M | 1 | 0 | 39.15 |
| htp_prefill_512 | htp-split | `5,9,14,19,24` | `.*output\.weight=htp` | 8192 | prefill_512 | 676 | 31 | 2 | 8415.5 | 18.80 | 138.78 | 15.24 | D:1730.58M | 1 | 0 | 39.65 |
| htp_prefill_2048 | htp-split | `5,9,14,19,24` | `.*output\.weight=htp` | 8192 | prefill_2048 | 2387 | 31 | 2 | 7404.0 | 35.90 | 104.98 | 14.41 | D:1730.58M | 1 | 0 | 40.3 |
