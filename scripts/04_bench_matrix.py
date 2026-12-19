#!/usr/bin/env python3
"""Phase 3: 经 ADB 批量驱动纯端侧 llama-split CLI 单变量基准矩阵。

支持:
- 多段模式 (split 非空): 采集 /data/local/tmp/split-{A..F}.log 中的 HTP0 占用、splits、pp/tg、token IDs。
- 单进程 CPU 模式 (split 为空 + cpu: true): 采集主输出 [S] 指标与 tokens: 行。
- 通过 adb push 临时 prompt 文件传参，彻底避免 su -c / 换行 / 引号转义及超长 ARG_MAX 限制。
- 可选 --gguf-local 自动用 gguf-py 将生成 token IDs 解码为可读文本写入 JSON。
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import statistics
import subprocess
import tempfile
import time

CHATML_PREFIX = "<|im_start|>user\n"
CHATML_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

BASE_QUESTIONS = {
    "logic": (
        "一个池塘里有一片睡莲，每天面积扩大一倍，第48天铺满整个池塘。"
        "请问第几天铺满池塘的一半？如果一开始有两片睡莲，第几天铺满？用两句话直接回答。"
    ),
    "code": (
        "写出C语言SPSC无锁环形队列push函数的核心代码"
        "（使用__atomic_store_n和__atomic_load_n带acquire/release内存序），只输出代码块。"
    ),
    "tool_json": (
        "你是一个工具调用助手。用户说：帮我查询北京明天的天气。"
        '只输出一行合法JSON：{"tool":"get_weather","args":{"city":"...","date":"..."}}。'
    ),
}


def build_long_prefill_prompt(target_label: str, repeat_blocks: int) -> str:
    """生成带索引编号、低重复结构的长文本 prompt 以测试真实 prefill 吞吐。"""
    chunks = []
    for i in range(1, repeat_blocks + 1):
        chunks.append(
            f"[段落{i:02d}] 在高通骁龙 8 Gen 2 (SM8550, Hexagon v73) 上部署稀疏 MoE 模型 "
            f"MiniCPM5-15B-A2.5B 时，节点 #{i * 17 % 997:03d} 负责维护独立 FastRPC 会话，"
            f"其阶段权重偏移量约为 {128 + i * 3} MiB，KV 缓存步长设为 {64 + (i % 4) * 32} tokens，"
            f"校验摘要标识 K{i:02d}={i * 73 % 1000:03d}。"
        )
    body = "\n".join(chunks)
    question = (
        f"以上是 {repeat_blocks} 段技术记录（{target_label}）。"
        f"请只用一句话回答：最后一段（[段落{repeat_blocks:02d}]）的校验摘要标识是什么？"
    )
    return CHATML_PREFIX + body + "\n\n" + question + CHATML_SUFFIX


def get_prompt_text(pid: str) -> str:
    if pid in BASE_QUESTIONS:
        return CHATML_PREFIX + BASE_QUESTIONS[pid] + CHATML_SUFFIX
    if pid == "prefill_512":
        # ~70-80 tokens/block -> 7 blocks ≈ 520 tokens
        return build_long_prefill_prompt("约512 tokens", 7)
    if pid == "prefill_2048":
        # ~70-80 tokens/block -> 26 blocks ≈ 2000 tokens
        return build_long_prefill_prompt("约2048 tokens", 26)
    raise ValueError(f"Unknown prompt id: {pid}")


class GgufDecoder:
    def __init__(self, gguf_path: pathlib.Path | None):
        self.toks = None
        self.u2b: dict[str, int] = {}
        if gguf_path is None:
            return
        import gguf  # type: ignore

        bs = (
            list(range(ord("!"), ord("~") + 1))
            + list(range(ord("¡"), ord("¬") + 1))
            + list(range(ord("®"), ord("ÿ") + 1))
        )
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        self.u2b = {chr(c): b for b, c in zip(bs, cs)}
        r = gguf.GGUFReader(str(gguf_path))
        self.toks = r.fields["tokenizer.ggml.tokens"]

    def decode(self, ids: list[int]) -> str | None:
        if self.toks is None or not ids:
            return None
        parts = []
        for i in ids:
            if 0 <= i < len(self.toks.data):
                parts.append(bytes(self.toks.parts[self.toks.data[i]]).decode("utf-8", errors="replace"))
        raw = "".join(parts)
        out = bytearray()
        for ch in raw:
            if ch in self.u2b:
                out.append(self.u2b[ch])
            else:
                out.extend(ch.encode("utf-8"))
        return out.decode("utf-8", errors="replace")


RE_WALL_MS = re.compile(r"wall\s+(\d+(?:\.\d+)?)\s*ms", re.IGNORECASE)
RE_INIT_MS = re.compile(r"\[A\]\s+ctx init.*?total\s+(\d+(?:\.\d+)?)\s*ms", re.IGNORECASE)
RE_PROMPT_N = re.compile(r"\[(?:A|S)\]\s+prompt\s+(\d+)\s+tokens")
RE_A_PREFILL_CHUNK = re.compile(r"\[A\]\s+prefill\s+(\d+)/(\d+)\s+tok\s+in\s+(\d+(?:\.\d+)?)\s*ms")
RE_A_DECODE = re.compile(r"\[A\]\s+decode\s+(\d+)\s+tok\s+in\s+(\d+(?:\.\d+)?)\s*ms\s+\((\d+(?:\.\d+)?)\s*t/s\)")
RE_A_TOKENS = re.compile(r"\[A\]\s+gen:.*?((?:\s+\d+)+)\[A\]\s+decode", re.DOTALL)
RE_S_PREFILL = re.compile(
    r"\[S\]\s+prefill\s+(\d+)\s+tok\s+(\d+(?:\.\d+)?)\s*ms\s+\((\d+(?:\.\d+)?)\s*t/s\)"
    r"\s*\|\s*(\d+)\s+tok\s+(\d+(?:\.\d+)?)\s*ms\s*->\s*(\d+(?:\.\d+)?)\s*t/s"
)
RE_S_TOKENS = re.compile(r"^tokens:\s*((?:\d+\s*)+)$", re.MULTILINE)
RE_MEM = re.compile(r"MemAvailable:\s+(\d+)\s+kB")
RE_TEMP = re.compile(r"BATTERY_TEMP_TENTHS=(-?\d+)")
RE_HTP_MODEL = re.compile(r"HTP0\s+model buffer size\s*=\s*(\d+(?:\.\d+)?)\s*MiB")
RE_HTP_KV = re.compile(r"HTP0\s+KV buffer size\s*=\s*(\d+(?:\.\d+)?)\s*MiB")
RE_HTP_CB = re.compile(r"HTP0\s+compute buffer size\s*=\s*(\d+(?:\.\d+)?)\s*MiB")
RE_SPLITS = re.compile(r"splits\s*=\s*(\d+)")
RE_FASTRPC_ERR = re.compile(r"fastrpc_mmap failed", re.IGNORECASE)


def parse_split_metrics(main_out: str, stage_logs: dict[str, str]) -> dict:
    log_a = stage_logs.get("A", "")
    wall_m = RE_WALL_MS.findall(main_out)
    init_m = RE_INIT_MS.findall(log_a)
    prompt_m = RE_PROMPT_N.findall(log_a)
    chunks = RE_A_PREFILL_CHUNK.findall(log_a)
    dec_m = RE_A_DECODE.findall(log_a)
    tok_m = RE_A_TOKENS.search(log_a)
    mem_m = RE_MEM.findall(main_out)
    temp_m = RE_TEMP.findall(main_out)

    pp_ms = sum(float(c[2]) for c in chunks) if chunks else None
    n_prompt = int(prompt_m[-1]) if prompt_m else (int(chunks[-1][1]) if chunks else None)
    pp_tps = (1000.0 * n_prompt / pp_ms) if (n_prompt and pp_ms and pp_ms > 0) else None
    tg_tps = float(dec_m[-1][2]) if dec_m else None
    n_gen = int(dec_m[-1][0]) if dec_m else None
    token_ids = [int(x) for x in tok_m.group(1).split()] if tok_m else []

    stage_htp: dict[str, dict] = {}
    fastrpc_errs = len(RE_FASTRPC_ERR.findall(main_out))
    max_stage_htp_mib = 0.0
    max_stage_name = None
    max_splits = 0

    for s, txt in stage_logs.items():
        if not txt:
            continue
        fastrpc_errs += len(RE_FASTRPC_ERR.findall(txt))
        mm = [float(x) for x in RE_HTP_MODEL.findall(txt)]
        km = [float(x) for x in RE_HTP_KV.findall(txt)]
        cm = [float(x) for x in RE_HTP_CB.findall(txt)]
        sp = [int(x) for x in RE_SPLITS.findall(txt)]
        m_val = mm[-1] if mm else 0.0
        k_val = km[-1] if km else 0.0
        c_val = cm[-1] if cm else 0.0
        tot = round(m_val + k_val + c_val, 2)
        sp_val = max(sp) if sp else 0
        if sp_val > max_splits:
            max_splits = sp_val
        if tot > max_stage_htp_mib:
            max_stage_htp_mib = tot
            max_stage_name = s
        stage_htp[s] = {
            "model_mib": m_val,
            "kv_mib": k_val,
            "cb_mib": c_val,
            "total_mib": tot,
            "splits": sp_val,
        }

    return {
        "n_prompt": n_prompt,
        "n_gen": n_gen,
        "init_ms": float(init_m[-1]) if init_m else None,
        "wall_ms": float(wall_m[-1]) if wall_m else None,
        "pp_ms": round(pp_ms, 2) if pp_ms is not None else None,
        "pp_tps": round(pp_tps, 2) if pp_tps is not None else None,
        "tg_tps": round(tg_tps, 2) if tg_tps is not None else None,
        "fastrpc_mmap_errors": fastrpc_errs,
        "max_splits": max_splits,
        "peak_htp_stage": max_stage_name,
        "peak_htp_mib": round(max_stage_htp_mib, 2) if max_stage_htp_mib else None,
        "stage_htp": stage_htp,
        "mem_available_kb": int(mem_m[-1]) if mem_m else None,
        "battery_temp_c": round(int(temp_m[-1]) / 10.0, 1) if temp_m else None,
        "token_ids": token_ids,
    }


def parse_single_metrics(main_out: str) -> dict:
    prompt_m = RE_PROMPT_N.findall(main_out)
    sp_m = RE_S_PREFILL.findall(main_out)
    tok_m = RE_S_TOKENS.findall(main_out)
    mem_m = RE_MEM.findall(main_out)
    temp_m = RE_TEMP.findall(main_out)

    n_prompt = int(prompt_m[-1]) if prompt_m else (int(sp_m[-1][0]) if sp_m else None)
    pp_ms = float(sp_m[-1][1]) if sp_m else None
    pp_tps = float(sp_m[-1][2]) if sp_m else None
    n_gen = int(sp_m[-1][3]) if sp_m else None
    tg_tps = float(sp_m[-1][5]) if sp_m else None
    token_ids = [int(x) for x in tok_m[-1].split()] if tok_m else []

    return {
        "n_prompt": n_prompt,
        "n_gen": n_gen,
        "init_ms": None,
        "wall_ms": None,
        "pp_ms": pp_ms,
        "pp_tps": round(pp_tps, 2) if pp_tps is not None else None,
        "tg_tps": round(tg_tps, 2) if tg_tps is not None else None,
        "fastrpc_mmap_errors": 0,
        "max_splits": 0,
        "peak_htp_stage": None,
        "peak_htp_mib": None,
        "stage_htp": {},
        "mem_available_kb": int(mem_m[-1]) if mem_m else None,
        "battery_temp_c": round(int(temp_m[-1]) / 10.0, 1) if temp_m else None,
        "token_ids": token_ids,
    }


def build_remote_cmd(
    work_dir: str,
    model_path: str,
    split: str,
    ctx: int,
    route: str,
    cpu_only: bool,
    remote_prompt_file: str,
    n_pred: int,
    embd: int,
    batch: int,
    slots: int,
    threads: int,
) -> str:
    extra = []
    if split:
        extra.append(f"--split '{split}' --embd {embd} --batch {batch} --slots {slots}")
    if cpu_only:
        extra.append("--cpu")
    if route and not cpu_only:
        extra.append(f"--route '{route}'")
    extra_s = " ".join(extra)
    inner = (
        f"cd '{work_dir}' && rm -f /data/local/tmp/split-*.log && "
        f"LD_LIBRARY_PATH=./lib ADSP_LIBRARY_PATH=./lib "
        f"./bin/llama-split -m '{model_path}' -p \"$(cat '{remote_prompt_file}')\" "
        f"-c {ctx} -n {n_pred} -t {threads} {extra_s}; "
        f"RC=$?; grep MemAvailable /proc/meminfo; "
        f"T=$(cat /sys/class/power_supply/battery/temp 2>/dev/null || echo ''); "
        f"[ -n \"$T\" ] && echo \"BATTERY_TEMP_TENTHS=$T\"; exit $RC"
    )
    return inner


def adb_base(adb: str, serial: str) -> list[str]:
    return [adb, "-s", serial] if serial else [adb]


def run_adb_shell(adb: str, serial: str, inner_cmd: str, timeout_s: int) -> tuple[int, str, float]:
    # Escape single quotes for su -c '...'
    su_quoted = inner_cmd.replace("'", "'\"'\"'")
    full = adb_base(adb, serial) + ["shell", f"su -c '{su_quoted}'"]
    t0 = time.monotonic()
    try:
        res = subprocess.run(full, text=True, capture_output=True, timeout=timeout_s)
        elapsed = time.monotonic() - t0
        return res.returncode, (res.stdout + "\n" + res.stderr).strip(), elapsed
    except subprocess.TimeoutExpired:
        elapsed = time.monotonic() - t0
        return -999, "TIMEOUT", elapsed


def fetch_stage_logs(adb: str, serial: str, n_stages: int) -> dict[str, str]:
    names = "ABCDEFGH"[:n_stages]
    logs: dict[str, str] = {}
    for ch in names:
        full = adb_base(adb, serial) + [
            "shell",
            f"su -c 'cat /data/local/tmp/split-{ch}.log 2>/dev/null || true'",
        ]
        res = subprocess.run(full, text=True, capture_output=True, timeout=30)
        logs[ch] = res.stdout
    return logs


def push_prompts(adb: str, serial: str, remote_dir: str, prompt_ids: set[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    subprocess.run(adb_base(adb, serial) + ["shell", f"mkdir -p '{remote_dir}'"], check=True)
    with tempfile.TemporaryDirectory() as td:
        for pid in sorted(prompt_ids):
            local_p = pathlib.Path(td) / f"{pid}.txt"
            local_p.write_text(get_prompt_text(pid), encoding="utf-8")
            remote_p = f"{remote_dir}/{pid}.txt"
            subprocess.run(adb_base(adb, serial) + ["push", str(local_p), remote_p], check=True, stdout=subprocess.DEVNULL)
            mapping[pid] = remote_p
    return mapping


def med(vals: list[float | None]) -> float | None:
    ok = [v for v in vals if v is not None]
    return round(statistics.median(ok), 2) if ok else None


def write_markdown(rows: list[dict], path: pathlib.Path) -> None:
    lines = [
        "# MiniCPM5-15B-A2.5B llama-split CLI 基准矩阵汇总",
        "",
        "| Case | Mode | Split | Route | Ctx | Prompt | n_p | n_g | Exit | Init (ms) | Wall (s) | PP (t/s) | TG (t/s) | Peak HTP0 | Max splits | fastrpc_err | Temp (°C) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        peak = f"{r['peak_htp_stage']}:{r['peak_htp_mib']}M" if r.get("peak_htp_mib") else "—"
        lines.append(
            f"| {r['case']} | {r['mode']} | `{r['split'] or 'single'}` | `{r['route'] or ('cpu' if r['cpu'] else 'cpu-lmhead')}` | "
            f"{r['ctx']} | {r['prompt_id']} | {r['n_prompt'] if r['n_prompt'] is not None else '—'} | "
            f"{r['n_gen'] if r['n_gen'] is not None else '—'} | {r['exit_code']} | "
            f"{r['init_ms'] if r['init_ms'] is not None else '—'} | {r['wall_s_median']:.2f} | "
            f"{r['pp_tps'] if r['pp_tps'] is not None else '—'} | {r['tg_tps'] if r['tg_tps'] is not None else '—'} | "
            f"{peak} | {r['max_splits']} | {r['fastrpc_mmap_errors']} | "
            f"{r['battery_temp_c'] if r['battery_temp_c'] is not None else '—'} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=pathlib.Path, required=True)
    ap.add_argument("--adb", default="adb")
    ap.add_argument("--serial", default="")
    ap.add_argument("--work-dir", default="/data/local/tmp/llama-split-minicpm5")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--n-pred", type=int, default=128)
    ap.add_argument("--embd", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--slots", type=int, default=1)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument("--gguf-local", type=pathlib.Path, default=None)
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("results/minicpm5_15b"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    cases = cfg["cases"]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    decoder = GgufDecoder(args.gguf_local if not args.dry_run else None)

    all_pids: set[str] = set()
    for c in cases:
        for pid in c.get("prompts", ["logic", "code", "tool_json"]):
            all_pids.add(pid)

    remote_prompt_dir = f"{args.work_dir}/prompts"
    if args.dry_run:
        prompt_map = {pid: f"{remote_prompt_dir}/{pid}.txt" for pid in all_pids}
    else:
        prompt_map = push_prompts(args.adb, args.serial, remote_prompt_dir, all_pids)

    summary_rows: list[dict] = []
    raw_records: list[dict] = []

    for c in cases:
        split = c.get("split", "")
        cpu_only = bool(c.get("cpu", False))
        route = c.get("route", "")
        ctx = int(c["ctx"])
        n_pred = int(c.get("n_pred", args.n_pred))
        runs = int(c.get("runs", args.runs))
        pids = c.get("prompts", ["logic", "code", "tool_json"])
        n_stages = (len([x for x in split.split(",") if x.strip()]) + 1) if split else 1
        mode = "cpu-single" if not split else ("cpu-split" if cpu_only else "htp-split")

        for pid in pids:
            cmd = build_remote_cmd(
                work_dir=args.work_dir,
                model_path=c["model_path"],
                split=split,
                ctx=ctx,
                route=route,
                cpu_only=cpu_only,
                remote_prompt_file=prompt_map[pid],
                n_pred=n_pred,
                embd=args.embd,
                batch=args.batch,
                slots=args.slots,
                threads=args.threads,
            )
            if args.dry_run:
                plen = len(get_prompt_text(pid))
                print(f"[dry-run] case={c['name']} mode={mode} prompt={pid}({plen} chars) ctx={ctx} n_pred={n_pred} runs={runs}")
                print(f"  cmd: {cmd}")
                summary_rows.append(
                    {
                        "case": c["name"],
                        "mode": mode,
                        "cpu": cpu_only,
                        "split": split,
                        "route": route,
                        "ctx": ctx,
                        "prompt_id": pid,
                        "n_prompt": None,
                        "n_gen": None,
                        "exit_code": 0,
                        "init_ms": None,
                        "wall_s_median": 0.0,
                        "pp_tps": None,
                        "tg_tps": None,
                        "peak_htp_stage": None,
                        "peak_htp_mib": None,
                        "max_splits": 0,
                        "fastrpc_mmap_errors": 0,
                        "battery_temp_c": None,
                        "decoded_sample": None,
                    }
                )
                continue

            print(f"[run] case={c['name']} mode={mode} prompt={pid} ctx={ctx} n_pred={n_pred} runs={runs}", flush=True)
            wall_list: list[float] = []
            metrics_list: list[dict] = []
            last_rc = 0
            sample_decoded = None

            for idx in range(1, runs + 1):
                rc, out, elapsed = run_adb_shell(args.adb, args.serial, cmd, args.timeout)
                last_rc = rc
                if split:
                    stage_logs = fetch_stage_logs(args.adb, args.serial, n_stages)
                    m = parse_split_metrics(out, stage_logs)
                else:
                    m = parse_single_metrics(out)
                decoded = decoder.decode(m["token_ids"])
                if decoded and sample_decoded is None:
                    sample_decoded = decoded
                wall_list.append(elapsed)
                metrics_list.append(m)
                raw_records.append(
                    {
                        "case": c["name"],
                        "prompt_id": pid,
                        "run": idx,
                        "exit_code": rc,
                        "wall_s": round(elapsed, 3),
                        "metrics": m,
                        "decoded": decoded,
                        "main_out_tail": out[-1000:],
                    }
                )
                print(
                    f"  run {idx}/{runs}: rc={rc} wall={elapsed:.2f}s "
                    f"pp={m['pp_tps']} tg={m['tg_tps']} peak={m['peak_htp_stage']}:{m['peak_htp_mib']}M "
                    f"fastrpc_err={m['fastrpc_mmap_errors']} temp={m['battery_temp_c']}C",
                    flush=True,
                )
                if m["fastrpc_mmap_errors"] > 0 or (rc not in (0, 2) and m["tg_tps"] is None):
                    print(f"  [stop-case] aborting remaining runs for {c['name']}/{pid} due to error", flush=True)
                    break

            summary_rows.append(
                {
                    "case": c["name"],
                    "mode": mode,
                    "cpu": cpu_only,
                    "split": split,
                    "route": route,
                    "ctx": ctx,
                    "prompt_id": pid,
                    "n_prompt": metrics_list[-1]["n_prompt"] if metrics_list else None,
                    "n_gen": metrics_list[-1]["n_gen"] if metrics_list else None,
                    "exit_code": last_rc,
                    "init_ms": med([m["init_ms"] for m in metrics_list]),
                    "wall_s_median": round(statistics.median(wall_list), 2),
                    "pp_tps": med([m["pp_tps"] for m in metrics_list]),
                    "tg_tps": med([m["tg_tps"] for m in metrics_list]),
                    "peak_htp_stage": metrics_list[-1]["peak_htp_stage"] if metrics_list else None,
                    "peak_htp_mib": med([m["peak_htp_mib"] for m in metrics_list]),
                    "max_splits": max((m["max_splits"] for m in metrics_list), default=0),
                    "fastrpc_mmap_errors": sum(m["fastrpc_mmap_errors"] for m in metrics_list),
                    "battery_temp_c": med([m["battery_temp_c"] for m in metrics_list]),
                    "decoded_sample": sample_decoded,
                }
            )

    stamp = time.strftime("%Y%m%d_%H%M%S")
    json_path = args.out_dir / f"bench_{stamp}.json"
    md_path = args.out_dir / f"bench_{stamp}.md"
    json_path.write_text(
        json.dumps({"dry_run": args.dry_run, "summary": summary_rows, "raw": raw_records}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_markdown(summary_rows, md_path)
    print(f"[ok] wrote {json_path}")
    print(f"[ok] wrote {md_path}")


if __name__ == "__main__":
    main()
