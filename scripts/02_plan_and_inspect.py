#!/usr/bin/env python3
"""Phase 1: 解析 MiniCPM5-15B-A2.5B GGUF 元数据与逐层字节，并调用 plan_split.py 生成切分方案。"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import subprocess
import sys

MIB = 1048576.0


def get_kv(reader, key: str, default=None):
    field = reader.fields.get(key)
    if field is None:
        return default
    try:
        vals = field.parts[field.data[0]]
        if hasattr(vals, "tobytes"):
            raw = vals.tobytes()
            if field.types and str(field.types[0]).endswith("STRING"):
                return raw.decode("utf-8", errors="replace")
        if hasattr(vals, "tolist"):
            lst = vals.tolist()
            if len(lst) == 1:
                return lst[0]
            return lst
        return vals
    except Exception:
        return default


def inspect_gguf(gguf_path: pathlib.Path) -> dict:
    try:
        import gguf  # type: ignore
    except ImportError:
        sys.exit("ERROR: missing python package 'gguf'. Install with: pip install gguf")

    reader = gguf.GGUFReader(str(gguf_path))
    arch = str(get_kv(reader, "general.architecture", "unknown"))
    prefix = arch
    n_layer = int(get_kv(reader, f"{prefix}.block_count", 0) or 0)
    n_embd = int(get_kv(reader, f"{prefix}.embedding_length", 0) or 0)
    n_head_kv = int(get_kv(reader, f"{prefix}.attention.head_count_kv", 0) or 0)
    n_head = int(get_kv(reader, f"{prefix}.attention.head_count", 0) or 0)
    key_len = int(get_kv(reader, f"{prefix}.attention.key_length", 0) or 0)
    val_len = int(get_kv(reader, f"{prefix}.attention.value_length", 0) or 0)
    ctx_train = int(get_kv(reader, f"{prefix}.context_length", 0) or 0)
    expert_count = int(get_kv(reader, f"{prefix}.expert_count", 0) or 0)
    expert_used = int(get_kv(reader, f"{prefix}.expert_used_count", 0) or 0)

    head_dim = key_len or (n_embd // n_head if n_head else 0)
    v_dim = val_len or head_dim
    # FP16 K+V per 1024 tokens across all layers (bytes -> MiB)
    kv_mib_per_1k = (
        n_layer * n_head_kv * (head_dim + v_dim) * 2 * 1024 / MIB
        if (n_layer and n_head_kv and head_dim)
        else 28.0
    )

    per_layer = collections.defaultdict(int)
    per_layer_experts = collections.defaultdict(int)
    other = {}
    for t in reader.tensors:
        m = re.match(r"blk\.(\d+)\.(.+)$", t.name)
        if m:
            idx = int(m.group(1))
            per_layer[idx] += t.n_bytes
            if "exps" in m.group(2) or "ffn_gate_inp" in m.group(2):
                per_layer_experts[idx] += t.n_bytes
        else:
            other[t.name] = t.n_bytes

    layer_count = n_layer or len(per_layer)
    layers_mib = [round(per_layer[i] / MIB, 2) for i in range(layer_count)]
    dense_layers = [i for i in range(layer_count) if per_layer_experts.get(i, 0) == 0]
    moe_layers = [i for i in range(layer_count) if per_layer_experts.get(i, 0) > 0]

    return {
        "gguf": str(gguf_path),
        "file_size_gib": round(gguf_path.stat().st_size / (1024**3), 3),
        "architecture": arch,
        "block_count": layer_count,
        "embedding_length": n_embd,
        "head_count": n_head,
        "head_count_kv": n_head_kv,
        "head_dim_k": head_dim,
        "head_dim_v": v_dim,
        "context_length_train": ctx_train,
        "expert_count": expert_count,
        "expert_used_count": expert_used,
        "fp16_kv_mib_per_1k_est": round(kv_mib_per_1k, 2),
        "token_embd_mib": round(other.get("token_embd.weight", 0) / MIB, 2),
        "output_weight_mib": round(other.get("output.weight", 0) / MIB, 2),
        "dense_layer_indices": dense_layers,
        "moe_layer_count": len(moe_layers),
        "layer_mib_min": min(layers_mib) if layers_mib else 0.0,
        "layer_mib_max": max(layers_mib) if layers_mib else 0.0,
        "layers_mib": layers_mib,
    }


def run_planner(
    plan_split_py: pathlib.Path,
    gguf_path: pathlib.Path,
    ctx: int,
    kv_mib_per_1k: float,
    va_first: int,
    va_mid: int,
    va_last: int,
    batch: int,
    slots: int,
    lmhead: str,
) -> str:
    cmd = [
        sys.executable,
        str(plan_split_py),
        str(gguf_path),
        "--ctx",
        str(ctx),
        "--batch",
        str(batch),
        "--slots",
        str(slots),
        "--va-first",
        str(va_first),
        "--va",
        str(va_mid),
        "--va-last",
        str(va_last),
        "--kv-mib-per-1k",
        f"{kv_mib_per_1k:.2f}",
        "--lmhead",
        lmhead,
    ]
    res = subprocess.run(cmd, text=True, capture_output=True)
    header = f"$ {' '.join(cmd)}\n"
    if res.returncode != 0:
        return header + f"[exit {res.returncode}]\n{res.stdout}\n{res.stderr}"
    return header + res.stdout


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf", type=pathlib.Path)
    ap.add_argument("--ctxs", default="1024,4096,8192,16384,32768")
    ap.add_argument("--va-first", type=int, default=1500)
    ap.add_argument("--va", type=int, default=1800)
    ap.add_argument("--va-last", type=int, default=1950)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--slots", type=int, default=1)
    ap.add_argument("--lmhead", choices=("auto", "htp", "cpu"), default="auto")
    ap.add_argument("--plan-split", type=pathlib.Path, default=None, help="path to llama-split/plan_split.py")
    ap.add_argument("--out-json", type=pathlib.Path, default=None)
    args = ap.parse_args()

    if not args.gguf.is_file():
        sys.exit(f"ERROR: file not found: {args.gguf}")

    info = inspect_gguf(args.gguf)
    print(f"=== GGUF INSPECT: {args.gguf.name} ===")
    for k in (
        "file_size_gib",
        "architecture",
        "block_count",
        "embedding_length",
        "head_count",
        "head_count_kv",
        "expert_count",
        "expert_used_count",
        "fp16_kv_mib_per_1k_est",
        "token_embd_mib",
        "output_weight_mib",
        "dense_layer_indices",
        "moe_layer_count",
        "layer_mib_min",
        "layer_mib_max",
    ):
        print(f"  {k}: {info[k]}")

    repo_root = pathlib.Path(__file__).resolve().parents[1]
    plan_py = args.plan_split or (repo_root.parent / "llama-split" / "plan_split.py")
    if not plan_py.is_file():
        sys.exit(f"ERROR: plan_split.py not found at {plan_py}; pass --plan-split <path>")
    plans = {}
    for raw_ctx in args.ctxs.split(","):
        ctx = int(raw_ctx.strip())
        out = run_planner(
            plan_py,
            args.gguf,
            ctx=ctx,
            kv_mib_per_1k=info["fp16_kv_mib_per_1k_est"],
            va_first=args.va_first,
            va_mid=args.va,
            va_last=args.va_last,
            batch=args.batch,
            slots=args.slots,
            lmhead=args.lmhead,
        )
        plans[str(ctx)] = out
        print(f"\n--- PLAN ctx={ctx} ---")
        print(out.strip())

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {"inspect": info, "plans": plans}
        args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[ok] wrote {args.out_json}")


if __name__ == "__main__":
    main()
