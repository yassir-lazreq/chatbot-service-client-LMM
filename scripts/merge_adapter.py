"""Merge a PEFT LoRA adapter into a base HF model using low memory.

The script streams the base model's safetensors file tensor-by-tensor (in row
chunks for adapted weights), applies each LoRA delta in float32, writes a
standalone HF model folder in bf16, and copies tokenizer/config files.

It does not load the full base model into RAM, so it works on machines with
limited free memory.

Usage:
    python scripts/merge_adapter.py \
        --base Qwen/Qwen2.5-1.5B-Instruct \
        --adapter adapters/qlora \
        --output models/qwen2.5-1.5b-qlora-merged
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import struct
import time
from pathlib import Path
from typing import Dict

import numpy as np
from safetensors import safe_open


def resolve_base(base: str) -> Path:
    """Return a local directory containing the base model's model.safetensors."""
    p = Path(base)
    if p.is_dir() and (p / "model.safetensors").exists():
        return p
    if p.is_dir() and not (p / "model.safetensors").exists():
        raise FileNotFoundError(f"model.safetensors not found in {p}")

    from huggingface_hub import snapshot_download

    try:
        local = snapshot_download(base, local_files_only=True)
    except Exception:
        local = snapshot_download(base)
    local_dir = Path(local)
    if not (local_dir / "model.safetensors").exists():
        multi = sorted(local_dir.glob("model-*.safetensors"))
        if multi:
            raise RuntimeError(
                f"Base model is sharded ({len(multi)} files); this streaming merge script expects a single model.safetensors file."
            )
        raise FileNotFoundError(f"model.safetensors not found in {local_dir}")
    return local_dir


def load_adapter_pairs(adapter_dir: Path, param_name: str = "adapter_model.safetensors"):
    """Return (config, {target_weight_name: {'A': key, 'B': key}})."""
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    if cfg.get("peft_type") != "LORA":
        raise ValueError(f"Unsupported PEFT type: {cfg.get('peft_type')}")
    if cfg.get("use_dora") or cfg.get("use_rslora") or cfg.get("fan_in_fan_out"):
        raise ValueError("Unsupported adapter options (DoRA/rsLoRA/fan_in_fan_out) for this script")

    adapter_file = adapter_dir / param_name
    if not adapter_file.exists():
        candidates = sorted(adapter_dir.glob("adapter_model*.safetensors"))
        if not candidates:
            raise FileNotFoundError(f"No adapter safetensors found in {adapter_dir}")
        adapter_file = candidates[0]

    with safe_open(str(adapter_file), framework="numpy") as af:
        keys = list(af.keys())

    pairs: Dict[str, Dict[str, str]] = {}
    for k in keys:
        kk = k[len("base_model.model.") :] if k.startswith("base_model.model.") else k
        m = re.match(r"^(.*)\.lora_([AB])\.weight$", kk)
        if not m:
            continue
        module, tag = m.groups()
        pairs.setdefault(module + ".weight", {})[tag] = k

    for target, d in pairs.items():
        if "A" not in d or "B" not in d:
            raise ValueError(f"Incomplete LoRA pair for {target}: {d.keys()}")
    return cfg, pairs, adapter_file


def bf16_chunk_to_f32(raw: bytes, rows: int, in_dim: int) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2").reshape(rows, in_dim)
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    """Round-to-nearest-even float32 -> bfloat16 bytes."""
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    bf = (rounded >> np.uint32(16)).astype("<u2")
    return bf.tobytes()


def merge_adapter(base: str, adapter: str, output: str, chunk_rows: int = 128) -> Path:
    base_dir = resolve_base(base)
    adapter_dir = Path(adapter)
    out_dir = Path(output)

    cfg, pairs, adapter_file = load_adapter_pairs(adapter_dir)
    rank = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    scale = alpha / rank
    if cfg.get("alpha_pattern") or cfg.get("rank_pattern"):
        raise ValueError("Per-layer alpha/rank patterns are not supported by this script")

    base_file = base_dir / "model.safetensors"
    with open(base_file, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header_bytes = f.read(header_len)
        header = json.loads(header_bytes.decode("utf-8"))
    data_start = 8 + header_len
    metadata = header.pop("__metadata__", None)
    tensors = header

    missing = [t for t in pairs if t not in tensors]
    if missing:
        raise ValueError(f"{len(missing)} adapter targets not found in base weights, e.g. {missing[:3]}")

    # Compute output safetensors header with sequential offsets (same order as base).
    out_header = {}
    if metadata is not None:
        out_header["__metadata__"] = metadata
    offset = 0
    for name, info in tensors.items():
        size = int(info["data_offsets"][1]) - int(info["data_offsets"][0])
        out_header[name] = {"dtype": info["dtype"], "shape": info["shape"], "data_offsets": [offset, offset + size]}
        offset += size
    total_data = offset

    out_header_bytes = json.dumps(out_header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "model.safetensors"

    print(f"[merge] base:    {base_file}")
    print(f"[merge] adapter: {adapter_file} (r={rank}, alpha={alpha:g}, scale={scale:g})")
    print(f"[merge] output:  {out_file} ({total_data / (1024**3):.2f} GiB data)")
    print(f"[merge] adapting {len(pairs)} weights / {len(tensors)} tensors")

    t0 = time.time()
    written_targets = 0
    with open(base_file, "rb") as in_f, open(out_file, "wb") as out_f:
        out_f.write(struct.pack("<Q", len(out_header_bytes)))
        out_f.write(out_header_bytes)

        with safe_open(str(adapter_file), framework="numpy") as af:
            for idx, (name, info) in enumerate(tensors.items(), 1):
                old_start = int(info["data_offsets"][0])
                old_end = int(info["data_offsets"][1])
                size = old_end - old_start
                base_dtype = info["dtype"]
                shape = info["shape"]

                if name in pairs:
                    if base_dtype != "BF16" or len(shape) != 2:
                        raise ValueError(f"Expected 2D BF16 weight for {name}, got {base_dtype} {shape}")
                    out_dim, in_dim = int(shape[0]), int(shape[1])
                    A = np.asarray(af.get_tensor(pairs[name]["A"]), dtype=np.float32)
                    B = np.asarray(af.get_tensor(pairs[name]["B"]), dtype=np.float32)
                    if A.shape != (rank, in_dim) or B.shape != (out_dim, rank):
                        raise ValueError(
                            f"LoRA shape mismatch for {name}: A={A.shape}, B={B.shape}, W={shape}, r={rank}"
                        )
                    in_f.seek(data_start + old_start)
                    row_bytes = in_dim * 2
                    for r0 in range(0, out_dim, chunk_rows):
                        rows = min(chunk_rows, out_dim - r0)
                        raw = in_f.read(rows * row_bytes)
                        if len(raw) != rows * row_bytes:
                            raise IOError(f"Short read for {name}")
                        base_chunk = bf16_chunk_to_f32(raw, rows, in_dim)
                        delta = (B[r0 : r0 + rows, :] @ A) * np.float32(scale)
                        merged = base_chunk + delta
                        out_f.write(f32_to_bf16_bytes(merged))
                    written_targets += 1
                else:
                    in_f.seek(data_start + old_start)
                    remaining = size
                    while remaining > 0:
                        block = in_f.read(min(8 * 1024 * 1024, remaining))
                        if not block:
                            raise IOError(f"Short read for {name}")
                        out_f.write(block)
                        remaining -= len(block)

                if idx % 50 == 0 or idx == len(tensors):
                    rate = idx / max(time.time() - t0, 1e-6)
                    print(f"[merge] {idx}/{len(tensors)} tensors, {written_targets} merged ({rate:.1f} tensors/s)")

    # Copy tokenizer/config files (everything small next to model.safetensors)
    copied = []
    for p in sorted(base_dir.iterdir()):
        if not p.is_file():
            continue
        if p.name.endswith(".safetensors") or p.name.endswith(".bin") or p.name.startswith("model-"):
            continue
        if p.suffix in {".json", ".txt"} or p.name in {"merges.txt"}:
            shutil.copy2(p, out_dir / p.name)
            copied.append(p.name)

    print(f"[merge] done in {time.time() - t0:.1f}s; merged {written_targets} weights; copied files: {', '.join(copied)}")
    print(f"[merge] output dir: {out_dir}")
    return out_dir


def main():
    parser = argparse.ArgumentParser(description="Low-memory PEFT LoRA merge into a standalone HF bf16 model")
    parser.add_argument("--base", default="Qwen/Qwen2.5-1.5B-Instruct", help="Base model id or local dir")
    parser.add_argument("--adapter", default="adapters/qlora", help="PEFT adapter directory")
    parser.add_argument("--output", default="models/qwen2.5-1.5b-qlora-merged", help="Output model directory")
    parser.add_argument("--chunk-rows", type=int, default=128, help="Rows per streaming chunk")
    args = parser.parse_args()
    merge_adapter(args.base, args.adapter, args.output, chunk_rows=args.chunk_rows)


if __name__ == "__main__":
    main()
