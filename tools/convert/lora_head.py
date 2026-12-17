"""Compile a PEFT lm_head adapter to a Q8_0 output projection for AmperiteK."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from model_sections import ConvertError, publish_pack, q8_0, read_safetensors_header, stage_pack
from model_file import HEADER_BYTES, ModelFile


def tensor(path, header, key, shape):
    entries, start = header
    t = entries[key]
    dtype = {"BF16": "<u2", "F16": "<f2", "F32": "<f4"}.get(t["dtype"])
    a, b = t["data_offsets"]
    if not dtype or t["shape"] != list(shape) or b - a != math.prod(shape) * np.dtype(dtype).itemsize:
        raise ValueError(f"{key}: expected a floating-point tensor of shape {shape}")
    return np.memmap(path, dtype=dtype, mode="r", offset=start + a, shape=shape)


def f32(x):
    if x.dtype == np.dtype("<u2"):
        return (x.astype("<u4") << 16).view("<f4")
    return np.asarray(x, dtype=np.float32)


def adapter_weights(folder, cols, rows, scale):
    config = json.loads((folder / "adapter_config.json").read_bytes())
    if (config.get("peft_type") != "LORA" or config.get("target_modules") != ["lm_head"]
            or config.get("bias", "none") != "none" or any(config.get(k) for k in (
                "modules_to_save", "fan_in_fan_out", "use_dora", "lora_bias", "rank_pattern",
                "alpha_pattern", "use_qalora", "alora_invocation_tokens"))):
        raise ValueError("expected a PEFT LoRA targeting only lm_head, without bias or extra modules")
    rank, alpha = config["r"], config["lora_alpha"]
    if type(rank) is not int or rank <= 0 or type(alpha) not in (int, float) or not math.isfinite(alpha):
        raise ValueError("invalid LoRA rank or alpha")
    factor = scale * alpha / (math.sqrt(rank) if config.get("use_rslora") else rank)
    if not math.isfinite(factor) or abs(factor) > np.finfo(np.float32).max:
        raise ValueError("invalid LoRA scaling")
    path = folder / "adapter_model.safetensors"
    header = read_safetensors_header(path)
    names = set(header[0]) - {"__metadata__"}
    for prefix in ("base_model.model.", "model.", ""):
        ka, kb = (f"{prefix}lm_head.lora_{side}.weight" for side in "AB")
        if names == {ka, kb}:
            break
    else:
        raise ValueError("expected exactly lm_head.lora_A.weight and lm_head.lora_B.weight")
    a = f32(tensor(path, header, ka, (rank, cols)))
    b = tensor(path, header, kb, (rows, rank))
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return a, b, np.float32(factor), digest


def compile_head(base: Path, checkpoint: Path, adapter: Path, out: Path, scale=1.0):
    if out.exists():
        raise FileExistsError(f"{out} exists; choose another output name")
    pack = ModelFile(base)
    if not pack.verify("meta"):
        raise ValueError("base metadata checksum mismatch")
    meta = json.loads(pack.read("meta"))
    head = meta["tensors"]["output.weight"]
    cols, rows = head["shape"]
    off, size = pack.section("gguf")
    row_bytes = cols // 32 * 34
    if ("head_i8" in meta or head["type"] != "Q8_0" or head["type_id"] != 8 or cols % 32
            or cols <= 0 or rows <= 0 or head["bytes"] != rows * row_bytes
            or not 0 <= head["offset"] <= size - head["bytes"]):
        raise ValueError("base must have a Q8_0 output.weight")
    key = "lm_head.weight"
    if checkpoint.is_dir():
        index = checkpoint / "model.safetensors.index.json"
        shard = json.loads(index.read_bytes())["weight_map"][key] if index.exists() else "model.safetensors"
        checkpoint = checkpoint / shard
    weights = tensor(checkpoint, read_safetensors_header(checkpoint), key, (rows, cols))
    a, b, factor, digest = adapter_weights(adapter, cols, rows, scale)
    old_hash = hashlib.sha256()

    def blocks():
        with base.open("rb") as f, np.errstate(over="raise", invalid="raise"):
            f.seek(off + head["offset"])
            for first in range(0, rows, 1024):
                part = slice(first, first + 1024)
                w = f32(weights[part])
                original = f.read(len(w) * row_bytes)
                if not np.isfinite(w).all() or original != q8_0(w):
                    raise ValueError(f"checkpoint differs from base at output block {first}")
                old_hash.update(original)
                merged = w + (f32(b[part]) @ a) * factor
                if not np.isfinite(merged).all():
                    raise ValueError("non-finite LoRA output")
                yield q8_0(merged)

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp, writer = stage_pack(out)
    try:
        writer.add_file("amperitek/base.v1", base, 0, HEADER_BYTES)
        writer.add_chunks("output.weight", blocks())
        info = {"format": "amperitek.lora-head.v1", "type": "Q8_0", "shape": [cols, rows],
                "adapter": adapter.name, "adapter_sha256": digest, "rank": len(a),
                "scale": scale, "factor": float(factor), "base_head_sha256": old_hash.hexdigest(),
                "head_sha256": writer.entries[-1][-1].hex()}
        writer.add_bytes("meta", json.dumps(info, allow_nan=False).encode())
        writer.close()
        check = ModelFile(tmp)
        if check.section("output.weight")[1] != head["bytes"] or not all(check.verify(k) for k in check.names()):
            raise ValueError("output verification failed")
        publish_pack(tmp, out, force=False)
        return info
    finally:
        writer.f.close()
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="original .basalt pack")
    parser.add_argument("--checkpoint", type=Path, required=True, help="checkpoint folder or original lm_head shard")
    parser.add_argument("--adapter", type=Path, required=True, help="PEFT directory")
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("-o", "--output", type=Path, required=True, help="new .aklora file")
    args = parser.parse_args()
    try:
        print(json.dumps(compile_head(args.base, args.checkpoint, args.adapter, args.output, args.scale), indent=2))
    except (OSError, ValueError, KeyError, ConvertError, FloatingPointError) as e:
        parser.error(str(e))
