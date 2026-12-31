#!/usr/bin/env python3
"""
hf_to_lychee.py — Convert HuggingFace models (Dense, MoE, Mamba/SSM, Hybrid, GPT-2, Gemma, Qwen, Phi, DeepSeek, Mixtral)
into ultra-compact `.lychee` model files.

Usage:
  python hf_to_lychee.py --input ./my-hf-model --output model.lychee --profile balanced
  python hf_to_lychee.py --input Qwen/Qwen2.5-0.5B-Instruct --output qwen.lychee --profile ultra
  python hf_to_lychee.py --input ./mixtral-moe --output mixtral.lychee --profile extreme
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

from lychee.architectures import map_hf_tensor, normalize_hf_config
from lychee.format import LycheeWriter, QuantType
from lychee.quant import PROFILES, choose_quant_type, quantize_tensor
from lychee.tokenizer import extract_hf_tokenizer


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def _iter_hf_tensors(model_dir: Path) -> Iterator[Tuple[str, np.ndarray]]:
    """Stream tensors from safetensors or PyTorch checkpoints as float32 numpy arrays."""
    st_files = sorted(model_dir.glob("*.safetensors"))
    if st_files:
        # Prefer lightweight numpy/pure-Python safetensors reader (avoids importing multi-GB torch/CUDA DLLs)
        from safetensors import safe_open

        for st_path in st_files:
            try:
                with safe_open(str(st_path), framework="np") as f:
                    for key in f.keys():
                        arr = f.get_tensor(key)
                        yield key, arr.astype(np.float32, copy=False)
            except TypeError:
                # Pure-Python safetensors BF16 reader fallback (no torch needed)
                raw = st_path.read_bytes()
                header_len = int.from_bytes(raw[:8], "little")
                header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
                data_start = 8 + header_len
                for key, meta in header.items():
                    if key == "__metadata__":
                        continue
                    dt = meta["dtype"]
                    shape = tuple(meta["shape"])
                    s0, s1 = meta["data_offsets"]
                    buf = memoryview(raw)[data_start + s0 : data_start + s1]
                    if dt == "BF16":
                        u16 = np.frombuffer(buf, dtype="<u2").reshape(shape)
                        yield key, _bf16_u16_to_f32(u16)
                    elif dt == "F16":
                        yield key, np.frombuffer(buf, dtype="<f2").reshape(shape).astype(np.float32)
                    elif dt == "F32":
                        yield key, np.frombuffer(buf, dtype="<f4").reshape(shape).copy()
                    else:
                        raise TypeError(f"Unsupported safetensors dtype '{dt}' without PyTorch")
        return

    # Fallback: PyTorch .bin / .pt checkpoints
    bin_files = sorted(
        list(model_dir.glob("pytorch_model*.bin")) + list(model_dir.glob("model*.pt"))
    )
    if not bin_files:
        raise FileNotFoundError(
            f"No .safetensors or pytorch_model*.bin weights found in {model_dir}"
        )

    import torch

    for bin_path in bin_files:
        state = torch.load(str(bin_path), map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        for key, val in state.items():
            if hasattr(val, "detach"):
                yield key, val.detach().to(torch.float32).numpy()


def _resolve_model_dir(input_spec: str) -> Path:
    p = Path(input_spec)
    if p.exists() and p.is_dir():
        return p
    # Attempt HuggingFace Hub download
    try:
        from huggingface_hub import snapshot_download

        print(f"[lychee] Downloading HuggingFace repo '{input_spec}'...")
        local = snapshot_download(repo_id=input_spec)
        return Path(local)
    except Exception as exc:
        raise FileNotFoundError(
            f"Input '{input_spec}' is not an existing local directory and could not be downloaded from HF Hub: {exc}"
        ) from exc


def convert_hf_to_lychee(
    input_spec: str,
    output_path: str | Path,
    profile: str = "balanced",
    force_quant: Optional[str] = None,
    verbose: bool = True,
) -> Dict:
    t0 = time.perf_counter()
    model_dir = _resolve_model_dir(input_spec)
    cfg_path = model_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing config.json in {model_dir}")

    hf_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    arch, canonical_cfg = normalize_hf_config(hf_cfg)
    tokenizer_data = extract_hf_tokenizer(model_dir, hf_cfg)

    force_dtype: Optional[QuantType] = None
    if force_quant:
        force_dtype = QuantType[force_quant.upper()]

    num_layers = canonical_cfg["num_hidden_layers"]
    model_name = hf_cfg.get("_name_or_path") or model_dir.name

    metadata = {
        "architecture": arch,
        "model_name": model_name,
        "source_format": "huggingface",
        "quant_profile": profile if force_dtype is None else force_dtype.name,
        "config": canonical_cfg,
    }

    if verbose:
        print(f"[lychee] Converting HuggingFace model: {model_name}")
        print(
            f"         Arch={arch} | Layers={num_layers} | Hidden={canonical_cfg['hidden_size']} "
            f"| Vocab={canonical_cfg['vocab_size']} | Profile={metadata['quant_profile']}"
        )
        if canonical_cfg["num_experts"] > 0:
            print(
                f"         MoE: {canonical_cfg['num_experts']} experts "
                f"(top-{canonical_cfg['num_experts_per_tok']})"
                + (
                    f" + shared_expert({canonical_cfg['shared_expert_intermediate_size']})"
                    if canonical_cfg["shared_expert_intermediate_size"] > 0
                    else ""
                )
            )
        if any("mamba" in lt for lt in canonical_cfg["layer_types"]):
            n_mamba = sum(1 for lt in canonical_cfg["layer_types"] if "mamba" in lt)
            n_attn = num_layers - n_mamba
            print(
                f"         Hybrid/SSM: {n_mamba} Mamba layers, {n_attn} Attention layers "
                f"(d_state={canonical_cfg['ssm_d_state']}, d_conv={canonical_cfg['ssm_d_conv']})"
            )

    writer = LycheeWriter(output_path, metadata=metadata, tokenizer=tokenizer_data)
    seen_names: set[str] = set()
    has_output_weight = False
    raw_fp16_bytes = 0

    for hf_name, arr in _iter_hf_tensors(model_dir):
        mapped = map_hf_tensor(hf_name, arr, arch, canonical_cfg)
        for cname, tensor in mapped:
            if cname in seen_names:
                continue
            seen_names.add(cname)
            if cname == "output.weight":
                has_output_weight = True

            # Auto-detect whether FFN is gated if ffn_gate appears
            if ".ffn_gate." in cname and not canonical_cfg.get("ffn_gated"):
                canonical_cfg["ffn_gated"] = True

            # Auto-detect tie_word_embeddings if lm_head is absent later
            qtype = choose_quant_type(
                cname, tensor.shape, num_layers, profile=profile, force_dtype=force_dtype
            )
            payload = quantize_tensor(tensor, qtype)
            writer.add_tensor(cname, qtype, tensor.shape, payload)
            raw_fp16_bytes += int(tensor.size) * 2

    if not has_output_weight:
        canonical_cfg["tie_word_embeddings"] = True
        writer.metadata["config"]["tie_word_embeddings"] = True

    summary = writer.write()
    elapsed = time.perf_counter() - t0
    summary["elapsed_sec"] = round(elapsed, 3)
    summary["fp16_equivalent_bytes"] = raw_fp16_bytes

    if verbose:
        mb = summary["file_size_bytes"] / (1024 * 1024)
        fp16_mb = raw_fp16_bytes / (1024 * 1024)
        print(
            f"[lychee] Wrote {output_path} ({mb:.2f} MB vs {fp16_mb:.2f} MB FP16) | "
            f"{summary['avg_bits_per_weight']:.2f} bpw | "
            f"{summary['compression_vs_fp16']:.2f}x smaller than FP16 | {elapsed:.2f}s"
        )
        print(f"         Quantization mix (params): {summary['quant_param_counts']}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert a HuggingFace model (Dense, MoE, Mamba/SSM, Hybrid) to .lychee format."
    )
    parser.add_argument("-i", "--input", required=True, help="Local HF model directory or HF Hub repo ID")
    parser.add_argument("-o", "--output", required=True, help="Output .lychee file path")
    parser.add_argument(
        "-p",
        "--profile",
        default="balanced",
        choices=list(PROFILES.keys()),
        help="Mixed-precision compression profile (default: balanced)",
    )
    parser.add_argument(
        "-q",
        "--quant",
        default=None,
        choices=[q.name for q in QuantType],
        help="Force a specific quant type for all 2D+ weight tensors (overrides profile)",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress progress output")
    args = parser.parse_args()

    convert_hf_to_lychee(
        input_spec=args.input,
        output_path=args.output,
        profile=args.profile,
        force_quant=args.quant,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()
