#!/usr/bin/env python3
"""
gguf_to_lychee.py — Convert `.gguf` models (Dense, MoE, Mamba/SSM, Hybrid) into
ultra-compact `.lychee` files.

Supports all GGUF quantization types (F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0,
Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ*) by dequantizing and re-quantizing with Lychee's
importance-aware mixed-precision schemes.

Usage:
  python gguf_to_lychee.py --input model.gguf --output model.lychee --profile balanced
  python gguf_to_lychee.py --input mixtral-8x7b.gguf --output mixtral.lychee --profile ultra
"""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import gguf
import numpy as np

from lychee.architectures import map_gguf_tensor
from lychee.format import LycheeWriter, QuantType
from lychee.quant import PROFILES, choose_quant_type, quantize_tensor
from lychee.tokenizer import _detect_chat_format


def _kv_val(reader: gguf.GGUFReader, key: str, default: Any = None) -> Any:
    field = reader.fields.get(key)
    if field is None:
        return default
    # GGUFReader stores parts; for scalar strings/numbers use contents() if available
    if hasattr(field, "contents"):
        return field.contents()
    val = field.parts[field.data[0]]
    if isinstance(val, np.ndarray):
        if val.dtype == np.uint8:
            return bytes(val).decode("utf-8", errors="replace")
        if val.size == 1:
            return val.item()
        return val.tolist()
    return val


def _extract_gguf_tokenizer(reader: gguf.GGUFReader, arch: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
    tok_model = str(_kv_val(reader, "tokenizer.ggml.model", "llama")).lower()
    tokens_raw = _kv_val(reader, "tokenizer.ggml.tokens", [])
    tokens: List[str] = [
        t.decode("utf-8", errors="replace") if isinstance(t, (bytes, bytearray)) else str(t)
        for t in (tokens_raw or [])
    ]
    scores_raw = _kv_val(reader, "tokenizer.ggml.scores", [])
    scores: List[float] = [float(s) for s in (scores_raw or [])]
    merges_raw = _kv_val(reader, "tokenizer.ggml.merges", [])
    merges: List[str] = [
        m.decode("utf-8", errors="replace") if isinstance(m, (bytes, bytearray)) else str(m)
        for m in (merges_raw or [])
    ]
    token_types = _kv_val(reader, "tokenizer.ggml.token_type", [])

    special_tokens: Dict[str, int] = {}
    if token_types and len(token_types) == len(tokens):
        for idx, tt in enumerate(token_types):
            # GGUF token type 3 = CONTROL, 4 = USER_DEFINED
            if int(tt) == 3:
                special_tokens[tokens[idx]] = idx

    bos_id = _kv_val(reader, "tokenizer.ggml.bos_token_id", -1)
    eos_id = _kv_val(reader, "tokenizer.ggml.eos_token_id", -1)
    pad_id = _kv_val(reader, "tokenizer.ggml.padding_token_id", -1)
    add_bos = _kv_val(reader, "tokenizer.ggml.add_bos_token", bos_id is not None and int(bos_id) >= 0)
    chat_template = _kv_val(reader, "tokenizer.chat_template", "")

    eos_ids: List[int] = []
    if eos_id is not None and int(eos_id) >= 0:
        eos_ids.append(int(eos_id))
    for stop_tok in ("<|im_end|>", "<|eot_id|>", "<|endoftext|>", "<end_of_turn>", "<|end|>"):
        if stop_tok in special_tokens and special_tokens[stop_tok] not in eos_ids:
            eos_ids.append(special_tokens[stop_tok])

    if not tokens:
        vocab_size = int(cfg.get("vocab_size", 256))
        tokens = [chr(i) if 32 <= i < 127 else f"<0x{i:02X}>" for i in range(min(256, vocab_size))]
        while len(tokens) < vocab_size:
            tokens.append(f"<tok_{len(tokens)}>")

    byte_level = tok_model in ("gpt2", "bpe") or "Ġ" in "".join(tokens[:500])
    spm_space = tok_model in ("llama", "spm", "t5") or "▁" in "".join(tokens[:500])
    lychee_tok_type = "bpe" if (merges or byte_level) else ("unigram" if scores else "byte")

    return {
        "type": lychee_tok_type,
        "vocab": tokens,
        "merges": merges,
        "scores": scores,
        "special_tokens": special_tokens,
        "bos_id": int(bos_id) if bos_id is not None else -1,
        "eos_id": int(eos_id) if eos_id is not None else -1,
        "eos_ids": eos_ids,
        "pad_id": int(pad_id) if pad_id is not None else -1,
        "add_bos": bool(add_bos),
        "byte_level": byte_level,
        "spm_space": spm_space,
        "chat_format": _detect_chat_format(str(chat_template or ""), special_tokens, {"model_type": arch}),
    }


def _extract_gguf_config(reader: gguf.GGUFReader, tensor_names: set[str]) -> tuple[str, Dict[str, Any]]:
    raw_arch = str(_kv_val(reader, "general.architecture", "llama")).lower()
    p = raw_arch

    def g(suffix: str, default: Any = None) -> Any:
        return _kv_val(reader, f"{p}.{suffix}", default)

    vocab_size = int(
        g("vocab_size")
        or len(_kv_val(reader, "tokenizer.ggml.tokens", []) or [])
        or 32000
    )
    hidden_size = int(g("embedding_length", 512))
    num_layers = int(g("block_count", 1))
    num_heads = int(g("attention.head_count", max(1, hidden_size // 64)))
    num_kv_heads = int(g("attention.head_count_kv", num_heads))
    head_dim = int(g("attention.key_length") or (hidden_size // max(1, num_heads)))
    intermediate_size = int(g("feed_forward_length", 4 * hidden_size))
    max_pos = int(g("context_length", 2048))

    # Norm type
    is_ln = raw_arch in ("gpt2", "gptneox", "phi2", "rwkv")
    norm_type = "layernorm" if is_ln else ("rmsnorm_plus1" if raw_arch.startswith("gemma") else "rmsnorm")
    norm_eps = float(
        g("attention.layer_norm_rms_epsilon")
        or g("attention.layer_norm_epsilon")
        or 1e-5
    )

    # Activation & gating
    if raw_arch.startswith("gemma"):
        hidden_act = "gelu_tanh"
        ffn_gated = True
    elif raw_arch in ("gpt2", "gptneox", "phi2"):
        hidden_act = "gelu_tanh"
        ffn_gated = False
    else:
        hidden_act = "silu"
        ffn_gated = any(
            ".ffn_gate." in n or ".ffn_gate_exps." in n or ".exp." in n for n in tensor_names
        )

    # RoPE
    rope_theta = float(g("rope.freq_base", 10000.0))
    rope_dim = int(g("rope.dimension_count", head_dim))
    if raw_arch in ("gpt2", "mamba", "rwkv"):
        rope_style = "none"
    elif raw_arch in ("qwen2", "qwen3", "qwen2moe", "qwen3moe", "gemma", "gemma2", "gemma3", "phi3", "gptneox"):
        rope_style = "neox"
    else:
        # Classic llama.cpp GGUFs store LLaMA/Mistral/Mixtral weights in interleaved normal RoPE
        rope_style = str(g("rope.style", "normal"))

    # MoE
    num_experts = int(g("expert_count", 0))
    num_experts_per_tok = int(g("expert_used_count", 2 if num_experts > 0 else 0))
    moe_intermediate_size = int(g("expert_feed_forward_length", intermediate_size))
    shared_expert_intermediate_size = int(g("expert_shared_feed_forward_length", 0))
    norm_topk_prob = bool(g("expert_weights_norm", num_experts > 0))
    router_act = "sigmoid" if int(g("expert_gating_func", 1)) == 2 else "softmax"

    # Special features
    sliding_window = int(g("attention.sliding_window", 0))
    attn_logit_softcap = float(g("attn_logit_softcapping", 0.0))
    final_logit_softcap = float(g("final_logit_softcapping", 0.0))
    embed_scale = float(hidden_size ** 0.5) if raw_arch.startswith("gemma") else 1.0
    tie_word_embeddings = "output.weight" not in tensor_names

    # SSM / Mamba
    ssm_d_state = int(g("ssm.state_size", 16))
    ssm_d_conv = int(g("ssm.conv_kernel", 4))
    ssm_d_inner = int(g("ssm.inner_size", hidden_size * 2))
    ssm_dt_rank = int(g("ssm.time_step_rank", max(1, (hidden_size + 15) // 16)))

    # Infer per-layer types directly from present tensors (works for ANY hybrid/MoE!)
    layer_types: List[str] = []
    for i in range(num_layers):
        has_ssm = f"blk.{i}.ssm_in.weight" in tensor_names
        has_moe = f"blk.{i}.ffn_gate_inp.weight" in tensor_names
        base = "mamba" if has_ssm else "attention"
        layer_types.append(f"{base}_moe" if has_moe else base)

    # Canonical arch name
    arch = raw_arch
    if any("mamba" in lt for lt in layer_types) and any("attention" in lt for lt in layer_types):
        arch = "hybrid"
    elif num_experts > 0 and arch == "llama":
        arch = "mixtral"

    cfg: Dict[str, Any] = {
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "max_position_embeddings": max_pos,
        "norm_type": norm_type,
        "norm_eps": norm_eps,
        "hidden_act": hidden_act,
        "ffn_gated": ffn_gated,
        "rope_theta": rope_theta,
        "rope_dim": rope_dim,
        "rope_style": rope_style,
        "use_pos_embd": "pos_embd.weight" in tensor_names,
        "tie_word_embeddings": tie_word_embeddings,
        "embed_scale": embed_scale,
        "sliding_window": sliding_window,
        "attn_logit_softcap": attn_logit_softcap,
        "final_logit_softcap": final_logit_softcap,
        "num_experts": num_experts,
        "num_experts_per_tok": num_experts_per_tok,
        "moe_intermediate_size": moe_intermediate_size,
        "shared_expert_intermediate_size": shared_expert_intermediate_size,
        "norm_topk_prob": norm_topk_prob,
        "router_act": router_act,
        "ssm_d_state": ssm_d_state,
        "ssm_d_conv": ssm_d_conv,
        "ssm_d_inner": ssm_d_inner,
        "ssm_dt_rank": ssm_dt_rank,
        "layer_types": layer_types,
    }
    return arch, cfg


def _dequantize_gguf_tensor(tensor: Any) -> np.ndarray:
    """Dequantize a GGUFReader tensor to float32 numpy array with canonical shape."""
    ttype = tensor.tensor_type
    if ttype == gguf.GGMLQuantizationType.F32:
        arr = np.array(tensor.data, dtype=np.float32, copy=True)
    elif ttype == gguf.GGMLQuantizationType.F16:
        arr = np.array(tensor.data, dtype=np.float32)
    elif ttype == gguf.GGMLQuantizationType.BF16:
        u16 = np.asarray(tensor.data).view(np.uint16)
        arr = (u16.astype(np.uint32) << 16).view(np.float32)
    else:
        arr = gguf.quants.dequantize(tensor.data, ttype).astype(np.float32, copy=False)

    # Some GGUF writers pad tensors to 4D with trailing 1s (which become leading 1s in numpy,
    # e.g. (1, 1, 1, 1024) for 1D norms or (1, 1, 32768, 1024) for 2D matrices). Strip them!
    while arr.ndim > 1 and arr.shape[0] == 1:
        arr = arr.squeeze(axis=0)
    return arr


def convert_gguf_to_lychee(
    input_path: str | Path,
    output_path: str | Path,
    profile: str = "balanced",
    force_quant: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    in_path = Path(input_path)
    if not in_path.exists():
        raise FileNotFoundError(f"GGUF file not found: {in_path}")

    reader = gguf.GGUFReader(str(in_path), "r")
    try:
        tensor_names = {t.name for t in reader.tensors}
        arch, canonical_cfg = _extract_gguf_config(reader, tensor_names)
        tokenizer_data = _extract_gguf_tokenizer(reader, arch, canonical_cfg)

        force_dtype: Optional[QuantType] = None
        if force_quant:
            force_dtype = QuantType[force_quant.upper()]

        num_layers = canonical_cfg["num_hidden_layers"]
        model_name = str(_kv_val(reader, "general.name", in_path.stem))

        metadata = {
            "architecture": arch,
            "model_name": model_name,
            "source_format": "gguf",
            "quant_profile": profile if force_dtype is None else force_dtype.name,
            "config": canonical_cfg,
        }

        if verbose:
            print(f"[lychee] Converting GGUF model: {model_name}")
            print(
                f"         Arch={arch} | Layers={num_layers} | Hidden={canonical_cfg['hidden_size']} "
                f"| Vocab={canonical_cfg['vocab_size']} | Profile={metadata['quant_profile']}"
            )
            if canonical_cfg["num_experts"] > 0:
                print(
                    f"         MoE: {canonical_cfg['num_experts']} experts "
                    f"(top-{canonical_cfg['num_experts_per_tok']})"
                )

        writer = LycheeWriter(output_path, metadata=metadata, tokenizer=tokenizer_data)
        raw_fp16_bytes = 0

        for tensor in reader.tensors:
            arr = _dequantize_gguf_tensor(tensor)
            for cname, sub_arr in map_gguf_tensor(tensor.name, arr):
                qtype = choose_quant_type(
                    cname, sub_arr.shape, num_layers, profile=profile, force_dtype=force_dtype
                )
                payload = quantize_tensor(sub_arr, qtype)
                writer.add_tensor(cname, qtype, sub_arr.shape, payload)
                raw_fp16_bytes += int(sub_arr.size) * 2

        summary = writer.write()
    finally:
        del reader
        gc.collect()

    elapsed = time.perf_counter() - t0
    summary["elapsed_sec"] = round(elapsed, 3)
    summary["fp16_equivalent_bytes"] = raw_fp16_bytes

    if verbose:
        mb = summary["file_size_bytes"] / (1024 * 1024)
        src_mb = in_path.stat().st_size / (1024 * 1024)
        print(
            f"[lychee] Wrote {output_path} ({mb:.2f} MB vs {src_mb:.2f} MB source GGUF) | "
            f"{summary['avg_bits_per_weight']:.2f} bpw | "
            f"{summary['compression_vs_fp16']:.2f}x smaller than FP16 | {elapsed:.2f}s"
        )
        print(f"         Quantization mix (params): {summary['quant_param_counts']}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert a .gguf model (Dense, MoE, Mamba/SSM, Hybrid) to .lychee format."
    )
    parser.add_argument("-i", "--input", required=True, help="Input .gguf file path")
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

    convert_gguf_to_lychee(
        input_path=args.input,
        output_path=args.output,
        profile=args.profile,
        force_quant=args.quant,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()
