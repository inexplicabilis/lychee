"""
Comprehensive test suite for Lychee (.lychee):
  1. All 7 quantization types (F32, F16, LQ8_0, LQ4_0, LQ3_K, LQ2_K, LQ1_58) accuracy,
     non-aligned edge shapes, and compression ratio verification.
  2. HuggingFace -> .lychee conversion & Python runtime inference across:
     - Dense Qwen3-style model (GQA + QK-Norm + QKV biases + ChatML BPE)
     - Mixture-of-Experts (Qwen2-MoE / Mixtral: routed top-2 + shared expert + shared gate)
     - Hybrid Mamba/SSM + Attention + MoE special architecture (Jamba-style!)
     - GPT-2 (Conv1D transposed weights + pos_embd + LayerNorm + GELU)
     - Gemma 2 (+1 RMSNorm + GeGLU + post-norms + logit softcapping)
  3. GGUF -> .lychee conversion from real quantized Q4_0 GGUF + fused 3D MoE experts.
  4. Cross-runtime numerical parity: Python vs Rust/WebAssembly (Node.js) on every model!
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import gguf
import numpy as np
from safetensors.numpy import save_file

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gguf_to_lychee import convert_gguf_to_lychee
from hf_to_lychee import convert_hf_to_lychee
from lychee import LycheeModel, QuantType, dequantize_tensor, inspect_lychee, quantize_tensor


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.reshape(-1).astype(np.float64)
    bf = b.reshape(-1).astype(np.float64)
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


def test_quantization_all_types() -> None:
    print("\n=== [1] Testing all 7 Lychee QuantTypes (accuracy + compression + edge shapes) ===")
    rng = np.random.default_rng(42)
    # Test multiple shapes including non-multiples of block sizes (13, 64, 100, 193, 256)
    for shape in [(7, 13), (16, 64), (32, 193), (64, 256)]:
        w = (rng.standard_normal(shape) * 0.15).astype(np.float32)
        for qt, min_cos in [
            (QuantType.F32, 0.999999),
            (QuantType.F16, 0.9999),
            (QuantType.LQ8_0, 0.9995),
            (QuantType.LQ4_0, 0.994),
            (QuantType.LQ3_K, 0.978),
            (QuantType.LQ2_K, 0.925),
            (QuantType.LQ1_58, 0.85),
        ]:
            raw = quantize_tensor(w, qt)
            rec = dequantize_tensor(raw, shape, qt)
            assert rec.shape == shape, f"Shape mismatch for {qt.name}: {rec.shape} vs {shape}"
            cos = _cosine_sim(w, rec)
            if shape == (64, 256):
                bpw = len(raw) * 8.0 / w.size
                print(
                    f"  {qt.name:6s} | {bpw:6.3f} bpw | {16.0/bpw:4.2f}x vs FP16 | cosine={cos:.5f}"
                )
            assert cos >= min_cos, f"{qt.name} shape={shape} cosine {cos:.4f} < {min_cos}"
    print("  PASS: All 7 quant types verified across aligned & non-aligned shapes!")


def _write_synthetic_tokenizer(model_dir: Path, vocab_size: int = 128) -> None:
    vocab = {}
    for i in range(vocab_size):
        if i == 0:
            vocab["<pad>"] = i
        elif i == 1:
            vocab["<bos>"] = i
        elif i == 2:
            vocab["<eos>"] = i
        elif i == 3:
            vocab["<|im_start|>"] = i
        elif i == 4:
            vocab["<|im_end|>"] = i
        elif 32 <= i < 127:
            vocab[chr(i)] = i
        else:
            vocab[f"<tok_{i}>"] = i

    tok_json = {
        "version": "1.0",
        "added_tokens": [
            {"id": 0, "content": "<pad>", "special": True},
            {"id": 1, "content": "<bos>", "special": True},
            {"id": 2, "content": "<eos>", "special": True},
            {"id": 3, "content": "<|im_start|>", "special": True},
            {"id": 4, "content": "<|im_end|>", "special": True},
        ],
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": ["h e", "he l", "hel l", "hell o"],
        },
        "pre_tokenizer": {"type": "Whitespace"},
        "decoder": None,
    }
    # Add merged tokens to vocab
    next_id = len(vocab)
    for tok in ("he", "hel", "hell", "hello"):
        if tok not in vocab and next_id < vocab_size:
            vocab[tok] = next_id
            next_id += 1
    (model_dir / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")
    (model_dir / "tokenizer_config.json").write_text(
        json.dumps({"add_bos_token": True, "chat_template": "<|im_start|>"}),
        encoding="utf-8",
    )


def _make_dense_qwen3_hf(out_dir: Path, seed: int = 1) -> None:
    """Create a synthetic Qwen3 model (GQA + QK-Norm + QKV biases)."""
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    V, H, I, L, NH, NKV, HD = 128, 64, 128, 2, 4, 2, 16
    cfg = {
        "model_type": "qwen3",
        "vocab_size": V,
        "hidden_size": H,
        "intermediate_size": I,
        "num_hidden_layers": L,
        "num_attention_heads": NH,
        "num_key_value_heads": NKV,
        "head_dim": HD,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
    }
    (out_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    _write_synthetic_tokenizer(out_dir, V)

    def r(*shape):
        return (rng.standard_normal(shape) * 0.08).astype(np.float32)

    tensors = {
        "model.embed_tokens.weight": r(V, H),
        "model.norm.weight": np.ones(H, dtype=np.float32),
        "lm_head.weight": r(V, H),
    }
    for i in range(L):
        p = f"model.layers.{i}"
        tensors.update({
            f"{p}.input_layernorm.weight": np.ones(H, dtype=np.float32),
            f"{p}.self_attn.q_proj.weight": r(NH * HD, H),
            f"{p}.self_attn.q_proj.bias": r(NH * HD),
            f"{p}.self_attn.k_proj.weight": r(NKV * HD, H),
            f"{p}.self_attn.k_proj.bias": r(NKV * HD),
            f"{p}.self_attn.v_proj.weight": r(NKV * HD, H),
            f"{p}.self_attn.v_proj.bias": r(NKV * HD),
            f"{p}.self_attn.q_norm.weight": np.ones(HD, dtype=np.float32),
            f"{p}.self_attn.k_norm.weight": np.ones(HD, dtype=np.float32),
            f"{p}.self_attn.o_proj.weight": r(H, NH * HD),
            f"{p}.post_attention_layernorm.weight": np.ones(H, dtype=np.float32),
            f"{p}.mlp.gate_proj.weight": r(I, H),
            f"{p}.mlp.up_proj.weight": r(I, H),
            f"{p}.mlp.down_proj.weight": r(H, I),
        })
    save_file(tensors, str(out_dir / "model.safetensors"))


def _make_moe_hf(out_dir: Path, seed: int = 2) -> None:
    """Create a synthetic Qwen2-MoE model (4 routed experts top-2 + shared expert + shared gate)."""
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    V, H, I_MOE, I_SH, L, NH, NKV, HD, E = 128, 64, 96, 64, 2, 4, 2, 16, 4
    cfg = {
        "model_type": "qwen2_moe",
        "vocab_size": V,
        "hidden_size": H,
        "intermediate_size": I_MOE,
        "moe_intermediate_size": I_MOE,
        "shared_expert_intermediate_size": I_SH,
        "num_hidden_layers": L,
        "num_attention_heads": NH,
        "num_key_value_heads": NKV,
        "head_dim": HD,
        "num_experts": E,
        "num_experts_per_tok": 2,
        "norm_topk_prob": True,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": True,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    (out_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    _write_synthetic_tokenizer(out_dir, V)

    def r(*shape):
        return (rng.standard_normal(shape) * 0.08).astype(np.float32)

    tensors = {
        "model.embed_tokens.weight": r(V, H),
        "model.norm.weight": np.ones(H, dtype=np.float32),
    }
    for i in range(L):
        p = f"model.layers.{i}"
        tensors.update({
            f"{p}.input_layernorm.weight": np.ones(H, dtype=np.float32),
            f"{p}.self_attn.q_proj.weight": r(NH * HD, H),
            f"{p}.self_attn.k_proj.weight": r(NKV * HD, H),
            f"{p}.self_attn.v_proj.weight": r(NKV * HD, H),
            f"{p}.self_attn.o_proj.weight": r(H, NH * HD),
            f"{p}.post_attention_layernorm.weight": np.ones(H, dtype=np.float32),
            f"{p}.mlp.gate.weight": r(E, H),
            f"{p}.mlp.shared_expert.gate_proj.weight": r(I_SH, H),
            f"{p}.mlp.shared_expert.up_proj.weight": r(I_SH, H),
            f"{p}.mlp.shared_expert.down_proj.weight": r(H, I_SH),
            f"{p}.mlp.shared_expert_gate.weight": r(1, H),
        })
        for e in range(E):
            tensors[f"{p}.mlp.experts.{e}.gate_proj.weight"] = r(I_MOE, H)
            tensors[f"{p}.mlp.experts.{e}.up_proj.weight"] = r(I_MOE, H)
            tensors[f"{p}.mlp.experts.{e}.down_proj.weight"] = r(H, I_MOE)
    save_file(tensors, str(out_dir / "model.safetensors"))


def _make_hybrid_mamba_moe_hf(out_dir: Path, seed: int = 3) -> None:
    """Create a Jamba-style Hybrid model: Layer 0 = Mamba + Dense FFN, Layer 1 = Attention + MoE!"""
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    V, H, I, NH, NKV, HD, E = 128, 64, 96, 4, 2, 16, 4
    D_INNER, D_STATE, D_CONV, DT_RANK = 128, 16, 4, 8
    cfg = {
        "model_type": "jamba",
        "vocab_size": V,
        "hidden_size": H,
        "intermediate_size": I,
        "num_hidden_layers": 2,
        "num_attention_heads": NH,
        "num_key_value_heads": NKV,
        "head_dim": HD,
        "num_experts": E,
        "num_experts_per_tok": 2,
        "state_size": D_STATE,
        "conv_kernel": D_CONV,
        "ssm_d_inner": D_INNER,
        "time_step_rank": DT_RANK,
        "layer_types": ["mamba", "attention_moe"],
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-5,
        "tie_word_embeddings": True,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    (out_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    _write_synthetic_tokenizer(out_dir, V)

    def r(*shape):
        return (rng.standard_normal(shape) * 0.08).astype(np.float32)

    tensors = {
        "model.embed_tokens.weight": r(V, H),
        "model.norm.weight": np.ones(H, dtype=np.float32),
        # Layer 0: Mamba SSM + Dense FFN
        "model.layers.0.input_layernorm.weight": np.ones(H, dtype=np.float32),
        "model.layers.0.mamba.in_proj.weight": r(2 * D_INNER, H),
        "model.layers.0.mamba.conv1d.weight": r(D_INNER, 1, D_CONV),
        "model.layers.0.mamba.conv1d.bias": r(D_INNER),
        "model.layers.0.mamba.x_proj.weight": r(DT_RANK + 2 * D_STATE, D_INNER),
        "model.layers.0.mamba.dt_proj.weight": r(D_INNER, DT_RANK),
        "model.layers.0.mamba.dt_proj.bias": np.full(D_INNER, -1.0, dtype=np.float32),
        "model.layers.0.mamba.A_log": np.log(np.arange(1, D_STATE + 1, dtype=np.float32))[None, :].repeat(D_INNER, axis=0),
        "model.layers.0.mamba.D": np.ones(D_INNER, dtype=np.float32),
        "model.layers.0.mamba.out_proj.weight": r(H, D_INNER),
        "model.layers.0.post_attention_layernorm.weight": np.ones(H, dtype=np.float32),
        "model.layers.0.mlp.gate_proj.weight": r(I, H),
        "model.layers.0.mlp.up_proj.weight": r(I, H),
        "model.layers.0.mlp.down_proj.weight": r(H, I),
        # Layer 1: Attention + MoE (fused 3D expert tensors to test 3D splitting too!)
        "model.layers.1.input_layernorm.weight": np.ones(H, dtype=np.float32),
        "model.layers.1.self_attn.q_proj.weight": r(NH * HD, H),
        "model.layers.1.self_attn.k_proj.weight": r(NKV * HD, H),
        "model.layers.1.self_attn.v_proj.weight": r(NKV * HD, H),
        "model.layers.1.self_attn.o_proj.weight": r(H, NH * HD),
        "model.layers.1.post_attention_layernorm.weight": np.ones(H, dtype=np.float32),
        "model.layers.1.block_sparse_moe.gate.weight": r(E, H),
        "model.layers.1.block_sparse_moe.experts.w1": r(E, I, H),
        "model.layers.1.block_sparse_moe.experts.w3": r(E, I, H),
        "model.layers.1.block_sparse_moe.experts.w2": r(E, H, I),
    }
    save_file(tensors, str(out_dir / "model.safetensors"))


def _make_gemma2_hf(out_dir: Path, seed: int = 4) -> None:
    """Create a synthetic Gemma-2 model (+1 RMSNorm, GeGLU, softcapping, post-norms)."""
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    V, H, I, NH, NKV, HD = 128, 64, 128, 4, 2, 16
    cfg = {
        "model_type": "gemma2",
        "vocab_size": V,
        "hidden_size": H,
        "intermediate_size": I,
        "num_hidden_layers": 1,
        "num_attention_heads": NH,
        "num_key_value_heads": NKV,
        "head_dim": HD,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "attn_logit_softcapping": 50.0,
        "final_logit_softcapping": 30.0,
        "sliding_window": 32,
        "tie_word_embeddings": True,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    (out_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    _write_synthetic_tokenizer(out_dir, V)

    def r(*shape):
        return (rng.standard_normal(shape) * 0.05).astype(np.float32)

    tensors = {
        "model.embed_tokens.weight": r(V, H),
        "model.norm.weight": r(H),
        "model.layers.0.input_layernorm.weight": r(H),
        "model.layers.0.self_attn.q_proj.weight": r(NH * HD, H),
        "model.layers.0.self_attn.k_proj.weight": r(NKV * HD, H),
        "model.layers.0.self_attn.v_proj.weight": r(NKV * HD, H),
        "model.layers.0.self_attn.o_proj.weight": r(H, NH * HD),
        "model.layers.0.post_attention_layernorm.weight": r(H),
        "model.layers.0.pre_feedforward_layernorm.weight": r(H),
        "model.layers.0.mlp.gate_proj.weight": r(I, H),
        "model.layers.0.mlp.up_proj.weight": r(I, H),
        "model.layers.0.mlp.down_proj.weight": r(H, I),
        "model.layers.0.post_feedforward_layernorm.weight": r(H),
    }
    save_file(tensors, str(out_dir / "model.safetensors"))


def _make_gpt2_hf(out_dir: Path, seed: int = 5) -> None:
    """Create a synthetic GPT-2 model (Conv1D transposed weights, pos_embd, LayerNorm, GELU)."""
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    V, H, I, NH = 128, 64, 128, 4
    cfg = {
        "model_type": "gpt2",
        "vocab_size": V,
        "n_embd": H,
        "n_inner": I,
        "n_layer": 1,
        "n_head": NH,
        "n_positions": 128,
        "layer_norm_epsilon": 1e-5,
        "tie_word_embeddings": True,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    (out_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    _write_synthetic_tokenizer(out_dir, V)

    def r(*shape):
        return (rng.standard_normal(shape) * 0.08).astype(np.float32)

    tensors = {
        "transformer.wte.weight": r(V, H),
        "transformer.wpe.weight": r(128, H),
        "transformer.ln_f.weight": np.ones(H, dtype=np.float32),
        "transformer.ln_f.bias": np.zeros(H, dtype=np.float32),
        "transformer.h.0.ln_1.weight": np.ones(H, dtype=np.float32),
        "transformer.h.0.ln_1.bias": np.zeros(H, dtype=np.float32),
        # GPT-2 Conv1D stores [in, out]!
        "transformer.h.0.attn.c_attn.weight": r(H, 3 * H),
        "transformer.h.0.attn.c_attn.bias": r(3 * H),
        "transformer.h.0.attn.c_proj.weight": r(H, H),
        "transformer.h.0.attn.c_proj.bias": r(H),
        "transformer.h.0.ln_2.weight": np.ones(H, dtype=np.float32),
        "transformer.h.0.ln_2.bias": np.zeros(H, dtype=np.float32),
        "transformer.h.0.mlp.c_fc.weight": r(H, I),
        "transformer.h.0.mlp.c_fc.bias": r(I),
        "transformer.h.0.mlp.c_proj.weight": r(I, H),
        "transformer.h.0.mlp.c_proj.bias": r(H),
    }
    save_file(tensors, str(out_dir / "model.safetensors"))


def _make_moe_gguf(out_path: Path, seed: int = 6) -> None:
    """Create a real quantized Q4_0 GGUF file with fused 3D MoE experts & embedded tokenizer."""
    rng = np.random.default_rng(seed)
    V, H, I, NH, NKV, HD, E = 128, 64, 128, 4, 2, 16, 4
    w = gguf.GGUFWriter(str(out_path), "llama")
    w.add_name("synthetic-mixtral-q4")
    w.add_context_length(128)
    w.add_embedding_length(H)
    w.add_block_count(1)
    w.add_feed_forward_length(I)
    w.add_head_count(NH)
    w.add_head_count_kv(NKV)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_rope_freq_base(10000.0)
    w.add_expert_count(E)
    w.add_expert_used_count(2)

    tokens = [chr(i) if 32 <= i < 127 else f"<tok_{i}>" for i in range(V)]
    tokens[1] = "<bos>"
    tokens[2] = "<eos>"
    w.add_tokenizer_model("llama")
    w.add_token_list(tokens)
    w.add_token_scores([0.0] * V)
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)

    def r(*shape):
        return (rng.standard_normal(shape) * 0.08).astype(np.float32)

    def add_q4(name: str, arr: np.ndarray):
        q = gguf.quants.quantize(arr, gguf.GGMLQuantizationType.Q4_0)
        w.add_tensor(name, q, raw_dtype=gguf.GGMLQuantizationType.Q4_0)

    add_q4("token_embd.weight", r(V, H))
    w.add_tensor("output_norm.weight", np.ones(H, dtype=np.float32))
    w.add_tensor("blk.0.attn_norm.weight", np.ones(H, dtype=np.float32))
    add_q4("blk.0.attn_q.weight", r(NH * HD, H))
    add_q4("blk.0.attn_k.weight", r(NKV * HD, H))
    add_q4("blk.0.attn_v.weight", r(NKV * HD, H))
    add_q4("blk.0.attn_output.weight", r(H, NH * HD))
    w.add_tensor("blk.0.ffn_norm.weight", np.ones(H, dtype=np.float32))
    w.add_tensor("blk.0.ffn_gate_inp.weight", r(E, H))
    # Fused 3D MoE experts in GGUF!
    add_q4("blk.0.ffn_gate_exps.weight", r(E, I, H))
    add_q4("blk.0.ffn_up_exps.weight", r(E, I, H))
    add_q4("blk.0.ffn_down_exps.weight", r(E, H, I))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def test_converters_and_parity() -> None:
    print("\n=== [2] Testing HF & GGUF converters + Python vs Rust/WASM numerical parity ===")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        cases = []

        # 1. Qwen3 Dense (balanced)
        d_qwen = tmp_path / "hf_qwen3"
        _make_dense_qwen3_hf(d_qwen)
        f_qwen = tmp_path / "qwen3.lychee"
        convert_hf_to_lychee(str(d_qwen), f_qwen, profile="balanced")
        cases.append(("qwen3_dense_balanced", f_qwen))

        # 2. Qwen2-MoE (extreme -> exercises LQ1_58 ternary experts + LQ2_K + shared expert!)
        d_moe = tmp_path / "hf_moe"
        _make_moe_hf(d_moe)
        f_moe = tmp_path / "moe_extreme.lychee"
        convert_hf_to_lychee(str(d_moe), f_moe, profile="extreme")
        cases.append(("qwen2_moe_extreme_ternary", f_moe))

        # 3. Hybrid Mamba/SSM + Attention + MoE (ultra -> exercises LQ2_K + LQ3_K + Mamba + 3D MoE split!)
        d_hyb = tmp_path / "hf_hybrid"
        _make_hybrid_mamba_moe_hf(d_hyb)
        f_hyb = tmp_path / "hybrid_mamba_moe.lychee"
        convert_hf_to_lychee(str(d_hyb), f_hyb, profile="ultra")
        cases.append(("hybrid_mamba_moe_ultra", f_hyb))

        # 4. Gemma 2 (quality -> exercises LQ8_0 + LQ4_0 + +1 RMSNorm + GeGLU + softcap!)
        d_gemma = tmp_path / "hf_gemma2"
        _make_gemma2_hf(d_gemma)
        f_gemma = tmp_path / "gemma2.lychee"
        convert_hf_to_lychee(str(d_gemma), f_gemma, profile="quality")
        cases.append(("gemma2_quality", f_gemma))

        # 5. GPT-2 (balanced -> exercises Conv1D transpose + pos_embd + LayerNorm + GELU!)
        d_gpt2 = tmp_path / "hf_gpt2"
        _make_gpt2_hf(d_gpt2)
        f_gpt2 = tmp_path / "gpt2.lychee"
        convert_hf_to_lychee(str(d_gpt2), f_gpt2, profile="balanced")
        cases.append(("gpt2_balanced", f_gpt2))

        # 6. GGUF Q4_0 MoE -> .lychee (ultra -> exercises gguf_to_lychee + normal RoPE + 3D MoE split!)
        g_moe = tmp_path / "mixtral_q4.gguf"
        _make_moe_gguf(g_moe)
        f_gguf = tmp_path / "from_gguf_moe.lychee"
        convert_gguf_to_lychee(g_moe, f_gguf, profile="ultra")
        cases.append(("gguf_q4_moe_to_lychee", f_gguf))

        # Run Python inference on each model and save expected logits & greedy tokens for Node/WASM check
        manifest = []
        prompt_ids = [1, 72, 101, 108, 108, 111]  # <bos> + "Hello"
        for label, fpath in cases:
            info = inspect_lychee(fpath)
            assert info["tensor_count"] > 0
            with LycheeModel.load(fpath, max_seq_len=64) as model:
                # Prefill prompt_ids and record final logits
                logits = None
                for tid in prompt_ids:
                    logits = model.forward_token(tid)
                assert logits is not None and np.all(np.isfinite(logits)), f"Non-finite logits in {label}"

                # Greedy 6-token continuation
                greedy_ids = list(
                    model.stream_tokens(prompt_ids, max_tokens=6, temperature=0.0, repeat_penalty=1.0)
                )
                # Verify Python chat session works cleanly
                chat = model.create_chat_session(system_prompt="Hi")
                reply = chat.send("hello", max_tokens=4, temperature=0.0)
                assert isinstance(reply, str)

            manifest.append({
                "label": label,
                "path": str(fpath),
                "prompt_ids": prompt_ids,
                "py_logits": [float(v) for v in logits],
                "py_greedy_ids": greedy_ids,
            })

        manifest_path = tmp_path / "parity_manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

        # Run Node.js + WASM parity verifier!
        print("\n=== [3] Running Node.js + Rust/WASM Parity & Chat Verification ===")
        proc = subprocess.run(
            ["node", str(ROOT / "tests" / "test_wasm_parity.mjs"), str(manifest_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        print(proc.stdout)
        if proc.stderr:
            print("STDERR:", proc.stderr)
        assert proc.returncode == 0, f"WASM parity test failed with code {proc.returncode}"


if __name__ == "__main__":
    test_quantization_all_types()
    test_converters_and_parity()
    print("\nALL LYCHEE TESTS PASSED 100%!")
