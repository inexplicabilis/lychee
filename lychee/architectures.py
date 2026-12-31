"""
Unified architecture registry and canonical tensor naming for `.lychee`.

Supports:
  Dense Transformers:
    - llama (LLaMA 1/2/3, SmolLM, TinyLlama, CodeLlama, Vicuna)
    - mistral (Mistral, Ministral, sliding window)
    - qwen2 / qwen3 (QKV biases, QK-RMSNorm in Qwen3)
    - gemma / gemma2 / gemma3 (GeGLU, +1 RMSNorm, softcapping, post-norms, alternating sliding window)
    - phi / phi3 (fused QKV & gate_up splitting, LayerNorm/RMSNorm, partial RoPE)
    - gpt2 / gpt_neox (learned pos embeddings / NeoX RoPE, LayerNorm, GELU)
  Mixture of Experts (MoE):
    - mixtral (sparse top-k SwiGLU routed experts)
    - qwen2_moe / qwen3_moe (routed experts + optional shared expert + shared gate)
    - deepseek / deepseek_v2 (first-k dense layers + shared experts + fine-grained routed experts)
    - olmoe / dbrx / moe (including fused 3D expert tensors split automatically)
  Special / Recurrent / Hybrid Architectures:
    - mamba / mamba2 (State Space Models: in_proj, conv1d, x_proj, dt_proj, A_log, D, out_proj)
    - jamba / hybrid (per-layer mix of attention/mamba + dense/MoE!)
    - rwkv (token-shift recurrent linear attention + channel mix)

Canonical `.lychee` tensor names:
  Global:
    token_embd.weight
    pos_embd.weight                     (optional, e.g. GPT-2)
    output_norm.weight
    output_norm.bias                    (optional, LayerNorm)
    output.weight                       (omitted if tied to token_embd.weight)

  Per-layer `blk.{i}.*`:
    Norms:
      blk.{i}.attn_norm.weight / .bias
      blk.{i}.post_attn_norm.weight     (optional, Gemma2/3)
      blk.{i}.ffn_norm.weight / .bias
      blk.{i}.post_ffn_norm.weight      (optional, Gemma2/3)
      blk.{i}.attn_q_norm.weight        (optional, Qwen3/Gemma3/OLMoE)
      blk.{i}.attn_k_norm.weight        (optional, Qwen3/Gemma3/OLMoE)
    Attention:
      blk.{i}.attn_q.weight / .bias
      blk.{i}.attn_k.weight / .bias
      blk.{i}.attn_v.weight / .bias
      blk.{i}.attn_output.weight / .bias
    Dense FFN (SwiGLU / GeGLU / GELU):
      blk.{i}.ffn_gate.weight / .bias   (for gated FFN: SwiGLU, GeGLU)
      blk.{i}.ffn_up.weight / .bias
      blk.{i}.ffn_down.weight / .bias
    MoE FFN:
      blk.{i}.ffn_gate_inp.weight / .bias          (router: [num_experts, hidden_size])
      blk.{i}.exp.{e}.ffn_gate.weight              (routed expert e)
      blk.{i}.exp.{e}.ffn_up.weight
      blk.{i}.exp.{e}.ffn_down.weight
      blk.{i}.shexp.ffn_gate.weight                (optional shared expert)
      blk.{i}.shexp.ffn_up.weight
      blk.{i}.shexp.ffn_down.weight
      blk.{i}.shexp.shared_gate.weight             (optional Qwen2-MoE shared gate)
    Mamba / SSM Layer:
      blk.{i}.ssm_in.weight / .bias                ([2 * d_inner, d_model])
      blk.{i}.ssm_conv1d.weight / .bias            ([d_inner, d_conv])
      blk.{i}.ssm_x.weight                         ([dt_rank + 2 * d_state, d_inner])
      blk.{i}.ssm_dt.weight / .bias                ([d_inner, dt_rank])
      blk.{i}.ssm_a                                ([d_inner, d_state])  (stored as -exp(A_log) or raw A_log)
      blk.{i}.ssm_d                                ([d_inner])
      blk.{i}.ssm_out.weight / .bias               ([d_model, d_inner])
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Normalized architecture config extraction from HuggingFace config.json
# ---------------------------------------------------------------------------

def normalize_hf_config(hf_cfg: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Convert any HuggingFace config.json dict into (architecture, canonical_config)."""
    model_type = str(hf_cfg.get("model_type", "llama")).lower()
    archs = [a.lower() for a in hf_cfg.get("architectures", [])]
    arch_str = " ".join(archs)

    # Canonical architecture family
    if "jamba" in model_type or "hybrid" in model_type or "layer_types" in hf_cfg and any(
        t in ("mamba", "ssm") for t in hf_cfg.get("layer_types", [])
    ):
        arch = "hybrid"
    elif "mamba" in model_type:
        arch = "mamba"
    elif "rwkv" in model_type:
        arch = "rwkv"
    elif "mixtral" in model_type:
        arch = "mixtral"
    elif "qwen3_moe" in model_type:
        arch = "qwen3_moe"
    elif "qwen2_moe" in model_type:
        arch = "qwen2_moe"
    elif "deepseek" in model_type:
        arch = "deepseek_moe" if (hf_cfg.get("n_routed_experts", 0) or hf_cfg.get("num_local_experts", 0)) else "llama"
    elif "olmoe" in model_type:
        arch = "olmoe"
    elif "dbrx" in model_type:
        arch = "dbrx"
    elif "qwen3" in model_type:
        arch = "qwen3"
    elif "qwen2" in model_type:
        arch = "qwen2"
    elif "gemma3" in model_type:
        arch = "gemma3"
    elif "gemma2" in model_type:
        arch = "gemma2"
    elif "gemma" in model_type:
        arch = "gemma"
    elif "phi3" in model_type or "phi4" in model_type:
        arch = "phi3"
    elif "phi" in model_type:
        arch = "phi"
    elif "gpt2" in model_type or "gpt2" in arch_str:
        arch = "gpt2"
    elif "gpt_neox" in model_type:
        arch = "gpt_neox"
    elif "mistral" in model_type:
        arch = "mistral"
    else:
        arch = "llama"

    # Extract dimensions with broad fallbacks across HF families
    vocab_size = int(hf_cfg.get("vocab_size", 32000))
    hidden_size = int(
        hf_cfg.get("hidden_size")
        or hf_cfg.get("n_embd")
        or hf_cfg.get("d_model")
        or 512
    )
    num_layers = int(
        hf_cfg.get("num_hidden_layers")
        or hf_cfg.get("n_layer")
        or hf_cfg.get("num_layers")
        or 4
    )
    num_heads = int(
        hf_cfg.get("num_attention_heads")
        or hf_cfg.get("n_head")
        or max(1, hidden_size // 64)
    )
    num_kv_heads = int(hf_cfg.get("num_key_value_heads") or num_heads)
    head_dim = int(hf_cfg.get("head_dim") or (hidden_size // max(1, num_heads)))
    intermediate_size = int(
        hf_cfg.get("intermediate_size")
        or hf_cfg.get("n_inner")
        or (4 * hidden_size)
    )
    max_pos = int(
        hf_cfg.get("max_position_embeddings")
        or hf_cfg.get("n_positions")
        or hf_cfg.get("n_ctx")
        or 2048
    )

    # Norm type & eps
    is_layernorm = arch in ("gpt2", "gpt_neox", "phi", "rwkv")
    norm_type = "layernorm" if is_layernorm else ("rmsnorm_plus1" if arch.startswith("gemma") else "rmsnorm")
    norm_eps = float(
        hf_cfg.get("rms_norm_eps")
        or hf_cfg.get("layer_norm_epsilon")
        or hf_cfg.get("layer_norm_eps")
        or 1e-5
    )

    # Activation & FFN gating
    raw_act = str(hf_cfg.get("hidden_act") or hf_cfg.get("activation_function") or "silu").lower()
    if arch.startswith("gemma"):
        hidden_act = "gelu_tanh"
        ffn_gated = True
    elif arch in ("gpt2", "gpt_neox", "phi"):
        hidden_act = "gelu_tanh" if "new" in raw_act or "tanh" in raw_act or arch == "gpt2" else "gelu"
        ffn_gated = False
    else:
        hidden_act = "gelu_tanh" if "gelu" in raw_act else ("relu" if raw_act == "relu" else "silu")
        ffn_gated = bool(hf_cfg.get("ffn_gated", True))

    # RoPE settings
    rope_theta = float(hf_cfg.get("rope_theta", 10000.0))
    rope_partial = float(hf_cfg.get("partial_rotary_factor", 1.0))
    rope_dim = int(round(head_dim * rope_partial))
    rope_style = "none" if arch in ("gpt2", "mamba", "rwkv") else "neox"
    use_pos_embd = arch == "gpt2"

    # MoE parameters
    num_experts = int(
        hf_cfg.get("num_local_experts")
        or hf_cfg.get("num_experts")
        or hf_cfg.get("n_routed_experts")
        or 0
    )
    num_experts_per_tok = int(
        hf_cfg.get("num_experts_per_tok")
        or hf_cfg.get("top_k")
        or (2 if num_experts > 0 else 0)
    )
    moe_intermediate_size = int(
        hf_cfg.get("moe_intermediate_size")
        or intermediate_size
    )
    shared_expert_intermediate_size = int(
        hf_cfg.get("shared_expert_intermediate_size")
        or (
            int(hf_cfg.get("n_shared_experts", 0)) * moe_intermediate_size
            if hf_cfg.get("n_shared_experts")
            else 0
        )
    )
    first_k_dense_replace = int(hf_cfg.get("first_k_dense_replace", 0))
    norm_topk_prob = bool(
        hf_cfg.get("norm_topk_prob", arch in ("mixtral", "qwen3_moe", "olmoe", "deepseek_moe"))
    )
    router_act = str(hf_cfg.get("scoring_func", "softmax")).lower()

    # Special features
    sliding_window = int(hf_cfg.get("sliding_window") or 0)
    attn_logit_softcap = float(hf_cfg.get("attn_logit_softcapping") or 0.0)
    final_logit_softcap = float(hf_cfg.get("final_logit_softcapping") or 0.0)
    embed_scale = float(hidden_size ** 0.5) if arch.startswith("gemma") else 1.0
    tie_word_embeddings = bool(hf_cfg.get("tie_word_embeddings", arch in ("gpt2", "gemma", "gemma2", "gemma3")))

    # SSM / Mamba parameters
    ssm_d_state = int(hf_cfg.get("state_size") or hf_cfg.get("ssm_d_state") or hf_cfg.get("d_state") or 16)
    ssm_d_conv = int(hf_cfg.get("conv_kernel") or hf_cfg.get("ssm_d_conv") or hf_cfg.get("d_conv") or 4)
    ssm_expand = int(hf_cfg.get("expand") or hf_cfg.get("ssm_expand") or 2)
    ssm_d_inner = int(hf_cfg.get("intermediate_size") if arch == "mamba" else hf_cfg.get("ssm_d_inner") or (hidden_size * ssm_expand))
    ssm_dt_rank = int(hf_cfg.get("time_step_rank") or hf_cfg.get("ssm_dt_rank") or max(1, (hidden_size + 15) // 16))

    # Per-layer types for hybrid architectures!
    # Each entry is one of: "attention", "attention_moe", "mamba", "mamba_moe"
    explicit_layer_types = hf_cfg.get("layer_types")
    if explicit_layer_types and len(explicit_layer_types) == num_layers:
        layer_types = list(explicit_layer_types)
    else:
        layer_types = []
        attn_period = int(hf_cfg.get("attn_layer_period", 0))
        attn_offset = int(hf_cfg.get("attn_layer_offset", 0))
        expert_period = int(hf_cfg.get("expert_layer_period", 1 if num_experts > 0 else 0))
        expert_offset = int(hf_cfg.get("expert_layer_offset", 0))
        for i in range(num_layers):
            if arch == "mamba":
                base = "mamba"
            elif arch == "hybrid" and attn_period > 0:
                base = "attention" if (i % attn_period == attn_offset) else "mamba"
            else:
                base = "attention"

            is_moe_layer = (
                num_experts > 0
                and i >= first_k_dense_replace
                and (expert_period <= 1 or (i % expert_period == expert_offset))
            )
            layer_types.append(f"{base}_moe" if is_moe_layer else base)

    canonical: Dict[str, Any] = {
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
        "use_pos_embd": use_pos_embd,
        "tie_word_embeddings": tie_word_embeddings,
        "embed_scale": embed_scale,
        "sliding_window": sliding_window,
        "attn_logit_softcap": attn_logit_softcap,
        "final_logit_softcap": final_logit_softcap,
        # MoE
        "num_experts": num_experts,
        "num_experts_per_tok": num_experts_per_tok,
        "moe_intermediate_size": moe_intermediate_size,
        "shared_expert_intermediate_size": shared_expert_intermediate_size,
        "norm_topk_prob": norm_topk_prob,
        "router_act": router_act,
        # SSM / Mamba
        "ssm_d_state": ssm_d_state,
        "ssm_d_conv": ssm_d_conv,
        "ssm_d_inner": ssm_d_inner,
        "ssm_dt_rank": ssm_dt_rank,
        # Per-layer schedule (enables arbitrary hybrid models!)
        "layer_types": layer_types,
    }
    return arch, canonical


# ---------------------------------------------------------------------------
# HuggingFace tensor name -> Canonical Lychee tensor(s) mapper
# ---------------------------------------------------------------------------

def map_hf_tensor(
    hf_name: str,
    tensor: np.ndarray,
    arch: str,
    cfg: Dict[str, Any],
) -> List[Tuple[str, np.ndarray]]:
    """
    Map a single HuggingFace state_dict entry to 0, 1, or more canonical
    `(lychee_name, ndarray)` pairs. Handles fused projections (Phi-3 QKV / gate_up,
    GPT-2 c_attn, fused 3D MoE expert tensors) and GPT-2 Conv1D transposes automatically!
    """
    name = hf_name
    # Strip common wrappers
    for prefix in ("model.", "transformer.", "backbone."):
        if name.startswith(prefix):
            name = name[len(prefix) :]
            break

    # Global embeddings & output
    if name in ("embed_tokens.weight", "wte.weight", "embed_in.weight", "embeddings.weight"):
        return [("token_embd.weight", tensor)]
    if name in ("wpe.weight", "embed_positions.weight"):
        return [("pos_embd.weight", tensor)]
    if name in ("norm.weight", "ln_f.weight", "final_layernorm.weight", "norm_f.weight"):
        return [("output_norm.weight", tensor)]
    if name in ("norm.bias", "ln_f.bias", "final_layernorm.bias", "norm_f.bias"):
        return [("output_norm.bias", tensor)]
    if name in ("lm_head.weight", "embed_out.weight", "output.weight"):
        if cfg.get("tie_word_embeddings"):
            return []
        return [("output.weight", tensor)]

    # Extract layer index
    m = re.match(r"^(?:layers|h|blocks)\.(\d+)\.(.+)$", name)
    if not m:
        # Preserve unrecognized tensors under `extra.` so nothing is silently lost
        return [(f"extra.{hf_name}", tensor)]

    idx = int(m.group(1))
    sub = m.group(2)
    p = f"blk.{idx}"

    # --- Norms ---
    norm_map = {
        "input_layernorm.weight": f"{p}.attn_norm.weight",
        "input_layernorm.bias": f"{p}.attn_norm.bias",
        "ln_1.weight": f"{p}.attn_norm.weight",
        "ln_1.bias": f"{p}.attn_norm.bias",
        "norm.weight": f"{p}.attn_norm.weight",
        "norm.bias": f"{p}.attn_norm.bias",
        "post_attention_layernorm.weight": f"{p}.ffn_norm.weight",
        "post_attention_layernorm.bias": f"{p}.ffn_norm.bias",
        "ln_2.weight": f"{p}.ffn_norm.weight",
        "ln_2.bias": f"{p}.ffn_norm.bias",
        "pre_feedforward_layernorm.weight": f"{p}.ffn_norm.weight",
        "post_feedforward_layernorm.weight": f"{p}.post_ffn_norm.weight",
        "self_attn.q_norm.weight": f"{p}.attn_q_norm.weight",
        "self_attn.k_norm.weight": f"{p}.attn_k_norm.weight",
    }
    if sub in norm_map:
        # Gemma2/3 uses post_attention_layernorm as post_attn_norm AND pre_feedforward_layernorm as ffn_norm
        if sub == "post_attention_layernorm.weight" and arch in ("gemma2", "gemma3"):
            return [(f"{p}.post_attn_norm.weight", tensor)]
        return [(norm_map[sub], tensor)]

    # --- Standard Attention Projections ---
    attn_map = {
        "self_attn.q_proj.weight": f"{p}.attn_q.weight",
        "self_attn.q_proj.bias": f"{p}.attn_q.bias",
        "self_attn.k_proj.weight": f"{p}.attn_k.weight",
        "self_attn.k_proj.bias": f"{p}.attn_k.bias",
        "self_attn.v_proj.weight": f"{p}.attn_v.weight",
        "self_attn.v_proj.bias": f"{p}.attn_v.bias",
        "self_attn.o_proj.weight": f"{p}.attn_output.weight",
        "self_attn.o_proj.bias": f"{p}.attn_output.bias",
        "self_attn.dense.weight": f"{p}.attn_output.weight",
        "self_attn.dense.bias": f"{p}.attn_output.bias",
    }
    if sub in attn_map:
        return [(attn_map[sub], tensor)]

    # Fused QKV (Phi-3 `self_attn.qkv_proj.weight`)
    if sub in ("self_attn.qkv_proj.weight", "self_attn.qkv_proj.bias"):
        suffix = "weight" if sub.endswith(".weight") else "bias"
        q_dim = cfg["num_attention_heads"] * cfg["head_dim"]
        kv_dim = cfg["num_key_value_heads"] * cfg["head_dim"]
        return [
            (f"{p}.attn_q.{suffix}", tensor[:q_dim]),
            (f"{p}.attn_k.{suffix}", tensor[q_dim : q_dim + kv_dim]),
            (f"{p}.attn_v.{suffix}", tensor[q_dim + kv_dim :]),
        ]

    # GPT-2 Conv1D (weights stored transposed as [in, out]!)
    if sub == "attn.c_attn.weight":
        t = tensor.T.copy()  # [3*hidden, hidden]
        h = cfg["hidden_size"]
        return [
            (f"{p}.attn_q.weight", t[:h]),
            (f"{p}.attn_k.weight", t[h : 2 * h]),
            (f"{p}.attn_v.weight", t[2 * h :]),
        ]
    if sub == "attn.c_attn.bias":
        h = cfg["hidden_size"]
        return [
            (f"{p}.attn_q.bias", tensor[:h]),
            (f"{p}.attn_k.bias", tensor[h : 2 * h]),
            (f"{p}.attn_v.bias", tensor[2 * h :]),
        ]
    if sub == "attn.c_proj.weight":
        return [(f"{p}.attn_output.weight", tensor.T.copy())]
    if sub == "attn.c_proj.bias":
        return [(f"{p}.attn_output.bias", tensor)]
    if sub == "mlp.c_fc.weight":
        return [(f"{p}.ffn_up.weight", tensor.T.copy())]
    if sub == "mlp.c_fc.bias":
        return [(f"{p}.ffn_up.bias", tensor)]
    if sub == "mlp.c_proj.weight":
        return [(f"{p}.ffn_down.weight", tensor.T.copy())]
    if sub == "mlp.c_proj.bias":
        return [(f"{p}.ffn_down.bias", tensor)]

    # --- Dense FFN ---
    ffn_map = {
        "mlp.gate_proj.weight": f"{p}.ffn_gate.weight",
        "mlp.gate_proj.bias": f"{p}.ffn_gate.bias",
        "mlp.up_proj.weight": f"{p}.ffn_up.weight",
        "mlp.up_proj.bias": f"{p}.ffn_up.bias",
        "mlp.down_proj.weight": f"{p}.ffn_down.weight",
        "mlp.down_proj.bias": f"{p}.ffn_down.bias",
        "mlp.fc1.weight": f"{p}.ffn_up.weight",
        "mlp.fc1.bias": f"{p}.ffn_up.bias",
        "mlp.fc2.weight": f"{p}.ffn_down.weight",
        "mlp.fc2.bias": f"{p}.ffn_down.bias",
        "feed_forward.gate_proj.weight": f"{p}.ffn_gate.weight",
        "feed_forward.up_proj.weight": f"{p}.ffn_up.weight",
        "feed_forward.down_proj.weight": f"{p}.ffn_down.weight",
    }
    if sub in ffn_map:
        return [(ffn_map[sub], tensor)]

    # Phi-3 fused gate_up_proj
    if sub == "mlp.gate_up_proj.weight":
        mid = tensor.shape[0] // 2
        return [
            (f"{p}.ffn_gate.weight", tensor[:mid]),
            (f"{p}.ffn_up.weight", tensor[mid:]),
        ]

    # --- Mixture of Experts (Mixtral, Qwen2/3-MoE, DeepSeek-MoE, OLMoE, Jamba-MoE) ---
    if sub in (
        "block_sparse_moe.gate.weight",
        "mlp.gate.weight",
        "feed_forward.router.weight",
        "moe.router.weight",
    ):
        return [(f"{p}.ffn_gate_inp.weight", tensor)]
    if sub in ("block_sparse_moe.gate.bias", "mlp.gate.bias", "mlp.gate.e_score_correction_bias"):
        return [(f"{p}.ffn_gate_inp.bias", tensor)]

    # Per-expert weights: block_sparse_moe.experts.{e}.{w1|w2|w3|gate_proj|up_proj|down_proj}.weight
    em = re.match(
        r"^(?:block_sparse_moe|mlp|feed_forward|moe)\.experts\.(\d+)\.(w1|w2|w3|gate_proj|up_proj|down_proj)\.(weight|bias)$",
        sub,
    )
    if em:
        e_idx = int(em.group(1))
        proj = em.group(2)
        suf = em.group(3)
        proj_map = {
            "w1": "ffn_gate",
            "gate_proj": "ffn_gate",
            "w3": "ffn_up",
            "up_proj": "ffn_up",
            "w2": "ffn_down",
            "down_proj": "ffn_down",
        }
        return [(f"{p}.exp.{e_idx}.{proj_map[proj]}.{suf}", tensor)]

    # Fused 3D expert tensors: experts.(gate_proj|up_proj|down_proj|w1|w2|w3) shape [num_experts, out, in]
    fm = re.match(
        r"^(?:block_sparse_moe|mlp|feed_forward|moe)\.experts\.(w1|w2|w3|gate_proj|up_proj|down_proj)(?:\.weight)?$",
        sub,
    )
    if fm and tensor.ndim == 3:
        proj_map = {
            "w1": "ffn_gate",
            "gate_proj": "ffn_gate",
            "w3": "ffn_up",
            "up_proj": "ffn_up",
            "w2": "ffn_down",
            "down_proj": "ffn_down",
        }
        canon_proj = proj_map[fm.group(1)]
        return [(f"{p}.exp.{e}.{canon_proj}.weight", tensor[e]) for e in range(tensor.shape[0])]

    # Shared experts (Qwen2-MoE / DeepSeek-MoE)
    sh_map = {
        "mlp.shared_expert.gate_proj.weight": f"{p}.shexp.ffn_gate.weight",
        "mlp.shared_expert.up_proj.weight": f"{p}.shexp.ffn_up.weight",
        "mlp.shared_expert.down_proj.weight": f"{p}.shexp.ffn_down.weight",
        "mlp.shared_experts.gate_proj.weight": f"{p}.shexp.ffn_gate.weight",
        "mlp.shared_experts.up_proj.weight": f"{p}.shexp.ffn_up.weight",
        "mlp.shared_experts.down_proj.weight": f"{p}.shexp.ffn_down.weight",
        "mlp.shared_expert_gate.weight": f"{p}.shexp.shared_gate.weight",
    }
    if sub in sh_map:
        return [(sh_map[sub], tensor)]

    # --- Mamba / SSM layers ---
    mamba_sub = sub[6:] if sub.startswith("mixer.") else (sub[6:] if sub.startswith("mamba.") else sub)
    mamba_map = {
        "in_proj.weight": f"{p}.ssm_in.weight",
        "in_proj.bias": f"{p}.ssm_in.bias",
        "conv1d.weight": f"{p}.ssm_conv1d.weight",
        "conv1d.bias": f"{p}.ssm_conv1d.bias",
        "x_proj.weight": f"{p}.ssm_x.weight",
        "dt_proj.weight": f"{p}.ssm_dt.weight",
        "dt_proj.bias": f"{p}.ssm_dt.bias",
        "A_log": f"{p}.ssm_a",
        "D": f"{p}.ssm_d",
        "out_proj.weight": f"{p}.ssm_out.weight",
        "out_proj.bias": f"{p}.ssm_out.bias",
    }
    if mamba_sub in mamba_map:
        out_t = tensor
        # Flatten Conv1D [d_inner, 1, d_conv] -> [d_inner, d_conv]
        if mamba_sub == "conv1d.weight" and out_t.ndim == 3:
            out_t = out_t.reshape(out_t.shape[0], out_t.shape[-1])
        return [(mamba_map[mamba_sub], out_t)]

    return [(f"extra.{hf_name}", tensor)]


# ---------------------------------------------------------------------------
# GGUF tensor name & metadata mapper
# ---------------------------------------------------------------------------

def map_gguf_tensor(gguf_name: str, tensor: np.ndarray) -> List[Tuple[str, np.ndarray]]:
    """
    Map GGUF tensor names (llama.cpp standard) to canonical `.lychee` names.
    Automatically splits GGUF 3D MoE tensors (`blk.i.ffn_gate_exps.weight` -> `blk.i.exp.e.ffn_gate.weight`).
    """
    # GGUF fused 3D MoE experts: blk.{i}.ffn_{gate|up|down}_exps.weight -> [num_experts, out, in]
    em = re.match(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.(weight|bias)$", gguf_name)
    if em and tensor.ndim == 3:
        idx, proj, suf = em.group(1), em.group(2), em.group(3)
        return [
            (f"blk.{idx}.exp.{e}.ffn_{proj}.{suf}", tensor[e])
            for e in range(tensor.shape[0])
        ]

    # GGUF shared experts: blk.{i}.ffn_{gate|up|down}_shexp.weight
    sm = re.match(r"^blk\.(\d+)\.ffn_(gate|up|down)_shexp\.(weight|bias)$", gguf_name)
    if sm:
        idx, proj, suf = sm.group(1), sm.group(2), sm.group(3)
        return [(f"blk.{idx}.shexp.ffn_{proj}.{suf}", tensor)]

    # GGUF shared gate (ensure 2D [1, hidden] even if leading singleton dims were squeezed)
    sg = re.match(r"^blk\.(\d+)\.ffn_gate_inp_shexp\.(weight|bias)$", gguf_name)
    if sg:
        if sg.group(2) == "weight" and tensor.ndim == 1:
            tensor = tensor.reshape(1, -1)
        return [(f"blk.{sg.group(1)}.shexp.shared_gate.{sg.group(2)}", tensor)]

    # GGUF already uses `token_embd.weight`, `output_norm.weight`, `output.weight`,
    # `blk.i.attn_q.weight`, `blk.i.ffn_gate.weight`, `blk.i.ffn_gate_inp.weight`, `blk.i.ssm_*`!
    if gguf_name.endswith(".ssm_conv1d.weight") and tensor.ndim == 3:
        tensor = tensor.reshape(tensor.shape[0], tensor.shape[-1])
    return [(gguf_name, tensor)]
