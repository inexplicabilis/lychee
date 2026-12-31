"""
Python inference runtime & chat API for `.lychee` models.

Supports:
  - Dense Transformers (LLaMA, Mistral, Qwen2/3 with QK-Norm, Gemma1/2/3 with +1 RMSNorm & softcap,
    Phi-2/3/4, GPT-2, GPT-NeoX)
  - Mixture of Experts (Mixtral, Qwen2/3-MoE, DeepSeek-MoE, OLMoE — active top-k expert execution
    + shared experts + shared gate)
  - Mamba / State Space Models (recurrent conv1d + SSM state)
  - Hybrid models (per-layer Attention/Mamba + Dense/MoE, e.g. Jamba / Bamba)
  - Lazy on-demand or cached weight dequantization, KV cache, streaming token generation, and
    multi-turn `ChatSession`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple, Union

import numpy as np

from .format import LycheeReader, TensorInfo
from .quant import dequantize_row, dequantize_tensor, matvec_quant
from .tokenizer import LycheeTokenizer


# ---------------------------------------------------------------------------
# Math primitives (identical to Rust/WASM runtime)
# ---------------------------------------------------------------------------

def _rmsnorm(x: np.ndarray, w: np.ndarray, eps: float, plus_one: bool = False) -> np.ndarray:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps, dtype=np.float32)
    scale = (1.0 + w) if plus_one else w
    return (x / rms) * scale


def _layernorm(x: np.ndarray, w: np.ndarray, b: Optional[np.ndarray], eps: float) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    y = ((x - mean) / np.sqrt(var + eps, dtype=np.float32)) * w
    if b is not None:
        y = y + b
    return y


def _silu(x: np.ndarray) -> np.ndarray:
    # Numerically stable sigmoid * x
    x_clip = np.clip(x, -60.0, 60.0)
    return x * (1.0 / (1.0 + np.exp(-x_clip)))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.where(x > 20.0, x, np.log1p(np.exp(np.clip(x, -60.0, 20.0))))


def _gelu_tanh(x: np.ndarray) -> np.ndarray:
    c = math.sqrt(2.0 / math.pi)
    return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * x * x * x)))


def _gelu_exact(x: np.ndarray) -> np.ndarray:
    # Fast erf approximation matching Rust/WASM
    return _gelu_tanh(x)


def _apply_act(x: np.ndarray, name: str) -> np.ndarray:
    if name == "silu":
        return _silu(x)
    if name == "gelu_tanh":
        return _gelu_tanh(x)
    if name == "gelu":
        return _gelu_exact(x)
    if name == "relu":
        return np.maximum(x, 0.0)
    return _silu(x)


def _softmax(x: np.ndarray) -> np.ndarray:
    m = np.max(x)
    e = np.exp(x - m)
    return e / np.sum(e)


def _apply_rope(
    vec: np.ndarray,
    pos: int,
    rope_dim: int,
    rope_theta: float,
    rope_style: str,
) -> np.ndarray:
    """Apply RoPE in-place-like to vec of shape (num_heads, head_dim)."""
    if rope_style == "none" or rope_dim <= 0:
        return vec
    out = vec.copy()
    half = rope_dim // 2
    idx = np.arange(half, dtype=np.float32)
    freqs = 1.0 / (rope_theta ** (2.0 * idx / float(rope_dim)))
    angles = float(pos) * freqs
    cos = np.cos(angles).astype(np.float32)
    sin = np.sin(angles).astype(np.float32)

    if rope_style == "neox":
        x1 = out[:, :half].copy()
        x2 = out[:, half : 2 * half].copy()
        out[:, :half] = x1 * cos - x2 * sin
        out[:, half : 2 * half] = x1 * sin + x2 * cos
    else:
        # Interleaved ("normal") RoPE
        x1 = out[:, 0 : 2 * half : 2].copy()
        x2 = out[:, 1 : 2 * half : 2].copy()
        out[:, 0 : 2 * half : 2] = x1 * cos - x2 * sin
        out[:, 1 : 2 * half : 2] = x1 * sin + x2 * cos
    return out


# ---------------------------------------------------------------------------
# Stateful KV + SSM cache
# ---------------------------------------------------------------------------

class _RuntimeState:
    def __init__(self, cfg: Dict[str, Any], max_seq_len: int) -> None:
        self.num_layers = int(cfg["num_hidden_layers"])
        self.num_kv_heads = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg["head_dim"])
        self.max_seq_len = min(int(cfg.get("max_position_embeddings", 2048)), max_seq_len)
        self.layer_types: List[str] = list(cfg.get("layer_types") or ["attention"] * self.num_layers)
        self.d_inner = int(cfg.get("ssm_d_inner", int(cfg["hidden_size"]) * 2))
        self.d_conv = int(cfg.get("ssm_d_conv", 4))
        self.d_state = int(cfg.get("ssm_d_state", 16))
        self.reset()

    def reset(self) -> None:
        self.pos = 0
        self.k_cache: List[Optional[np.ndarray]] = []
        self.v_cache: List[Optional[np.ndarray]] = []
        self.conv_state: List[Optional[np.ndarray]] = []
        self.ssm_state: List[Optional[np.ndarray]] = []
        for i in range(self.num_layers):
            lt = self.layer_types[i] if i < len(self.layer_types) else "attention"
            if lt.startswith("mamba"):
                self.k_cache.append(None)
                self.v_cache.append(None)
                self.conv_state.append(np.zeros((self.d_inner, self.d_conv), dtype=np.float32))
                self.ssm_state.append(np.zeros((self.d_inner, self.d_state), dtype=np.float32))
            else:
                self.k_cache.append(
                    np.zeros((self.max_seq_len, self.num_kv_heads, self.head_dim), dtype=np.float32)
                )
                self.v_cache.append(
                    np.zeros((self.max_seq_len, self.num_kv_heads, self.head_dim), dtype=np.float32)
                )
                self.conv_state.append(None)
                self.ssm_state.append(None)


# ---------------------------------------------------------------------------
# LycheeModel (Python Runtime)
# ---------------------------------------------------------------------------

class LycheeModel:
    """Load and run inference / chat on any `.lychee` model in Python."""

    def __init__(
        self,
        path: Union[str, Path],
        max_seq_len: int = 2048,
        cache_dequantized: bool = True,
        max_cache_mb: float = 2048.0,
    ) -> None:
        self.reader = LycheeReader(path)
        self.metadata: Dict[str, Any] = self.reader.metadata
        self.architecture: str = str(self.metadata.get("architecture", "llama"))
        self.config: Dict[str, Any] = dict(self.metadata.get("config", {}))
        self.tokenizer = LycheeTokenizer(self.reader.tokenizer_data)
        self.cache_dequantized = cache_dequantized
        self._max_cache_bytes = int(max(0.0, max_cache_mb) * 1024 * 1024)
        self._cache_bytes = 0
        self._weight_cache: Dict[str, np.ndarray] = {}
        self.state = _RuntimeState(self.config, max_seq_len=max_seq_len)

    @classmethod
    def load(
        cls,
        path: Union[str, Path],
        max_seq_len: int = 2048,
        cache_dequantized: bool = True,
        max_cache_mb: float = 2048.0,
    ) -> "LycheeModel":
        return cls(
            path,
            max_seq_len=max_seq_len,
            cache_dequantized=cache_dequantized,
            max_cache_mb=max_cache_mb,
        )

    def info(self) -> Dict[str, Any]:
        return {
            "path": str(self.reader.path),
            "file_size_bytes": self.reader.file_size,
            "architecture": self.architecture,
            "model_name": self.metadata.get("model_name"),
            "config": self.config,
            "lychee": self.metadata.get("lychee", {}),
            "vocab_size": self.tokenizer.vocab_size,
            "tensor_count": len(self.reader.tensor_list),
        }

    def reset(self) -> None:
        """Clear KV cache and recurrent SSM states."""
        self.state.reset()

    def close(self) -> None:
        self._weight_cache.clear()
        self.reader.close()

    def __enter__(self) -> "LycheeModel":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    # --- Weight loading ---

    def _get_tensor(self, name: str) -> np.ndarray:
        if self.cache_dequantized and name in self._weight_cache:
            return self._weight_cache[name]
        info: TensorInfo = self.reader.tensors[name]
        raw = self.reader.get_tensor_u8(name)
        arr = dequantize_tensor(raw, info.shape, info.dtype)
        if self.cache_dequantized and (self._cache_bytes + arr.nbytes <= self._max_cache_bytes or arr.nbytes <= 256 * 1024):
            self._weight_cache[name] = arr
            self._cache_bytes += arr.nbytes
        return arr

    def _get_tensor_1d(self, name: str) -> np.ndarray:
        return self._get_tensor(name).reshape(-1)

    def _get_tensor_2d(self, name: str) -> np.ndarray:
        info = self.reader.tensors[name]
        return self._get_tensor(name).reshape(info.rows, info.cols)

    def _get_optional(self, name: str) -> Optional[np.ndarray]:
        if not self.reader.has_tensor(name):
            return None
        return self._get_tensor_1d(name)

    def _embed_row(self, name: str, idx: int) -> np.ndarray:
        info = self.reader.tensors[name]
        clamped = max(0, min(idx, info.rows - 1))
        if self.cache_dequantized and name in self._weight_cache:
            return self._weight_cache[name].reshape(info.rows, info.cols)[clamped].copy()
        row_u8 = self.reader.get_row_u8(name, clamped)
        return dequantize_row(row_u8, info.cols, info.dtype)

    def _linear(self, x: np.ndarray, w_name: str, b_name: Optional[str] = None) -> np.ndarray:
        info = self.reader.tensors[w_name]
        if self.cache_dequantized and w_name in self._weight_cache:
            y = self._weight_cache[w_name].reshape(info.rows, info.cols) @ x
        elif self.cache_dequantized and (self._cache_bytes + info.numel * 4 <= self._max_cache_bytes):
            try:
                w = self._get_tensor_2d(w_name)
                y = w @ x
            except MemoryError:
                raw = self.reader.get_tensor_u8(w_name)
                y = matvec_quant(raw, info.rows, info.cols, info.dtype, x)
        else:
            raw = self.reader.get_tensor_u8(w_name)
            y = matvec_quant(raw, info.rows, info.cols, info.dtype, x)
        if b_name and self.reader.has_tensor(b_name):
            y = y + self._get_tensor_1d(b_name)
        return y.astype(np.float32, copy=False)

    def _norm(self, x: np.ndarray, w_name: str, b_name: Optional[str] = None) -> np.ndarray:
        w = self._get_tensor_1d(w_name)
        ntype = self.config.get("norm_type", "rmsnorm")
        eps = float(self.config.get("norm_eps", 1e-5))
        if ntype == "layernorm":
            b = self._get_optional(b_name) if b_name else None
            return _layernorm(x, w, b, eps)
        return _rmsnorm(x, w, eps, plus_one=(ntype == "rmsnorm_plus1"))

    # --- Forward pass for 1 token ---

    def forward_token(self, token_id: int, compute_logits: bool = True) -> np.ndarray:
        """Run one autoregressive step for `token_id`, updating KV/SSM state, returning logits."""
        cfg = self.config
        pos = self.state.pos
        if pos >= self.state.max_seq_len:
            raise RuntimeError(f"Sequence length exceeded max_seq_len={self.state.max_seq_len}")

        # 1. Token embedding (+ optional learned pos embedding & Gemma scale)
        x = self._embed_row("token_embd.weight", token_id).astype(np.float32)
        embed_scale = float(cfg.get("embed_scale", 1.0))
        if embed_scale != 1.0:
            x = x * embed_scale
        if cfg.get("use_pos_embd") and self.reader.has_tensor("pos_embd.weight"):
            x = x + self._embed_row("pos_embd.weight", pos)

        num_layers = int(cfg["num_hidden_layers"])
        layer_types = self.state.layer_types
        hidden_act = str(cfg.get("hidden_act", "silu"))

        for i in range(num_layers):
            p = f"blk.{i}"
            lt = layer_types[i] if i < len(layer_types) else "attention"

            # --- Sequence Mixer: Mamba SSM OR Multi-Head / Grouped-Query Attention ---
            if lt.startswith("mamba"):
                x = self._forward_mamba_layer(x, i, p)
            else:
                x = self._forward_attn_layer(x, i, p, pos)

            # --- Channel Mixer: MoE OR Dense FFN (if present on this layer) ---
            has_moe = self.reader.has_tensor(f"{p}.ffn_gate_inp.weight")
            has_dense = self.reader.has_tensor(f"{p}.ffn_up.weight")
            if has_moe or has_dense:
                h = self._norm(x, f"{p}.ffn_norm.weight", f"{p}.ffn_norm.bias")
                if has_moe:
                    ffn_out = self._forward_moe(h, p, hidden_act)
                else:
                    ffn_out = self._forward_dense_ffn(h, p, hidden_act)
                if self.reader.has_tensor(f"{p}.post_ffn_norm.weight"):
                    ffn_out = self._norm(ffn_out, f"{p}.post_ffn_norm.weight")
                x = x + ffn_out

        self.state.pos += 1

        if not compute_logits:
            return np.empty(0, dtype=np.float32)

        # Final norm + LM head
        x = self._norm(x, "output_norm.weight", "output_norm.bias")
        out_w = "output.weight" if self.reader.has_tensor("output.weight") else "token_embd.weight"
        logits = self._linear(x, out_w)

        softcap = float(cfg.get("final_logit_softcap", 0.0))
        if softcap > 0.0:
            logits = softcap * np.tanh(logits / softcap)
        return logits

    def _forward_attn_layer(self, x: np.ndarray, layer_idx: int, p: str, pos: int) -> np.ndarray:
        cfg = self.config
        n_heads = int(cfg["num_attention_heads"])
        n_kv = int(cfg["num_key_value_heads"])
        head_dim = int(cfg["head_dim"])
        rope_dim = int(cfg.get("rope_dim", head_dim))
        rope_theta = float(cfg.get("rope_theta", 10000.0))
        rope_style = str(cfg.get("rope_style", "neox"))
        sliding_window = int(cfg.get("sliding_window", 0))
        attn_softcap = float(cfg.get("attn_logit_softcap", 0.0))
        eps = float(cfg.get("norm_eps", 1e-5))
        plus_one = cfg.get("norm_type") == "rmsnorm_plus1"

        h = self._norm(x, f"{p}.attn_norm.weight", f"{p}.attn_norm.bias")
        q = self._linear(h, f"{p}.attn_q.weight", f"{p}.attn_q.bias").reshape(n_heads, head_dim)
        k = self._linear(h, f"{p}.attn_k.weight", f"{p}.attn_k.bias").reshape(n_kv, head_dim)
        v = self._linear(h, f"{p}.attn_v.weight", f"{p}.attn_v.bias").reshape(n_kv, head_dim)

        # Optional QK-Norm (Qwen3, Gemma3, OLMoE)
        if self.reader.has_tensor(f"{p}.attn_q_norm.weight"):
            qw = self._get_tensor_1d(f"{p}.attn_q_norm.weight")
            q = _rmsnorm(q, qw, eps, plus_one=plus_one)
        if self.reader.has_tensor(f"{p}.attn_k_norm.weight"):
            kw = self._get_tensor_1d(f"{p}.attn_k_norm.weight")
            k = _rmsnorm(k, kw, eps, plus_one=plus_one)

        q = _apply_rope(q, pos, rope_dim, rope_theta, rope_style)
        k = _apply_rope(k, pos, rope_dim, rope_theta, rope_style)

        k_cache = self.state.k_cache[layer_idx]
        v_cache = self.state.v_cache[layer_idx]
        assert k_cache is not None and v_cache is not None
        k_cache[pos] = k
        v_cache[pos] = v

        start_t = max(0, pos - sliding_window + 1) if sliding_window > 0 else 0
        inv_sqrt_d = 1.0 / math.sqrt(float(head_dim))
        group_size = max(1, n_heads // n_kv)

        attn_out = np.empty((n_heads, head_dim), dtype=np.float32)
        for qh in range(n_heads):
            kvh = qh // group_size
            keys = k_cache[start_t : pos + 1, kvh, :]  # [T, head_dim]
            vals = v_cache[start_t : pos + 1, kvh, :]  # [T, head_dim]
            scores = (keys @ q[qh]) * inv_sqrt_d
            if attn_softcap > 0.0:
                scores = attn_softcap * np.tanh(scores / attn_softcap)
            probs = _softmax(scores)
            attn_out[qh] = probs @ vals

        proj = self._linear(attn_out.reshape(-1), f"{p}.attn_output.weight", f"{p}.attn_output.bias")
        if self.reader.has_tensor(f"{p}.post_attn_norm.weight"):
            proj = self._norm(proj, f"{p}.post_attn_norm.weight")
        return x + proj

    def _forward_mamba_layer(self, x: np.ndarray, layer_idx: int, p: str) -> np.ndarray:
        cfg = self.config
        d_inner = int(cfg["ssm_d_inner"])
        d_state = int(cfg["ssm_d_state"])
        dt_rank = int(cfg["ssm_dt_rank"])

        h = self._norm(x, f"{p}.attn_norm.weight", f"{p}.attn_norm.bias")
        xz = self._linear(h, f"{p}.ssm_in.weight", f"{p}.ssm_in.bias")
        x_branch = xz[:d_inner]
        z_branch = xz[d_inner:]

        # Causal depthwise Conv1D update
        c_state = self.state.conv_state[layer_idx]
        s_state = self.state.ssm_state[layer_idx]
        assert c_state is not None and s_state is not None

        c_state[:, :-1] = c_state[:, 1:]
        c_state[:, -1] = x_branch

        conv_w = self._get_tensor_2d(f"{p}.ssm_conv1d.weight")  # [d_inner, d_conv]
        u = np.sum(c_state * conv_w, axis=-1)
        if self.reader.has_tensor(f"{p}.ssm_conv1d.bias"):
            u = u + self._get_tensor_1d(f"{p}.ssm_conv1d.bias")
        u = _silu(u)

        # Project u -> (dt_in, B, C)
        x_dbl = self._linear(u, f"{p}.ssm_x.weight")
        dt_in = x_dbl[:dt_rank]
        B = x_dbl[dt_rank : dt_rank + d_state]
        C = x_dbl[dt_rank + d_state : dt_rank + 2 * d_state]

        dt = _softplus(self._linear(dt_in, f"{p}.ssm_dt.weight", f"{p}.ssm_dt.bias"))
        A_log = self._get_tensor_2d(f"{p}.ssm_a")  # [d_inner, d_state]
        A = -np.exp(A_log)
        D = self._get_tensor_1d(f"{p}.ssm_d")      # [d_inner]

        # Selective scan recurrence step
        dA = np.exp(dt[:, None] * A)
        dB_u = (dt * u)[:, None] * B[None, :]
        s_state[:] = dA * s_state + dB_u

        y = np.sum(s_state * C[None, :], axis=-1) + D * u
        y = y * _silu(z_branch)

        out = self._linear(y, f"{p}.ssm_out.weight", f"{p}.ssm_out.bias")
        return x + out

    def _forward_dense_ffn(self, h: np.ndarray, p: str, act: str) -> np.ndarray:
        if self.reader.has_tensor(f"{p}.ffn_gate.weight"):
            g = _apply_act(self._linear(h, f"{p}.ffn_gate.weight", f"{p}.ffn_gate.bias"), act)
            u = self._linear(h, f"{p}.ffn_up.weight", f"{p}.ffn_up.bias")
            return self._linear(g * u, f"{p}.ffn_down.weight", f"{p}.ffn_down.bias")
        u = _apply_act(self._linear(h, f"{p}.ffn_up.weight", f"{p}.ffn_up.bias"), act)
        return self._linear(u, f"{p}.ffn_down.weight", f"{p}.ffn_down.bias")

    def _forward_moe(self, h: np.ndarray, p: str, act: str) -> np.ndarray:
        cfg = self.config
        top_k = max(1, int(cfg.get("num_experts_per_tok", 2)))
        norm_topk = bool(cfg.get("norm_topk_prob", True))
        router_act = str(cfg.get("router_act", "softmax"))

        router_logits = self._linear(h, f"{p}.ffn_gate_inp.weight", f"{p}.ffn_gate_inp.bias")
        probs = _sigmoid(router_logits) if router_act == "sigmoid" else _softmax(router_logits)

        # Deterministic top-k (descending prob, tie-break ascending index)
        order = sorted(range(len(probs)), key=lambda idx: (-float(probs[idx]), idx))
        selected = order[:top_k]
        weights = np.array([float(probs[idx]) for idx in selected], dtype=np.float32)
        if norm_topk:
            wsum = float(np.sum(weights))
            if wsum > 0.0:
                weights = weights / wsum

        out = np.zeros_like(h)
        for e_idx, w in zip(selected, weights):
            ep = f"{p}.exp.{e_idx}"
            if self.reader.has_tensor(f"{ep}.ffn_gate.weight"):
                g = _apply_act(self._linear(h, f"{ep}.ffn_gate.weight"), act)
                u = self._linear(h, f"{ep}.ffn_up.weight")
                e_out = self._linear(g * u, f"{ep}.ffn_down.weight")
            else:
                u = _apply_act(self._linear(h, f"{ep}.ffn_up.weight"), act)
                e_out = self._linear(u, f"{ep}.ffn_down.weight")
            out = out + w * e_out

        # Optional shared expert (Qwen2-MoE / DeepSeek-MoE)
        if self.reader.has_tensor(f"{p}.shexp.ffn_down.weight"):
            sp = f"{p}.shexp"
            if self.reader.has_tensor(f"{sp}.ffn_gate.weight"):
                sg = _apply_act(self._linear(h, f"{sp}.ffn_gate.weight"), act)
                su = self._linear(h, f"{sp}.ffn_up.weight")
                sh_out = self._linear(sg * su, f"{sp}.ffn_down.weight")
            else:
                su = _apply_act(self._linear(h, f"{sp}.ffn_up.weight"), act)
                sh_out = self._linear(su, f"{sp}.ffn_down.weight")
            if self.reader.has_tensor(f"{sp}.shared_gate.weight"):
                gate_val = float(_sigmoid(self._linear(h, f"{sp}.shared_gate.weight"))[0])
                sh_out = sh_out * gate_val
            out = out + sh_out

        return out

    # --- Sampling & Generation ---

    def _sample(
        self,
        logits: np.ndarray,
        temperature: float,
        top_k: int,
        top_p: float,
        repeat_penalty: float,
        history: List[int],
        rng: np.random.Generator,
    ) -> int:
        vec = logits.astype(np.float32, copy=True)
        if repeat_penalty != 1.0 and history:
            for tid in set(history[-64:]):
                if 0 <= tid < len(vec):
                    if vec[tid] > 0:
                        vec[tid] /= repeat_penalty
                    else:
                        vec[tid] *= repeat_penalty

        if temperature <= 0.0:
            return int(np.argmax(vec))

        vec /= float(temperature)
        if 0 < top_k < len(vec):
            kth = np.argpartition(vec, -top_k)[-top_k]
            thresh = vec[kth]
            vec[vec < thresh] = -np.inf

        probs = _softmax(vec)
        if 0.0 < top_p < 1.0:
            sorted_idx = np.argsort(-probs)
            sorted_probs = probs[sorted_idx]
            cum = np.cumsum(sorted_probs)
            keep = cum <= top_p
            keep[0] = True
            filtered_idx = sorted_idx[keep]
            filtered_probs = sorted_probs[keep]
            filtered_probs /= np.sum(filtered_probs)
            return int(rng.choice(filtered_idx, p=filtered_probs))

        return int(rng.choice(len(probs), p=probs))

    def stream_tokens(
        self,
        prompt_ids: List[int],
        max_tokens: int = 128,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
        repeat_penalty: float = 1.1,
        seed: Optional[int] = None,
        reset_state: bool = True,
    ) -> Iterator[int]:
        if reset_state:
            self.reset()
        if not prompt_ids:
            prompt_ids = [max(0, self.tokenizer.bos_id)]

        rng = np.random.default_rng(seed)
        logits: Optional[np.ndarray] = None
        last_idx = len(prompt_ids) - 1
        for idx, tid in enumerate(prompt_ids):
            logits = self.forward_token(int(tid), compute_logits=(idx == last_idx))

        assert logits is not None
        history = list(prompt_ids)
        for _ in range(max_tokens):
            next_id = self._sample(
                logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repeat_penalty=repeat_penalty,
                history=history,
                rng=rng,
            )
            if next_id in self.tokenizer.eos_ids:
                break
            yield next_id
            history.append(next_id)
            if self.state.pos >= self.state.max_seq_len:
                break
            logits = self.forward_token(next_id)

    def stream(
        self,
        prompt: str,
        max_tokens: int = 128,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
        repeat_penalty: float = 1.1,
        seed: Optional[int] = None,
        reset_state: bool = True,
    ) -> Iterator[str]:
        """Stream decoded text chunks token-by-token."""
        prompt_ids = self.tokenizer.encode(prompt)
        generated: List[int] = []
        prev_text = ""
        for tid in self.stream_tokens(
            prompt_ids,
            max_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repeat_penalty=repeat_penalty,
            seed=seed,
            reset_state=reset_state,
        ):
            generated.append(tid)
            full_text = self.tokenizer.decode(generated)
            delta = full_text[len(prev_text) :]
            prev_text = full_text
            if delta:
                yield delta

    def generate(
        self,
        prompt: str,
        max_tokens: int = 128,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
        repeat_penalty: float = 1.1,
        seed: Optional[int] = None,
        on_token: Optional[Callable[[str], None]] = None,
    ) -> str:
        """Generate completion text for a prompt."""
        chunks: List[str] = []
        for piece in self.stream(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repeat_penalty=repeat_penalty,
            seed=seed,
            reset_state=True,
        ):
            chunks.append(piece)
            if on_token is not None:
                on_token(piece)
        return "".join(chunks)

    def chat(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
        repeat_penalty: float = 1.1,
        seed: Optional[int] = None,
        on_token: Optional[Callable[[str], None]] = None,
    ) -> str:
        """Format chat messages using the model's embedded chat format and generate a reply."""
        prompt = self.tokenizer.format_chat(messages, add_generation_prompt=True)
        return self.generate(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repeat_penalty=repeat_penalty,
            seed=seed,
            on_token=on_token,
        )

    def create_chat_session(self, system_prompt: Optional[str] = None) -> "ChatSession":
        return ChatSession(self, system_prompt=system_prompt)


class ChatSession:
    """Multi-turn conversational session wrapper around a `LycheeModel` with KV-cache prefix reuse."""

    def __init__(self, model: LycheeModel, system_prompt: Optional[str] = None) -> None:
        self.model = model
        self.messages: List[Dict[str, str]] = []
        self._cached_ids: List[int] = []
        if system_prompt:
            self.messages.append({"role": "system", "content": system_prompt})

    def send(
        self,
        user_message: str,
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
        repeat_penalty: float = 1.1,
        on_token: Optional[Callable[[str], None]] = None,
    ) -> str:
        self.messages.append({"role": "user", "content": user_message})
        prompt = self.model.tokenizer.format_chat(self.messages, add_generation_prompt=True)
        prompt_ids = self.model.tokenizer.encode(prompt)

        # Reuse KV cache if the new prompt extends the previously cached prefix
        can_reuse = (
            len(self._cached_ids) > 0
            and len(prompt_ids) > len(self._cached_ids)
            and prompt_ids[: len(self._cached_ids)] == self._cached_ids
            and self.model.state.pos == len(self._cached_ids)
        )
        if can_reuse:
            delta_ids = prompt_ids[len(self._cached_ids) :]
            reset_state = False
        else:
            delta_ids = prompt_ids
            reset_state = True

        generated: List[int] = []
        prev_text = ""
        chunks: List[str] = []
        for tid in self.model.stream_tokens(
            delta_ids,
            max_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repeat_penalty=repeat_penalty,
            reset_state=reset_state,
        ):
            generated.append(tid)
            full_text = self.model.tokenizer.decode(generated)
            piece = full_text[len(prev_text) :]
            prev_text = full_text
            if piece:
                chunks.append(piece)
                if on_token is not None:
                    on_token(piece)

        reply = "".join(chunks)
        self.messages.append({"role": "assistant", "content": reply})
        self._cached_ids = (list(prompt_ids) + generated)[: self.model.state.pos]
        return reply

    def reset(self, keep_system: bool = True) -> None:
        if keep_system and self.messages and self.messages[0]["role"] == "system":
            self.messages = [self.messages[0]]
        else:
            self.messages = []
        self._cached_ids = []
        self.model.reset()
