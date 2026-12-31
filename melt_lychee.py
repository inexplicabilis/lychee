#!/usr/bin/env python3
"""
melt_lychee.py — Melt (merge) multiple `.lychee` AI model files into a single `.lychee` model
by combining their weights.

Supports Dense Transformers, Mixture-of-Experts (MoE), Mamba/SSM, and Hybrid `.lychee` models,
with multiple weight-merging algorithms:
  - linear           : Weighted average of model weights (2+ models, default)
  - slerp            : Spherical Linear Interpolation (2 models)
  - task_arithmetic  : Base + weighted sum of task vectors (requires --base)
  - ties             : TIES-Merging — Trim, Elect Sign, & Disjoint Merge (requires --base)
  - dare_linear      : DARE (Drop And REscale) + linear task arithmetic (requires --base)
  - dare_ties        : DARE (Drop And REscale) + TIES sign election & merge (requires --base)

Usage:
  # Equal-weight linear melt of two models
  python melt_lychee.py model_a.lychee model_b.lychee -o melted.lychee

  # Weighted linear melt (via --weights or inline path:weight syntax)
  python melt_lychee.py -i model_a.lychee model_b.lychee -w 0.7 0.3 -o melted.lychee
  python melt_lychee.py -i model_a.lychee:0.7 model_b.lychee:0.3 -o melted.lychee

  # SLERP merge of two models with interpolation factor t=0.35
  python melt_lychee.py model_a.lychee model_b.lychee -m slerp --t 0.35 -o slerp.lychee

  # TIES / DARE-TIES merge of 3 fine-tunes onto a shared base model
  python melt_lychee.py ft1.lychee ft2.lychee ft3.lychee --base base.lychee -m ties --density 0.5 -o ties.lychee

  # Re-quantize the melted model using a specific Lychee compression profile
  python melt_lychee.py model_a.lychee model_b.lychee -o melted_ultra.lychee --profile ultra
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from lychee.format import LycheeReader, LycheeWriter, QuantType
from lychee.quant import PROFILES, choose_quant_type, dequantize_tensor, quantize_tensor

MERGE_METHODS: Tuple[str, ...] = (
    "linear",
    "slerp",
    "task_arithmetic",
    "ties",
    "dare_linear",
    "dare_ties",
)

DELTA_METHODS = frozenset({"task_arithmetic", "ties", "dare_linear", "dare_ties"})

# Structural config keys that must match for weight melting to produce a valid model
_STRICT_CONFIG_KEYS: Tuple[str, ...] = (
    "vocab_size",
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "norm_type",
    "hidden_act",
    "ffn_gated",
    "rope_style",
    "num_experts",
    "layer_types",
)

# Soft config keys that trigger a warning if mismatched (still mergeable)
_WARN_CONFIG_KEYS: Tuple[str, ...] = (
    "rope_theta",
    "rope_dim",
    "norm_eps",
    "max_position_embeddings",
    "num_experts_per_tok",
    "embed_scale",
    "sliding_window",
    "attn_logit_softcap",
    "final_logit_softcap",
)

# Threshold above which TIES/DARE-TIES switches to 2-pass streaming to bound peak RAM
_STREAMING_NUMEL_THRESHOLD = 16_000_000


# ---------------------------------------------------------------------------
# Input parsing & compatibility validation
# ---------------------------------------------------------------------------


def parse_model_spec(spec: Union[str, Path]) -> Tuple[Path, Optional[float]]:
    """
    Parse a model path specification, optionally containing an inline `:weight` suffix.

    Handles Windows drive letters (e.g. `C:\\dir\\model.lychee:0.7`) safely:
    only splits on the last `:` if the full string is not an existing path, the prefix
    is longer than a single drive letter, and the suffix parses as a finite float.
    """
    if isinstance(spec, Path):
        return spec, None
    raw = str(spec)
    direct = Path(raw)
    if direct.exists():
        return direct, None
    if ":" in raw:
        prefix, suffix = raw.rsplit(":", 1)
        if len(prefix) > 1 and suffix:
            try:
                w = float(suffix)
            except ValueError:
                return direct, None
            if math.isfinite(w):
                return Path(prefix), w
    return direct, None


def _resolve_tensor_info(reader: LycheeReader, name: str):
    """Return (resolved_name, TensorInfo) handling tied output.weight -> token_embd.weight."""
    if name in reader.tensors:
        return name, reader.tensors[name]
    if (
        name == "output.weight"
        and reader.metadata.get("config", {}).get("tie_word_embeddings", False)
        and "token_embd.weight" in reader.tensors
    ):
        return "token_embd.weight", reader.tensors["token_embd.weight"]
    return None, None


def _dequantize_from_reader(reader: LycheeReader, name: str) -> np.ndarray:
    """Dequantize a canonical tensor from a LycheeReader into a float32 ndarray."""
    resolved, info = _resolve_tensor_info(reader, name)
    if info is None or resolved is None:
        raise KeyError(f"Tensor '{name}' not found in {reader.path}")
    raw_u8 = reader.get_tensor_u8(resolved)
    arr = dequantize_tensor(raw_u8, info.shape, info.dtype)
    del raw_u8
    return arr


def _validate_and_collect_tensors(
    readers: Sequence[LycheeReader],
    base_reader: Optional[LycheeReader],
    ref_reader: LycheeReader,
    verbose: bool = True,
) -> Tuple[List[Tuple[str, Tuple[int, ...]]], bool]:
    """
    Validate architecture, config, tokenizer, and tensor compatibility across all models.

    Returns:
      - Ordered list of `(tensor_name, shape)` to produce in the melted output
      - `untied_output`: True if `output.weight` will be written explicitly (not tied)
    """
    all_readers: List[LycheeReader] = ([base_reader] if base_reader is not None else []) + list(
        readers
    )
    ref_arch = ref_reader.metadata.get("architecture")
    ref_cfg = ref_reader.metadata.get("config", {})
    ref_tok = ref_reader.tokenizer_data

    for r in all_readers:
        if r is ref_reader:
            continue
        arch = r.metadata.get("architecture")
        if arch != ref_arch:
            raise ValueError(
                f"Incompatible architectures: '{ref_reader.path}' is '{ref_arch}', "
                f"but '{r.path}' is '{arch}'."
            )
        cfg = r.metadata.get("config", {})
        for key in _STRICT_CONFIG_KEYS:
            v_ref = ref_cfg.get(key)
            v_cur = cfg.get(key)
            if v_ref != v_cur:
                raise ValueError(
                    f"Incompatible config '{key}': '{ref_reader.path}' has {v_ref!r}, "
                    f"but '{r.path}' has {v_cur!r}."
                )
        if verbose:
            for key in _WARN_CONFIG_KEYS:
                v_ref = ref_cfg.get(key)
                v_cur = cfg.get(key)
                if v_ref != v_cur:
                    print(
                        f"[lychee] Warning: config '{key}' differs "
                        f"({v_ref!r} vs {v_cur!r} in '{r.path.name}'); using reference value."
                    )
            tok = r.tokenizer_data
            if len(tok.get("vocab", [])) != len(ref_tok.get("vocab", [])) or tok.get(
                "type"
            ) != ref_tok.get("type"):
                print(
                    f"[lychee] Warning: tokenizer differs in '{r.path.name}' "
                    f"(type={tok.get('type')}, vocab={len(tok.get('vocab', []))}) vs reference "
                    f"(type={ref_tok.get('type')}, vocab={len(ref_tok.get('vocab', []))})."
                )

    # Build canonical tensor order starting from reference model
    any_has_output = any("output.weight" in r.tensors for r in all_readers)
    ordered_names: List[str] = [t.name for t in ref_reader.tensor_list]
    if any_has_output and "output.weight" not in ref_reader.tensors:
        ordered_names.append("output.weight")

    expected_set = set(ordered_names)
    for r in all_readers:
        r_set = set(r.tensors.keys())
        extra = r_set - expected_set
        if extra:
            raise ValueError(
                f"Model '{r.path}' contains unexpected tensors not in reference model: "
                f"{sorted(extra)[:5]}"
            )
        for name in ordered_names:
            _, info = _resolve_tensor_info(r, name)
            if info is None:
                raise ValueError(f"Model '{r.path}' is missing required tensor '{name}'.")

    # Verify shapes match across all models
    tensor_specs: List[Tuple[str, Tuple[int, ...]]] = []
    for name in ordered_names:
        _, ref_info = _resolve_tensor_info(ref_reader, name)
        assert ref_info is not None
        ref_shape = ref_info.shape
        for r in all_readers:
            _, info = _resolve_tensor_info(r, name)
            assert info is not None
            if info.shape != ref_shape:
                raise ValueError(
                    f"Shape mismatch for tensor '{name}': '{ref_reader.path}' has {ref_shape}, "
                    f"but '{r.path}' has {info.shape}."
                )
        tensor_specs.append((name, ref_shape))

    return tensor_specs, any_has_output


# ---------------------------------------------------------------------------
# Weight merging algorithms
# ---------------------------------------------------------------------------


def _make_tensor_rng(seed: int, tensor_name: str, model_idx: int) -> np.random.Generator:
    """Deterministic per-(seed, tensor, model) RNG so DARE is reproducible and streamable."""
    h = hashlib.blake2b(
        f"{seed}:{model_idx}:{tensor_name}".encode("utf-8"), digest_size=16
    ).digest()
    int_seed = int.from_bytes(h, "little")
    return np.random.default_rng(int_seed)


def _merge_linear(
    load_tensor: Callable[[int], np.ndarray],
    count: int,
    weights: Sequence[float],
    shape: Tuple[int, ...],
) -> np.ndarray:
    """Streaming O(1)-RAM weighted linear combination: sum_i (w_i * W_i)."""
    acc = np.zeros(shape, dtype=np.float32)
    for i in range(count):
        w = float(weights[i])
        if w == 0.0:
            continue
        arr = load_tensor(i)
        acc += np.float32(w) * arr
        del arr
    return acc


def _merge_slerp(v0: np.ndarray, v1: np.ndarray, t: float, dot_threshold: float = 0.9995) -> np.ndarray:
    """
    Spherical Linear Interpolation (SLERP) between two weight tensors.

    Falls back smoothly to linear interpolation when vectors are nearly collinear or zero-norm.
    """
    if t <= 0.0:
        return v0.astype(np.float32, copy=True)
    if t >= 1.0:
        return v1.astype(np.float32, copy=True)

    f0 = v0.ravel().astype(np.float64, copy=False)
    f1 = v1.ravel().astype(np.float64, copy=False)
    norm0 = float(np.linalg.norm(f0))
    norm1 = float(np.linalg.norm(f1))

    if norm0 < 1e-12 or norm1 < 1e-12:
        return ((1.0 - t) * v0 + t * v1).astype(np.float32)

    dot = float(np.dot(f0, f1) / (norm0 * norm1))
    dot = max(-1.0, min(1.0, dot))

    if abs(dot) > dot_threshold:
        return ((1.0 - t) * v0 + t * v1).astype(np.float32)

    theta_0 = math.acos(dot)
    sin_theta_0 = math.sin(theta_0)
    if abs(sin_theta_0) < 1e-12:
        return ((1.0 - t) * v0 + t * v1).astype(np.float32)

    s0 = math.sin((1.0 - t) * theta_0) / sin_theta_0
    s1 = math.sin(t * theta_0) / sin_theta_0
    return (np.float32(s0) * v0 + np.float32(s1) * v1).astype(np.float32)


def _trim_threshold(delta: np.ndarray, density: float) -> float:
    """Compute magnitude threshold that keeps the top `density` fraction of entries."""
    if density >= 1.0:
        return 0.0
    flat_abs = np.abs(delta).ravel()
    n = flat_abs.size
    k = max(1, min(n, int(round(density * n))))
    if k >= n:
        return 0.0
    return float(np.partition(flat_abs, n - k)[n - k])


def _apply_dare(delta: np.ndarray, density: float, rng: np.random.Generator) -> np.ndarray:
    """Drop (1 - density) entries randomly and rescale surviving entries by 1 / density."""
    if density >= 1.0:
        return delta
    mask = rng.random(delta.shape, dtype=np.float32) < np.float32(density)
    inv_p = np.float32(1.0 / density)
    out = np.where(mask, delta * inv_p, np.float32(0.0))
    return out


def _merge_task_arithmetic(
    base_arr: np.ndarray,
    load_tensor: Callable[[int], np.ndarray],
    count: int,
    weights: Sequence[float],
    scale: float,
    dare: bool = False,
    density: float = 1.0,
    rng_factory: Optional[Callable[[int], np.random.Generator]] = None,
) -> np.ndarray:
    """Streaming O(1)-RAM Task Arithmetic or DARE-Linear merge."""
    acc = np.zeros_like(base_arr, dtype=np.float32)
    for i in range(count):
        w = float(weights[i])
        if w == 0.0:
            continue
        delta = load_tensor(i) - base_arr
        if dare:
            assert rng_factory is not None
            delta = _apply_dare(delta, density, rng_factory(i))
        acc += np.float32(w) * delta
        del delta
    return (base_arr + np.float32(scale) * acc).astype(np.float32)


def _merge_ties(
    base_arr: np.ndarray,
    load_tensor: Callable[[int], np.ndarray],
    count: int,
    weights: Sequence[float],
    density: float,
    scale: float,
    normalize: bool,
    dare: bool = False,
    rng_factory: Optional[Callable[[int], np.random.Generator]] = None,
) -> np.ndarray:
    """
    TIES-Merging (or DARE-TIES when `dare=True`):
      1. Compute task vectors delta_i = W_i - W_base
      2. Trim by top-`density` magnitude (TIES) or Drop-And-REscale (DARE-TIES)
      3. Elect consensus sign from weighted sum of sparse task vectors
      4. Disjoint merge: combine only entries matching the elected sign
      5. Add scaled merged delta back to W_base

    Automatically uses 2-pass streaming for huge tensors with >2 models to bound RAM.
    """
    shape = base_arr.shape
    use_two_pass = (count > 2) and (base_arr.size > _STREAMING_NUMEL_THRESHOLD)

    if not use_two_pass:
        weighted_deltas: List[Tuple[float, np.ndarray]] = []
        sign_acc = np.zeros(shape, dtype=np.float32)
        for i in range(count):
            w = float(weights[i])
            if w == 0.0:
                continue
            delta = load_tensor(i) - base_arr
            if dare:
                assert rng_factory is not None
                delta = _apply_dare(delta, density, rng_factory(i))
            elif density < 1.0:
                thresh = _trim_threshold(delta, density)
                if thresh > 0.0:
                    delta = np.where(np.abs(delta) >= thresh, delta, np.float32(0.0))
            wd = np.float32(w) * delta
            del delta
            sign_acc += wd
            weighted_deltas.append((abs(w), wd))

        elected = np.sign(sign_acc)
        del sign_acc

        num = np.zeros(shape, dtype=np.float32)
        den = np.zeros(shape, dtype=np.float32)
        for abs_w, wd in weighted_deltas:
            agree = (wd != 0.0) & (np.sign(wd) == elected)
            num += np.where(agree, wd, np.float32(0.0))
            if normalize:
                den += np.where(agree, np.float32(abs_w), np.float32(0.0))
        del weighted_deltas
    else:
        # Pass 1: elect consensus sign (cache TIES thresholds to skip partition on Pass 2)
        sign_acc = np.zeros(shape, dtype=np.float32)
        thresholds: List[float] = [0.0] * count
        for i in range(count):
            w = float(weights[i])
            if w == 0.0:
                continue
            delta = load_tensor(i) - base_arr
            if dare:
                assert rng_factory is not None
                delta = _apply_dare(delta, density, rng_factory(i))
            elif density < 1.0:
                thresh = _trim_threshold(delta, density)
                thresholds[i] = thresh
                if thresh > 0.0:
                    delta = np.where(np.abs(delta) >= thresh, delta, np.float32(0.0))
            sign_acc += np.float32(w) * delta
            del delta

        elected = np.sign(sign_acc)
        del sign_acc

        # Pass 2: disjoint merge using identical masks/thresholds
        num = np.zeros(shape, dtype=np.float32)
        den = np.zeros(shape, dtype=np.float32)
        for i in range(count):
            w = float(weights[i])
            if w == 0.0:
                continue
            delta = load_tensor(i) - base_arr
            if dare:
                assert rng_factory is not None
                delta = _apply_dare(delta, density, rng_factory(i))
            elif density < 1.0 and thresholds[i] > 0.0:
                delta = np.where(np.abs(delta) >= thresholds[i], delta, np.float32(0.0))
            wd = np.float32(w) * delta
            del delta
            agree = (wd != 0.0) & (np.sign(wd) == elected)
            num += np.where(agree, wd, np.float32(0.0))
            if normalize:
                den += np.where(agree, np.float32(abs(w)), np.float32(0.0))

    if normalize:
        merged = np.where(den > 0.0, num / np.where(den > 0.0, den, np.float32(1.0)), np.float32(0.0))
    else:
        merged = num

    return (base_arr + np.float32(scale) * merged).astype(np.float32)


# ---------------------------------------------------------------------------
# Output quantization selection
# ---------------------------------------------------------------------------


def _select_output_quant_type(
    name: str,
    shape: Tuple[int, ...],
    num_layers: int,
    readers: Sequence[LycheeReader],
    base_reader: Optional[LycheeReader],
    profile: str,
    force_dtype: Optional[QuantType],
) -> QuantType:
    """
    Pick output QuantType for a merged tensor:
      - If `force_dtype` is set: apply `choose_quant_type` with `force_dtype` (keeps 1D norms high-precision).
      - If `profile == "preserve"`: keep the highest-precision QuantType present among input models
        (QuantType enum values are ordered highest precision = 0 to lowest = 6).
      - Otherwise: use the named Lychee compression profile via `choose_quant_type`.
    """
    if force_dtype is not None:
        return choose_quant_type(
            name, shape, num_layers, profile="balanced", force_dtype=force_dtype
        )

    if profile == "preserve":
        dtypes: List[QuantType] = []
        for r in readers:
            _, info = _resolve_tensor_info(r, name)
            if info is not None:
                dtypes.append(info.dtype)
        if base_reader is not None:
            _, info = _resolve_tensor_info(base_reader, name)
            if info is not None:
                dtypes.append(info.dtype)
        if dtypes:
            return min(dtypes)  # Lowest enum value = highest precision
        return choose_quant_type(name, shape, num_layers, profile="balanced")

    return choose_quant_type(name, shape, num_layers, profile=profile)


# ---------------------------------------------------------------------------
# Main melting API
# ---------------------------------------------------------------------------


def melt_lychee(
    inputs: Sequence[Union[str, Path]],
    output_path: Union[str, Path],
    weights: Optional[Sequence[float]] = None,
    method: str = "linear",
    base: Optional[Union[str, Path]] = None,
    profile: str = "preserve",
    force_quant: Optional[str] = None,
    density: float = 0.5,
    scale: float = 1.0,
    normalize: bool = True,
    t: Optional[float] = None,
    seed: int = 42,
    model_name: Optional[str] = None,
    tokenizer_from: Optional[int] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Melt multiple `.lychee` models into a single `.lychee` file by combining their weights.

    Args:
        inputs: List of `.lychee` file paths (strings may optionally use `path:weight` syntax).
        output_path: Destination `.lychee` file path.
        weights: Optional per-model blending weights (defaults to equal weights).
        method: Weight combination algorithm (`linear`, `slerp`, `task_arithmetic`,
                `ties`, `dare_linear`, `dare_ties`).
        base: Base `.lychee` model path (required for delta methods: `task_arithmetic`,
              `ties`, `dare_linear`, `dare_ties`).
        profile: Output quantization profile (`preserve` keeps highest input precision per tensor,
                 or one of `extreme`, `ultra`, `balanced`, `quality`, `q8`, `fp16`).
        force_quant: Optional QuantType name (`F32`, `F16`, `LQ8_0`, `LQ4_0`, `LQ3_K`, `LQ2_K`, `LQ1_58`)
                     forcing quantization of all 2D+ weight tensors.
        density: Fraction of task-vector weights to keep in `(0, 1]` for `ties`, `dare_linear`, `dare_ties`.
        scale: Global multiplier applied to merged task vector in delta methods (default `1.0`).
        normalize: Normalize weights to sum to 1.0 (or divide by agreeing weight sum in TIES).
        t: Convenience interpolation factor in `[0, 1]` for `slerp` (equivalent to weights `[1 - t, t]`).
        seed: Random seed for DARE methods (`dare_linear`, `dare_ties`).
        model_name: Optional custom `model_name` stored in output metadata.
        tokenizer_from: 0-based index into `inputs` to copy tokenizer/metadata from
                        (defaults to `base` if provided, else `0`).
        verbose: Print progress and summary statistics.

    Returns:
        Summary dict from `LycheeWriter.write()` augmented with melt metadata and timing.
    """
    t0 = time.perf_counter()

    method = method.lower()
    if method not in MERGE_METHODS:
        raise ValueError(f"Unknown merge method '{method}'. Choose from: {MERGE_METHODS}")

    if profile != "preserve" and profile not in PROFILES:
        raise ValueError(
            f"Unknown profile '{profile}'. Choose 'preserve' or one of: {list(PROFILES.keys())}"
        )

    force_dtype: Optional[QuantType] = None
    if force_quant:
        force_dtype = QuantType[force_quant.upper()]

    if not inputs:
        raise ValueError("At least one input .lychee model is required.")

    # Parse paths & optional inline path:weight specifications
    input_paths: List[Path] = []
    inline_weights: List[Optional[float]] = []
    for spec in inputs:
        p, w = parse_model_spec(spec)
        input_paths.append(p)
        inline_weights.append(w)

    has_any_inline = any(w is not None for w in inline_weights)
    if has_any_inline and weights is not None:
        raise ValueError("Specify weights either inline (`path:weight`) OR via `weights`, not both.")
    if has_any_inline and not all(w is not None for w in inline_weights):
        raise ValueError("When using inline `path:weight` syntax, provide a weight for every input.")

    n_models = len(input_paths)
    if method == "slerp" and n_models != 2:
        raise ValueError(
            f"SLERP requires exactly 2 input models (got {n_models}). "
            "Use 'linear', 'task_arithmetic', 'ties', 'dare_linear', or 'dare_ties' for 3+ models."
        )
    if method in ("linear", "slerp") and n_models < 2:
        raise ValueError(f"Method '{method}' requires at least 2 input .lychee models.")
    if method in DELTA_METHODS and base is None:
        raise ValueError(f"Method '{method}' requires a `--base` .lychee model.")
    if method in ("ties", "dare_linear", "dare_ties") and not (0.0 < density <= 1.0):
        raise ValueError(f"`density` must be in (0, 1], got {density}.")

    # Resolve weights
    if method == "slerp" and t is not None:
        if weights is not None or has_any_inline:
            raise ValueError("Specify either `t` OR `weights` for SLERP, not both.")
        if not (0.0 <= t <= 1.0):
            raise ValueError(f"SLERP `t` must be in [0, 1], got {t}.")
        raw_weights = [1.0 - float(t), float(t)]
    elif has_any_inline:
        raw_weights = [float(w) for w in inline_weights if w is not None]
    elif weights is not None:
        if len(weights) != n_models:
            raise ValueError(
                f"Number of weights ({len(weights)}) must match number of inputs ({n_models})."
            )
        raw_weights = [float(w) for w in weights]
    else:
        raw_weights = [1.0] * n_models

    if any(not math.isfinite(w) for w in raw_weights):
        raise ValueError(f"All weights must be finite numbers, got {raw_weights}.")

    # Compute effective weights
    if method == "slerp":
        if any(w < 0.0 for w in raw_weights) or sum(raw_weights) <= 0.0:
            raise ValueError(f"SLERP weights must be non-negative with positive sum, got {raw_weights}.")
        w_sum = sum(raw_weights)
        eff_weights = [w / w_sum for w in raw_weights]
        slerp_t = eff_weights[1]
    elif method in ("ties", "dare_ties"):
        # TIES normalizes per-parameter by agreeing weights inside _merge_ties
        eff_weights = list(raw_weights)
        slerp_t = 0.5
    else:
        if normalize:
            w_sum = sum(raw_weights)
            if abs(w_sum) < 1e-12:
                raise ValueError(
                    "Sum of weights is 0; pass `--no-normalize` if you intend a zero-sum blend."
                )
            eff_weights = [w / w_sum for w in raw_weights]
        else:
            eff_weights = list(raw_weights)
        slerp_t = 0.5

    # Validate files exist and output does not collide with an open memory-mapped input
    out_path = Path(output_path)
    out_resolved = out_path.resolve()
    base_path = Path(base) if base is not None else None

    for p in input_paths:
        if not p.exists():
            raise FileNotFoundError(f"Input .lychee file not found: {p}")
        if p.resolve() == out_resolved:
            raise ValueError(f"Output path cannot overwrite an input file in-place: {out_path}")
    if base_path is not None:
        if not base_path.exists():
            raise FileNotFoundError(f"Base .lychee file not found: {base_path}")
        if base_path.resolve() == out_resolved:
            raise ValueError(f"Output path cannot overwrite the base model in-place: {out_path}")

    if tokenizer_from is not None and not (0 <= tokenizer_from < n_models):
        raise ValueError(
            f"`tokenizer_from` index {tokenizer_from} is out of range for {n_models} inputs."
        )

    with contextlib.ExitStack() as stack:
        readers: List[LycheeReader] = [stack.enter_context(LycheeReader(p)) for p in input_paths]
        base_reader: Optional[LycheeReader] = (
            stack.enter_context(LycheeReader(base_path)) if base_path is not None else None
        )

        if tokenizer_from is not None:
            ref_reader = readers[tokenizer_from]
        elif base_reader is not None:
            ref_reader = base_reader
        else:
            ref_reader = readers[0]

        tensor_specs, untied_output = _validate_and_collect_tensors(
            readers, base_reader, ref_reader, verbose=verbose
        )

        # Build output metadata and tokenizer
        metadata = copy.deepcopy(ref_reader.metadata)
        metadata.pop("lychee", None)  # Recomputed fresh by LycheeWriter.write()
        canonical_cfg = metadata.setdefault("config", {})
        if untied_output:
            canonical_cfg["tie_word_embeddings"] = False

        arch = str(metadata.get("architecture", "unknown"))
        num_layers = int(canonical_cfg.get("num_hidden_layers", 1))

        if model_name:
            out_model_name = model_name
        else:
            src_names = [
                str(r.metadata.get("model_name") or r.path.stem) for r in readers
            ]
            # Deduplicate identical names nicely (e.g. melting two variants of the same model)
            if len(set(src_names)) == 1:
                out_model_name = f"{src_names[0]} (melted-{method})"
            else:
                out_model_name = " + ".join(src_names)

        metadata["model_name"] = out_model_name
        metadata["source_format"] = "lychee_melt"
        metadata["quant_profile"] = force_dtype.name if force_dtype is not None else profile
        metadata["melt"] = {
            "method": method,
            "inputs": [
                {
                    "path": str(p.name),
                    "model_name": str(r.metadata.get("model_name") or p.stem),
                    "weight": round(float(w), 6),
                }
                for p, r, w in zip(input_paths, readers, eff_weights)
            ],
            "base": str(base_path.name) if base_path is not None else None,
            "normalize": bool(normalize),
            "scale": float(scale),
            "density": float(density) if method in ("ties", "dare_linear", "dare_ties") else None,
            "slerp_t": round(float(slerp_t), 6) if method == "slerp" else None,
            "seed": int(seed) if method in ("dare_linear", "dare_ties") else None,
        }

        tokenizer_data = copy.deepcopy(ref_reader.tokenizer_data)

        if verbose:
            print(f"[lychee] Melting {n_models} models -> {out_path}")
            print(
                f"         Method={method} | Arch={arch} | Layers={num_layers} "
                f"| Hidden={canonical_cfg.get('hidden_size')} | Profile={metadata['quant_profile']}"
            )
            if base_path is not None:
                print(f"         Base: {base_path}")
            for p, w in zip(input_paths, eff_weights):
                print(f"         Input: {p} (weight={w:.4f})")

        writer = LycheeWriter(out_path, metadata=metadata, tokenizer=tokenizer_data)
        raw_fp16_bytes = 0
        total_tensors = len(tensor_specs)

        for idx, (name, shape) in enumerate(tensor_specs, start=1):
            def _load(i: int, _name: str = name) -> np.ndarray:
                return _dequantize_from_reader(readers[i], _name)

            if method == "linear":
                merged = _merge_linear(_load, n_models, eff_weights, shape)
            elif method == "slerp":
                w0 = _load(0)
                w1 = _load(1)
                merged = _merge_slerp(w0, w1, slerp_t)
                del w0, w1
            elif method == "task_arithmetic":
                assert base_reader is not None
                base_arr = _dequantize_from_reader(base_reader, name)
                merged = _merge_task_arithmetic(
                    base_arr, _load, n_models, eff_weights, scale=scale
                )
                del base_arr
            elif method == "dare_linear":
                assert base_reader is not None
                base_arr = _dequantize_from_reader(base_reader, name)
                merged = _merge_task_arithmetic(
                    base_arr,
                    _load,
                    n_models,
                    eff_weights,
                    scale=scale,
                    dare=True,
                    density=density,
                    rng_factory=lambda i, _n=name: _make_tensor_rng(seed, _n, i),
                )
                del base_arr
            elif method in ("ties", "dare_ties"):
                assert base_reader is not None
                base_arr = _dequantize_from_reader(base_reader, name)
                merged = _merge_ties(
                    base_arr,
                    _load,
                    n_models,
                    eff_weights,
                    density=density,
                    scale=scale,
                    normalize=normalize,
                    dare=(method == "dare_ties"),
                    rng_factory=(
                        (lambda i, _n=name: _make_tensor_rng(seed, _n, i))
                        if method == "dare_ties"
                        else None
                    ),
                )
                del base_arr
            else:
                raise ValueError(f"Unsupported method: {method}")

            qtype = _select_output_quant_type(
                name=name,
                shape=shape,
                num_layers=num_layers,
                readers=readers,
                base_reader=base_reader,
                profile=profile,
                force_dtype=force_dtype,
            )
            payload = quantize_tensor(merged, qtype)
            writer.add_tensor(name, qtype, shape, payload)
            raw_fp16_bytes += int(merged.size) * 2
            del merged

            if verbose and (idx == total_tensors or idx % 50 == 0):
                print(f"         Melted {idx}/{total_tensors} tensors...", flush=True)

        summary = writer.write()

    elapsed = time.perf_counter() - t0
    summary["elapsed_sec"] = round(elapsed, 3)
    summary["fp16_equivalent_bytes"] = raw_fp16_bytes
    summary["method"] = method
    summary["weights"] = eff_weights

    if verbose:
        mb = summary["file_size_bytes"] / (1024 * 1024)
        fp16_mb = raw_fp16_bytes / (1024 * 1024)
        print(
            f"[lychee] Wrote {out_path} ({mb:.2f} MB vs {fp16_mb:.2f} MB FP16) | "
            f"{summary['avg_bits_per_weight']:.2f} bpw | "
            f"{summary['compression_vs_fp16']:.2f}x smaller than FP16 | {elapsed:.2f}s"
        )
        print(f"         Quantization mix (params): {summary['quant_param_counts']}")

    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Melt (merge) multiple .lychee model files into one by combining their weights."
        )
    )
    parser.add_argument(
        "models",
        nargs="*",
        help="Input .lychee model paths (optionally with inline weights, e.g. a.lychee:0.7)",
    )
    parser.add_argument(
        "-i",
        "--input",
        "--inputs",
        dest="inputs",
        action="extend",
        nargs="+",
        default=[],
        help="Input .lychee model paths (can be repeated or space-separated, optionally path:weight)",
    )
    parser.add_argument("-o", "--output", required=True, help="Output .lychee file path")
    parser.add_argument(
        "-w",
        "--weights",
        type=float,
        nargs="+",
        default=None,
        help="Blending weights for each input model (default: equal weights)",
    )
    parser.add_argument(
        "-m",
        "--method",
        default="linear",
        choices=list(MERGE_METHODS),
        help="Weight merging algorithm (default: linear)",
    )
    parser.add_argument(
        "-b",
        "--base",
        default=None,
        help="Base .lychee model (required for task_arithmetic, ties, dare_linear, dare_ties)",
    )
    parser.add_argument(
        "-t",
        "--t",
        dest="slerp_t",
        type=float,
        default=None,
        help="SLERP interpolation factor t in [0, 1] (0 = first model, 1 = second model)",
    )
    parser.add_argument(
        "-d",
        "--density",
        type=float,
        default=0.5,
        help="Fraction of task-vector weights to retain in (0, 1] for ties/dare_* (default: 0.5)",
    )
    parser.add_argument(
        "-s",
        "--scale",
        type=float,
        default=1.0,
        help="Global scaling multiplier for merged task vectors in delta methods (default: 1.0)",
    )
    parser.add_argument(
        "--no-normalize",
        action="store_true",
        help="Do not normalize weights to sum to 1 (or agreeing weights in TIES)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for DARE methods (default: 42)",
    )
    parser.add_argument(
        "-p",
        "--profile",
        default="preserve",
        choices=["preserve", *PROFILES.keys()],
        help="Output quantization profile (default: preserve highest input precision per tensor)",
    )
    parser.add_argument(
        "-q",
        "--quant",
        default=None,
        choices=[q.name for q in QuantType],
        help="Force a specific quant type for all 2D+ weight tensors (overrides profile)",
    )
    parser.add_argument(
        "--name",
        default=None,
        help="Custom model_name to store in output .lychee metadata",
    )
    parser.add_argument(
        "--tokenizer-from",
        type=int,
        default=None,
        help="0-based input model index to copy tokenizer/metadata from (default: base if given, else 0)",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress progress output")

    args = parser.parse_args()
    all_inputs = list(args.inputs) + list(args.models)
    if not all_inputs:
        parser.error("Provide at least two input .lychee files (positionally or via -i/--inputs).")

    melt_lychee(
        inputs=all_inputs,
        output_path=args.output,
        weights=args.weights,
        method=args.method,
        base=args.base,
        profile=args.profile,
        force_quant=args.quant,
        density=args.density,
        scale=args.scale,
        normalize=not args.no_normalize,
        t=args.slerp_t,
        seed=args.seed,
        model_name=args.name,
        tokenizer_from=args.tokenizer_from,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()
