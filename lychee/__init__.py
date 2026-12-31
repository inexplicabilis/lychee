"""
Lychee (.lychee) — Ultra-compact, intelligence-preserving AI model format & runtime.
Supports Dense LLMs, Mixture-of-Experts (MoE), Mamba/SSM, Hybrid, and RWKV architectures.
"""

from .format import (
    LYCHEE_MAGIC,
    LYCHEE_VERSION,
    QuantType,
    TensorInfo,
    LycheeWriter,
    LycheeReader,
    inspect_lychee,
)
from .quant import (
    quantize_tensor,
    dequantize_tensor,
    dequantize_row,
    choose_quant_type,
    PROFILES,
)
from .runtime import LycheeModel, ChatSession

__version__ = "0.1.0"
__all__ = [
    "LYCHEE_MAGIC",
    "LYCHEE_VERSION",
    "QuantType",
    "TensorInfo",
    "LycheeWriter",
    "LycheeReader",
    "inspect_lychee",
    "quantize_tensor",
    "dequantize_tensor",
    "dequantize_row",
    "choose_quant_type",
    "PROFILES",
    "LycheeModel",
    "ChatSession",
]
