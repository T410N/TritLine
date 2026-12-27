"""MiniCore / TritLine: CPU-Native LLM Architecture (v0.1, v0.2, v0.3 Prep)."""

from .config import MemoryBudgetReport, MiniCoreConfig, compute_budget, format_budget_report
from .export import (
    ExportVerificationResult,
    export_ternary_checkpoint,
    export_trit_runtime_bundle,
    pack_trits_4,
    pack_trits_5,
    unpack_trits_4,
    unpack_trits_5,
    verify_export_bit_exactness,
)
from .ffn import DenseFFN, FFNStats, SparseMicroBlockFFN
from .lm_head import TwoStageLMHead, TwoStageLMOutput
from .mixers import (
    GatedLinearAttention,
    RotaryEmbedding,
    SlidingWindowGQA,
    SlidingWindowKVState,
)
from .model import CPUNativeLM, HybridBlock, LMOutput, PKMMemoryHook
from .pkm import PKMStats, ProductKeyMemory
from .quant import BitLinear, RMSNorm, int8_act_ste, ternary_quantize, ternary_ste

__all__ = [
    "MiniCoreConfig",
    "MemoryBudgetReport",
    "compute_budget",
    "format_budget_report",
    "RMSNorm",
    "BitLinear",
    "ternary_quantize",
    "ternary_ste",
    "int8_act_ste",
    "RotaryEmbedding",
    "GatedLinearAttention",
    "SlidingWindowGQA",
    "SlidingWindowKVState",
    "SparseMicroBlockFFN",
    "DenseFFN",
    "FFNStats",
    "ProductKeyMemory",
    "PKMStats",
    "TwoStageLMHead",
    "TwoStageLMOutput",
    "HybridBlock",
    "CPUNativeLM",
    "LMOutput",
    "PKMMemoryHook",
    "pack_trits_5",
    "unpack_trits_5",
    "pack_trits_4",
    "unpack_trits_4",
    "export_ternary_checkpoint",
    "export_trit_runtime_bundle",
    "verify_export_bit_exactness",
    "ExportVerificationResult",
]
