"""Configuration dataclass, YAML loader, and 3-Tier L3/DRAM/PKM/2-Stage LM Head budget calculator."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

BYTES_PER_KIB = 1024
BYTES_PER_MIB = 1024 * 1024
LOG2_3 = math.log2(3.0)


@dataclass
class MiniCoreConfig:
    """Architecture configuration for MiniCore v0.1, v0.2, and TritLine v0.3 (EXAONE-4.0 base)."""

    model_name: str = "minicore-v0.1"
    vocab_size: int = 50304
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 12
    n_kv_heads: int = 4
    gla_n_heads: int | None = None
    gla_head_dim: int | None = None
    gqa_head_dim: int | None = None
    window_size: int = 2048
    max_seq_len: int = 2048
    rope_theta: float = 10000.0
    rope_scaling: dict[str, Any] | None = None
    layer_pattern: list[str] = field(default_factory=lambda: ["gla", "gla", "gla", "gqa"])

    # Normalization alignment (v0.1/v0.2: "pre_ln"; v0.3 EXAONE 4.0: "qk_reorder_ln" + qk_norm)
    norm_placement: str = "pre_ln"
    qk_norm: bool = False
    gqa_sub_ln: bool | None = None  # None -> True for pre_ln (v0.1/v0.2), False for qk_reorder_ln (EXAONE-4.0)

    # Tier 1 Sparse Micro-Block FFN (or Dense FFN for control baseline)
    n_blocks: int = 64
    block_size: int = 128
    top_k: int = 8
    dense_ffn: bool = False
    dense_d_ff: int = 1024
    ffn_dispatch: str = "loop"  # "loop" (reference) | "vectorized" (GPU batched bmm)

    # Tier 0 L3-Resident Shared Spine (v0.2/v0.3: d_shared=256, 1.58-bit Ternary @ 2.0 bpw)
    d_shared: int = 0

    # Load Balancing (v0.1: "aux" Switch loss; v0.2/v0.3: "bias" Loss-Free Dynamic Bias)
    load_balance_mode: str = "aux"
    router_bias_gamma: float = 1e-3
    router_bias_clamp: float = 5.0

    # Quantization & gradual QAT annealing (`bitlinear_alpha`: 0.0=FP -> 1.0=1.58-bit)
    use_bitlinear: bool = True
    bitlinear_alpha: float = 1.0
    aux_loss_coef: float = 0.01
    norm_eps: float = 1e-6
    gla_decay_bias_init: float = 2.5

    # v0.2/v0.3 Extension Hooks & Tier 2 RAM-Resident Product Key Memory (PKM)
    gla_state_update: str = "gla"
    use_pkm: bool = False
    enable_pkm: bool = False  # Backward-compatible alias for use_pkm
    pkm_layer_idx: int | None = None
    pkm_n_keys: int = 256
    pkm_heads: int = 4
    pkm_key_dim: int = 128
    pkm_sub_topk: int = 32
    pkm_top_k: int = 32
    pkm_lr_mult: float = 5.0
    pkm_init_mode: str = "zero_gate"  # "zero_gate" (v0.2) | "zero_values" (v0.3 awakening fix)

    # v0.3 2-Stage Hierarchical lm_head (0 = disabled standard lm_head)
    hot_vocab_size: int = 0
    hot_conf_threshold: float = 0.85
    expected_hot_hit_rate: float = 0.85

    # Training memory optimization (RTX 3090)
    gradient_checkpointing: bool = False

    # Embedding & hardware alignment / budget modeling
    tie_embeddings: bool = True
    enforce_hardware_alignment: bool = True
    gla_state_bytes: int = 2  # FP16 recurrent state
    kv_cache_bytes: int = 1  # INT8 sliding-window KV cache
    packing_mode: str = "5trit"

    def __post_init__(self) -> None:
        if self.enable_pkm or self.use_pkm:
            self.use_pkm = True
            self.enable_pkm = True

        if self.norm_placement not in {"pre_ln", "qk_reorder_ln"}:
            raise ValueError(
                f"norm_placement must be 'pre_ln' or 'qk_reorder_ln', got {self.norm_placement!r}."
            )
        if self.norm_placement == "qk_reorder_ln":
            self.qk_norm = True

        if self.rope_scaling is not None:
            if not isinstance(self.rope_scaling, dict):
                raise ValueError(f"rope_scaling must be a dict or None, got {type(self.rope_scaling).__name__}.")
            rtype = self.rope_scaling.get("rope_type", self.rope_scaling.get("type", "default"))
            if rtype == "llama3":
                req = ("factor", "low_freq_factor", "high_freq_factor", "original_max_position_embeddings")
                missing = [k for k in req if k not in self.rope_scaling]
                if missing:
                    raise ValueError(f"llama3 rope_scaling missing required keys: {missing}")
            elif rtype != "default":
                raise ValueError(f"Unsupported rope_scaling rope_type: {rtype!r}")

        if self.ffn_dispatch not in {"loop", "vectorized"}:
            raise ValueError(f"ffn_dispatch must be 'loop' or 'vectorized', got {self.ffn_dispatch!r}.")
        if self.pkm_init_mode not in {"zero_gate", "zero_values"}:
            raise ValueError(
                f"pkm_init_mode must be 'zero_gate' or 'zero_values', got {self.pkm_init_mode!r}."
            )
        if not (0.0 <= self.bitlinear_alpha <= 1.0):
            raise ValueError(f"bitlinear_alpha must be in [0, 1], got {self.bitlinear_alpha}.")
        if self.hot_vocab_size < 0 or self.hot_vocab_size > self.vocab_size:
            raise ValueError(
                f"hot_vocab_size ({self.hot_vocab_size}) must be in [0, vocab_size={self.vocab_size}]."
            )

        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})."
            )
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})."
            )
        if self.resolved_gqa_n_heads * self.resolved_gqa_head_dim != self.d_model:
            raise ValueError(
                f"GQA heads * gqa_head_dim ({self.resolved_gqa_n_heads} * {self.resolved_gqa_head_dim}) "
                f"must equal d_model ({self.d_model})."
            )
        if self.resolved_gla_n_heads * self.resolved_gla_head_dim != self.d_model:
            raise ValueError(
                f"GLA gla_n_heads * gla_head_dim ({self.resolved_gla_n_heads} * {self.resolved_gla_head_dim}) "
                f"must equal d_model ({self.d_model})."
            )
        if not self.layer_pattern:
            raise ValueError("layer_pattern cannot be empty.")
        invalid_layers = set(self.layer_pattern) - {"gla", "gqa"}
        if invalid_layers:
            raise ValueError(f"Unsupported layer types in layer_pattern: {invalid_layers}")
        if not self.dense_ffn:
            if self.top_k < 1 or self.top_k > self.n_blocks:
                raise ValueError(
                    f"top_k ({self.top_k}) must be in [1, n_blocks={self.n_blocks}]."
                )
        if self.d_shared < 0:
            raise ValueError(f"d_shared must be >= 0, got {self.d_shared}.")
        if self.load_balance_mode not in {"aux", "bias"}:
            raise ValueError(
                f"load_balance_mode must be 'aux' or 'bias', got {self.load_balance_mode!r}."
            )
        if self.gla_state_update not in {"gla", "deltanet"}:
            raise ValueError(f"Unsupported gla_state_update: {self.gla_state_update}")
        if self.packing_mode not in {"5trit", "4trit"}:
            raise ValueError(f"Unsupported packing_mode: {self.packing_mode}")

        if self.use_pkm:
            if self.pkm_key_dim % 2 != 0:
                raise ValueError(f"pkm_key_dim ({self.pkm_key_dim}) must be even.")
            if not (1 <= self.pkm_sub_topk <= self.pkm_n_keys):
                raise ValueError(
                    f"pkm_sub_topk ({self.pkm_sub_topk}) must be in [1, pkm_n_keys={self.pkm_n_keys}]."
                )
            max_candidates = self.pkm_heads * self.pkm_sub_topk * self.pkm_sub_topk
            if not (1 <= self.pkm_top_k <= max_candidates):
                raise ValueError(
                    f"pkm_top_k ({self.pkm_top_k}) must be in [1, {max_candidates}]."
                )
            idx = self.resolved_pkm_layer_idx
            if not (0 <= idx < self.n_layers):
                raise ValueError(
                    f"pkm_layer_idx ({idx}) must be in [0, n_layers={self.n_layers})."
                )

        if self.enforce_hardware_alignment:
            self._validate_hardware_alignment()

    def _validate_hardware_alignment(self) -> None:
        if self.d_model % 64 != 0:
            raise ValueError(
                f"Hardware invariant violated: d_model={self.d_model} must be a multiple of 64."
            )
        if self.resolved_gqa_head_dim % 32 != 0:
            raise ValueError(
                f"Hardware invariant violated: gqa_head_dim={self.resolved_gqa_head_dim} must be a multiple of 32."
            )
        if self.resolved_gla_head_dim % 32 != 0:
            raise ValueError(
                f"Hardware invariant violated: gla_head_dim={self.resolved_gla_head_dim} must be a multiple of 32."
            )
        if (self.n_kv_heads * self.resolved_gqa_head_dim) % 64 != 0:
            raise ValueError(
                "Hardware invariant violated: n_kv_heads * gqa_head_dim "
                f"({self.n_kv_heads * self.resolved_gqa_head_dim}) must be a multiple of 64."
            )
        if self.dense_ffn:
            if self.dense_d_ff % 64 != 0:
                raise ValueError(
                    f"Hardware invariant violated: dense_d_ff={self.dense_d_ff} must be a multiple of 64."
                )
        else:
            if self.block_size % 64 != 0:
                raise ValueError(
                    f"Hardware invariant violated: block_size={self.block_size} must be a multiple of 64."
                )
            if self.d_shared > 0 and self.d_shared % 64 != 0:
                raise ValueError(
                    f"Hardware invariant violated: d_shared={self.d_shared} must be a multiple of 64."
                )

    @property
    def effective_qk_norm(self) -> bool:
        return self.qk_norm or (self.norm_placement == "qk_reorder_ln")

    @property
    def effective_gqa_sub_ln(self) -> bool:
        if self.gqa_sub_ln is not None:
            return bool(self.gqa_sub_ln)
        return self.norm_placement != "qk_reorder_ln"

    @property
    def resolved_gqa_n_heads(self) -> int:
        return self.n_heads

    @property
    def resolved_gqa_head_dim(self) -> int:
        return self.gqa_head_dim if self.gqa_head_dim is not None else (self.d_model // self.n_heads)

    @property
    def resolved_gla_n_heads(self) -> int:
        if self.gla_n_heads is not None:
            return self.gla_n_heads
        if self.gla_head_dim is not None:
            return self.d_model // self.gla_head_dim
        return self.n_heads

    @property
    def resolved_gla_head_dim(self) -> int:
        if self.gla_head_dim is not None:
            return self.gla_head_dim
        return self.d_model // self.resolved_gla_n_heads

    @property
    def head_dim(self) -> int:
        return self.resolved_gqa_head_dim

    @property
    def d_ff(self) -> int:
        if self.dense_ffn:
            return self.dense_d_ff
        return self.d_shared + self.n_blocks * self.block_size

    @property
    def active_d_ff(self) -> int:
        if self.dense_ffn:
            return self.dense_d_ff
        return self.d_shared + self.top_k * self.block_size

    @property
    def resolved_pkm_layer_idx(self) -> int:
        return self.n_layers // 2 if self.pkm_layer_idx is None else self.pkm_layer_idx

    def resolved_layer_types(self) -> list[str]:
        return [
            self.layer_pattern[i % len(self.layer_pattern)]
            for i in range(self.n_layers)
        ]

    def layer_counts(self) -> tuple[int, int]:
        types = self.resolved_layer_types()
        return types.count("gla"), types.count("gqa")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MiniCoreConfig:
        normalized = dict(data)
        if "ffn_top_k" in normalized and "top_k" not in normalized:
            normalized["top_k"] = normalized.pop("ffn_top_k")
        if "n_ffn_blocks" in normalized and "n_blocks" not in normalized:
            normalized["n_blocks"] = normalized.pop("n_ffn_blocks")
        if "ffn_block_size" in normalized and "block_size" not in normalized:
            normalized["block_size"] = normalized.pop("ffn_block_size")
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in normalized.items() if k in valid_fields}
        return cls(**filtered)

    @classmethod
    def from_yaml(cls, path: str | Path) -> MiniCoreConfig:
        raw = load_yaml_config(path)
        model_section = raw.get("model", raw)
        return cls.from_dict(model_section)


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(data).__name__}")
    return data


@dataclass(frozen=True)
class MemoryBudgetReport:
    """Analytical 3-Tier + 2-Stage LM Head hardware footprint report."""

    model_name: str
    n_gla_layers: int
    n_gqa_layers: int

    # Parameter counts
    embedding_params: int
    lm_head_params: int
    mixer_params: int
    ffn_total_params: int
    ffn_active_params: int
    tier0_spine_params: int
    router_params: int
    norm_params: int
    pkm_total_params: int
    pkm_active_params: int
    total_params: int
    active_core_params: int

    # Tier 0: L3 Resident State + Shared Spine
    gla_state_bytes: int
    kv_cache_bytes: int
    kv_scale_bytes: int
    l3_state_bytes: int
    l3_state_with_scales_bytes: int
    tier0_spine_bytes: int
    tier0_spine_scale_bytes: int
    l3_total_bytes: int
    l3_total_with_scales_bytes: int

    # Tier 1: Per-token active DRAM streaming reads (excl. L3 Spine & Tier 2 PKM)
    use_bitlinear: bool
    packing_mode: str
    active_ternary_weights: int
    active_ternary_packed_bytes: int
    active_ternary_theoretical_bytes: int
    active_router_bytes: int
    active_aux_fp16_bytes: int
    active_scale_bytes: int
    active_core_dram_bytes: int
    active_core_dram_theoretical_bytes: int

    # Tier 2: RAM-Resident PKM
    use_pkm: bool
    pkm_n_slots: int
    tier2_pkm_ram_bytes: int
    tier2_pkm_scale_bytes: int
    tier2_pkm_meta_fp16_bytes: int
    tier2_pkm_read_bytes_per_tok: int

    # 2-Stage INT8 lm_head DRAM read modeling
    hot_vocab_size: int = 0
    expected_hot_hit_rate: float = 0.85
    lm_head_full_int8_bytes: int = 0
    lm_head_hot_int8_bytes: int = 0
    lm_head_expected_int8_bytes: int = 0

    @property
    def gla_state_mb(self) -> float:
        return self.gla_state_bytes / BYTES_PER_MIB

    @property
    def kv_cache_mb(self) -> float:
        return self.kv_cache_bytes / BYTES_PER_MIB

    @property
    def kv_scale_mb(self) -> float:
        return self.kv_scale_bytes / BYTES_PER_MIB

    @property
    def l3_state_mb(self) -> float:
        return self.l3_state_bytes / BYTES_PER_MIB

    @property
    def l3_state_with_scales_mb(self) -> float:
        return self.l3_state_with_scales_bytes / BYTES_PER_MIB

    @property
    def tier0_spine_mb(self) -> float:
        return self.tier0_spine_bytes / BYTES_PER_MIB

    @property
    def l3_total_mb(self) -> float:
        return self.l3_total_bytes / BYTES_PER_MIB

    @property
    def l3_total_with_scales_mb(self) -> float:
        return self.l3_total_with_scales_bytes / BYTES_PER_MIB

    @property
    def active_ternary_packed_mb(self) -> float:
        return self.active_ternary_packed_bytes / BYTES_PER_MIB

    @property
    def active_core_dram_mb(self) -> float:
        return self.active_core_dram_bytes / BYTES_PER_MIB

    @property
    def tier1_dram_mb(self) -> float:
        return self.active_core_dram_bytes / BYTES_PER_MIB

    @property
    def active_core_dram_theoretical_mb(self) -> float:
        return self.active_core_dram_theoretical_bytes / BYTES_PER_MIB

    @property
    def tier2_pkm_ram_mb(self) -> float:
        return self.tier2_pkm_ram_bytes / BYTES_PER_MIB

    @property
    def tier2_pkm_read_kib(self) -> float:
        return self.tier2_pkm_read_bytes_per_tok / BYTES_PER_KIB

    @property
    def tier2_pkm_read_mb(self) -> float:
        return self.tier2_pkm_read_bytes_per_tok / BYTES_PER_MIB

    @property
    def lm_head_full_int8_mb(self) -> float:
        return self.lm_head_full_int8_bytes / BYTES_PER_MIB

    @property
    def lm_head_hot_int8_mb(self) -> float:
        return self.lm_head_hot_int8_bytes / BYTES_PER_MIB

    @property
    def lm_head_expected_int8_mb(self) -> float:
        return self.lm_head_expected_int8_bytes / BYTES_PER_MIB


def _packed_bytes_for_weights(num_weights: int, packing_mode: str) -> int:
    if num_weights <= 0:
        return 0
    if packing_mode == "5trit":
        return math.ceil(num_weights / 5)
    if packing_mode == "4trit":
        return math.ceil(num_weights / 4)
    raise ValueError(f"Unknown packing_mode: {packing_mode}")


def compute_budget(cfg: MiniCoreConfig) -> MemoryBudgetReport:
    """Compute exact 3-Tier + 2-Stage LM Head hardware footprint from config."""
    n_gla, n_gqa = cfg.layer_counts()
    d = cfg.d_model
    h_gla = cfg.resolved_gla_n_heads
    hd_gla = cfg.resolved_gla_head_dim
    hd_gqa = cfg.resolved_gqa_head_dim
    kv_dim = cfg.n_kv_heads * hd_gqa

    embedding_params = cfg.vocab_size * d
    lm_head_params = 0 if cfg.tie_embeddings else cfg.vocab_size * d

    gla_bitlinear_per_layer = 4 * d * d
    gla_decay_per_layer = d * h_gla + h_gla
    gla_params = n_gla * (gla_bitlinear_per_layer + gla_decay_per_layer)

    gqa_bitlinear_per_layer = 2 * d * d + 2 * d * kv_dim
    gqa_params = n_gqa * gqa_bitlinear_per_layer
    mixer_params = gla_params + gqa_params

    if cfg.dense_ffn:
        tier0_spine_per_layer = 0
        ffn_tier1_weights_per_layer = 2 * d * cfg.dense_d_ff
        ffn_tier1_active_per_layer = ffn_tier1_weights_per_layer
        router_per_layer = 0
    else:
        tier0_spine_per_layer = 2 * d * cfg.d_shared if cfg.d_shared > 0 else 0
        ffn_tier1_weights_per_layer = 2 * cfg.n_blocks * cfg.block_size * d
        ffn_tier1_active_per_layer = 2 * cfg.top_k * cfg.block_size * d
        router_per_layer = d * cfg.n_blocks

    tier0_spine_params = cfg.n_layers * tier0_spine_per_layer
    router_params = cfg.n_layers * router_per_layer
    ffn_total_params = cfg.n_layers * (ffn_tier1_weights_per_layer + tier0_spine_per_layer + router_per_layer)
    ffn_active_params = cfg.n_layers * (ffn_tier1_active_per_layer + tier0_spine_per_layer + router_per_layer)

    # Norms: per block (2 residual norms + sub_ln on GLA and optionally GQA) + final norm_f + optional qk_norm
    qk_norm_params = (
        (2 * hd_gla * n_gla + 2 * hd_gqa * n_gqa) if cfg.effective_qk_norm else 0
    )
    n_sub_ln_layers = cfg.n_layers if cfg.effective_gqa_sub_ln else n_gla
    norm_params = (2 * cfg.n_layers + n_sub_ln_layers + 1) * d + qk_norm_params

    if cfg.use_pkm:
        pkm_n_slots = cfg.pkm_n_keys * cfg.pkm_n_keys
        pkm_q_proj_params = d * cfg.pkm_heads * cfg.pkm_key_dim
        pkm_subkey_params = 2 * cfg.pkm_heads * cfg.pkm_n_keys * (cfg.pkm_key_dim // 2)
        pkm_scalar_params = cfg.pkm_heads + 1
        pkm_value_params = pkm_n_slots * d
        pkm_total_params = pkm_q_proj_params + pkm_subkey_params + pkm_scalar_params + pkm_value_params
        pkm_active_params = pkm_q_proj_params + pkm_subkey_params + pkm_scalar_params + cfg.pkm_top_k * d
        tier2_pkm_ram_bytes = pkm_value_params * 1
        tier2_pkm_scale_bytes = pkm_n_slots * 4
        tier2_pkm_meta_fp16_bytes = (pkm_q_proj_params + pkm_subkey_params + pkm_scalar_params) * 2
        tier2_pkm_read_bytes_per_tok = cfg.pkm_top_k * d * 1
    else:
        pkm_n_slots = 0
        pkm_total_params = 0
        pkm_active_params = 0
        tier2_pkm_ram_bytes = 0
        tier2_pkm_scale_bytes = 0
        tier2_pkm_meta_fp16_bytes = 0
        tier2_pkm_read_bytes_per_tok = 0

    total_params = (
        embedding_params
        + lm_head_params
        + mixer_params
        + ffn_total_params
        + norm_params
        + pkm_total_params
    )
    active_core_params = mixer_params + ffn_active_params + norm_params

    # --- Tier 0: L3 Resident State + Shared Spine ---
    gla_state_bytes = n_gla * h_gla * hd_gla * hd_gla * cfg.gla_state_bytes
    kv_cache_bytes = n_gqa * 2 * cfg.n_kv_heads * cfg.window_size * hd_gqa * cfg.kv_cache_bytes
    kv_scale_bytes = (
        n_gqa * 2 * cfg.n_kv_heads * cfg.window_size * 2
        if cfg.kv_cache_bytes == 1
        else 0
    )
    l3_state_bytes = gla_state_bytes + kv_cache_bytes
    l3_state_with_scales_bytes = l3_state_bytes + kv_scale_bytes

    if tier0_spine_params > 0:
        if cfg.use_bitlinear:
            tier0_spine_bytes = _packed_bytes_for_weights(tier0_spine_params, "4trit")
            tier0_spine_scale_bytes = 2 * cfg.n_layers * 4
        else:
            tier0_spine_bytes = tier0_spine_params * 2
            tier0_spine_scale_bytes = 0
    else:
        tier0_spine_bytes = 0
        tier0_spine_scale_bytes = 0

    l3_total_bytes = l3_state_bytes + tier0_spine_bytes
    l3_total_with_scales_bytes = l3_state_with_scales_bytes + tier0_spine_bytes + tier0_spine_scale_bytes

    # --- Tier 1: Per-Token Active DRAM Streaming Read ---
    tier1_active_linear_weights = (
        n_gla * gla_bitlinear_per_layer
        + n_gqa * gqa_bitlinear_per_layer
        + cfg.n_layers * ffn_tier1_active_per_layer
    )
    decay_total_params = n_gla * gla_decay_per_layer

    if cfg.use_bitlinear:
        active_ternary_weights = tier1_active_linear_weights
        active_ternary_packed_bytes = _packed_bytes_for_weights(
            active_ternary_weights, cfg.packing_mode
        )
        active_ternary_theoretical_bytes = math.ceil(
            active_ternary_weights * LOG2_3 / 8.0
        )
        active_router_bytes = router_params * 1
        active_aux_fp16_bytes = (decay_total_params + norm_params) * 2
        mixer_scales = 4 * cfg.n_layers
        ffn_scales = (
            2 * cfg.n_layers
            if cfg.dense_ffn
            else 2 * cfg.n_layers * cfg.top_k
        )
        active_scale_bytes = (mixer_scales + ffn_scales) * 4

        active_core_dram_bytes = (
            active_ternary_packed_bytes
            + active_router_bytes
            + active_aux_fp16_bytes
            + active_scale_bytes
        )
        active_core_dram_theoretical_bytes = (
            active_ternary_theoretical_bytes
            + active_router_bytes
            + active_aux_fp16_bytes
            + active_scale_bytes
        )
    else:
        active_ternary_weights = 0
        active_ternary_packed_bytes = 0
        active_ternary_theoretical_bytes = 0
        active_router_bytes = router_params * 2
        active_aux_fp16_bytes = (decay_total_params + norm_params) * 2
        active_scale_bytes = 0
        tier1_active_fp_params = active_core_params - tier0_spine_params
        active_core_dram_bytes = tier1_active_fp_params * 2
        active_core_dram_theoretical_bytes = tier1_active_fp_params * 2

    # --- 2-Stage INT8 lm_head Expected Average DRAM Read ---
    lm_head_full_int8_bytes = cfg.vocab_size * d * 1 + cfg.vocab_size * 4
    if cfg.hot_vocab_size > 0:
        hot_v = cfg.hot_vocab_size
        cold_v = cfg.vocab_size - hot_v
        lm_head_hot_int8_bytes = hot_v * d * 1 + hot_v * 4
        cold_int8_bytes = cold_v * d * 1 + cold_v * 4
        lm_head_expected_int8_bytes = int(
            round(lm_head_hot_int8_bytes + (1.0 - cfg.expected_hot_hit_rate) * cold_int8_bytes)
        )
    else:
        lm_head_hot_int8_bytes = lm_head_full_int8_bytes
        lm_head_expected_int8_bytes = lm_head_full_int8_bytes

    return MemoryBudgetReport(
        model_name=cfg.model_name,
        n_gla_layers=n_gla,
        n_gqa_layers=n_gqa,
        embedding_params=embedding_params,
        lm_head_params=lm_head_params,
        mixer_params=mixer_params,
        ffn_total_params=ffn_total_params,
        ffn_active_params=ffn_active_params,
        tier0_spine_params=tier0_spine_params,
        router_params=router_params,
        norm_params=norm_params,
        pkm_total_params=pkm_total_params,
        pkm_active_params=pkm_active_params,
        total_params=total_params,
        active_core_params=active_core_params,
        gla_state_bytes=gla_state_bytes,
        kv_cache_bytes=kv_cache_bytes,
        kv_scale_bytes=kv_scale_bytes,
        l3_state_bytes=l3_state_bytes,
        l3_state_with_scales_bytes=l3_state_with_scales_bytes,
        tier0_spine_bytes=tier0_spine_bytes,
        tier0_spine_scale_bytes=tier0_spine_scale_bytes,
        l3_total_bytes=l3_total_bytes,
        l3_total_with_scales_bytes=l3_total_with_scales_bytes,
        use_bitlinear=cfg.use_bitlinear,
        packing_mode=cfg.packing_mode,
        active_ternary_weights=active_ternary_weights,
        active_ternary_packed_bytes=active_ternary_packed_bytes,
        active_ternary_theoretical_bytes=active_ternary_theoretical_bytes,
        active_router_bytes=active_router_bytes,
        active_aux_fp16_bytes=active_aux_fp16_bytes,
        active_scale_bytes=active_scale_bytes,
        active_core_dram_bytes=active_core_dram_bytes,
        active_core_dram_theoretical_bytes=active_core_dram_theoretical_bytes,
        use_pkm=cfg.use_pkm,
        pkm_n_slots=pkm_n_slots,
        tier2_pkm_ram_bytes=tier2_pkm_ram_bytes,
        tier2_pkm_scale_bytes=tier2_pkm_scale_bytes,
        tier2_pkm_meta_fp16_bytes=tier2_pkm_meta_fp16_bytes,
        tier2_pkm_read_bytes_per_tok=tier2_pkm_read_bytes_per_tok,
        hot_vocab_size=cfg.hot_vocab_size,
        expected_hot_hit_rate=cfg.expected_hot_hit_rate,
        lm_head_full_int8_bytes=lm_head_full_int8_bytes,
        lm_head_hot_int8_bytes=lm_head_hot_int8_bytes,
        lm_head_expected_int8_bytes=lm_head_expected_int8_bytes,
    )


def format_budget_report(target: MiniCoreConfig | MemoryBudgetReport) -> str:
    """Render a human-readable 3-Tier + 2-Stage LM Head hardware budget summary."""
    r = compute_budget(target) if isinstance(target, MiniCoreConfig) else target
    quant_label = f"1.58-bit Ternary (T0:4trit/T1:{r.packing_mode})" if r.use_bitlinear else "FP16 Dense/Control"
    emb_label = (
        f"tied emb: {r.embedding_params / 1e6:.2f} M"
        if r.lm_head_params == 0
        else f"emb: {r.embedding_params / 1e6:.2f} M + untied lm_head: {r.lm_head_params / 1e6:.2f} M"
    )
    lines = [
        f"=== Hardware Budget Report: {r.model_name} ({quant_label}) ===",
        f"  Layers               : {r.n_gla_layers} GLA + {r.n_gqa_layers} SlidingGQA"
        + (f" + PKM ({r.pkm_n_slots:,} slots)" if r.use_pkm else ""),
        f"  Total Params         : {r.total_params / 1e6:7.2f} M ({emb_label}, PKM: {r.pkm_total_params / 1e6:.2f} M)",
        f"  Active Core Params   : {r.active_core_params / 1e6:7.2f} M (mixers: {r.mixer_params / 1e6:.2f} M, active FFN: {r.ffn_active_params / 1e6:.2f} M, T0 spine: {r.tier0_spine_params / 1e6:.2f} M)",
        f"  L3 Resident State    : {r.l3_state_mb:7.3f} MiB (GLA FP16: {r.gla_state_mb:.3f} MiB + KV INT8: {r.kv_cache_mb:.3f} MiB)",
        f"  Tier 0 L3 Total      : {r.l3_total_mb:7.3f} MiB (State: {r.l3_state_mb:.3f} MiB + Spine 2.0bpw: {r.tier0_spine_mb:.3f} MiB; +scales: {r.l3_total_with_scales_mb:.3f} MiB)",
        f"  Active Core DRAM/tok : {r.active_core_dram_mb:7.3f} MiB (Tier 1 packed ternary: {r.active_ternary_packed_mb:.3f} MiB, theoretical 1.58b: {r.active_core_dram_theoretical_mb:.3f} MiB)",
        f"    Tier 1 Breakdown   : ternary={r.active_ternary_packed_bytes:,} B, router={r.active_router_bytes:,} B, aux_fp16={r.active_aux_fp16_bytes:,} B, scales={r.active_scale_bytes:,} B",
        f"  Tier 2 PKM (RAM)     : {r.tier2_pkm_ram_mb:7.3f} MiB INT8 values | random read/tok: {r.tier2_pkm_read_kib:6.2f} KiB ({r.tier2_pkm_read_mb:.4f} MiB)",
    ]
    if r.hot_vocab_size > 0:
        lines.append(
            f"  2-Stage INT8 lm_head : Full={r.lm_head_full_int8_mb:.2f} MiB | "
            f"Hot({r.hot_vocab_size})={r.lm_head_hot_int8_mb:.2f} MiB | "
            f"Expected(@{r.expected_hot_hit_rate * 100:.0f}% hit)={r.lm_head_expected_int8_mb:.2f} MiB/tok"
        )
    else:
        lines.append(f"  INT8 lm_head (Full)  : {r.lm_head_full_int8_mb:7.2f} MiB/tok")
    return "\n".join(lines)
