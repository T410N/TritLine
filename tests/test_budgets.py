"""Hardware budget assertions: L3 resident state and per-token active DRAM reads."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from minicore.config import MiniCoreConfig, compute_budget, format_budget_report
from minicore.model import CPUNativeLM

ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = ROOT / "configs"


def test_minicore_v01_l3_and_dram_budgets() -> None:
    """Assert MiniCore-v0.1 stays strictly within L3 (<= 4.5 MB) and DRAM (<= 10.0 MB) budgets."""
    cfg = MiniCoreConfig()
    report = compute_budget(cfg)

    # Exact L3 state check (9 GLA * 12 * 64 * 64 * 2 B = 0.84375 MiB + 3 GQA * 2 * 4 * 2048 * 64 * 1 B = 3.0 MiB)
    assert report.n_gla_layers == 9
    assert report.n_gqa_layers == 3
    assert report.gla_state_bytes == 9 * 12 * 64 * 64 * 2
    assert report.kv_cache_bytes == 3 * 2 * 4 * 2048 * 64 * 1
    assert report.l3_state_mb <= 4.5, f"L3 state exceeded 4.5 MB: {report.l3_state_mb:.3f} MiB"
    assert report.l3_state_with_scales_mb <= 4.5, (
        f"L3 state (with INT8 KV scales) exceeded 4.5 MB: {report.l3_state_with_scales_mb:.3f} MiB"
    )

    # Exact per-token active core DRAM read check (5-trit packed ternary + INT8 routers + FP16 aux + FP32 scales)
    assert report.active_core_dram_mb <= 10.0, (
        f"Active core DRAM read/tok exceeded 10.0 MB: {report.active_core_dram_mb:.3f} MiB"
    )
    # Also verify under decimal MB (1e6 bytes)
    assert report.active_core_dram_bytes <= 10_000_000, (
        f"Active core DRAM bytes/tok exceeded 10 MB decimal: {report.active_core_dram_bytes:,} B"
    )

    # Verify parameter counts align with DESIGN_SPEC (~216.2M total, ~45.5M active core)
    assert 215_000_000 <= report.total_params <= 218_000_000
    assert 45_000_000 <= report.active_core_params <= 46_000_000

    # Verify analytical total_params matches an actual PyTorch CPUNativeLM on meta device to the exact param!
    with torch.device("meta"):
        meta_model = CPUNativeLM(cfg)
    actual_params = sum(p.numel() for p in meta_model.parameters())
    assert actual_params == report.total_params, (
        f"Budget param count ({report.total_params}) != actual model params ({actual_params})"
    )

    text = format_budget_report(report)
    assert "L3 Resident State" in text and "Active Core DRAM/tok" in text


def test_ablation_yaml_configs_budgets() -> None:
    """Validate all 4 ablation YAML configs once present and compare hardware footprints."""
    yaml_files = [
        "baseline_fp_dense.yaml",
        "minicore_v01.yaml",
        "minicore_v01_topk4.yaml",
        "minicore_v01_pure_gla.yaml",
    ]
    missing = [f for f in yaml_files if not (CONFIGS_DIR / f).exists()]
    if missing:
        pytest.skip(f"Ablation YAML configs not created yet: {missing}")

    r_base = compute_budget(MiniCoreConfig.from_yaml(CONFIGS_DIR / "baseline_fp_dense.yaml"))
    r_v01 = compute_budget(MiniCoreConfig.from_yaml(CONFIGS_DIR / "minicore_v01.yaml"))
    r_topk4 = compute_budget(MiniCoreConfig.from_yaml(CONFIGS_DIR / "minicore_v01_topk4.yaml"))
    r_gla = compute_budget(MiniCoreConfig.from_yaml(CONFIGS_DIR / "minicore_v01_pure_gla.yaml"))

    # MiniCore-v0.1 strict budgets
    assert r_v01.l3_state_mb <= 4.5
    assert r_v01.active_core_dram_mb <= 10.0

    # Top-4 has strictly lower active DRAM reads than Top-8
    assert r_topk4.l3_state_mb == r_v01.l3_state_mb
    assert r_topk4.active_core_dram_bytes < r_v01.active_core_dram_bytes
    assert r_topk4.active_core_dram_mb < 8.0

    # Pure GLA (12:0) eliminates KV cache entirely
    assert r_gla.n_gla_layers == 12 and r_gla.n_gqa_layers == 0
    assert r_gla.kv_cache_bytes == 0
    assert r_gla.l3_state_mb < 1.5

    # Baseline FP Dense matches active core params closely (~45M) but uses ~9x more DRAM bandwidth
    assert abs(r_base.active_core_params - r_v01.active_core_params) / r_v01.active_core_params < 0.03
    assert r_base.active_core_dram_bytes > 8 * r_v01.active_core_dram_bytes


def test_hardware_alignment_invariant_enforcement() -> None:
    """Non-64B-aligned dimensions must be rejected when enforce_hardware_alignment=True."""
    with pytest.raises(ValueError, match="multiple of 64"):
        MiniCoreConfig(d_model=770, n_heads=10, n_kv_heads=2, enforce_hardware_alignment=True)
    with pytest.raises(ValueError, match="multiple of 64"):
        MiniCoreConfig(block_size=100, enforce_hardware_alignment=True)
