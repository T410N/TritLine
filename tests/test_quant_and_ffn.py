"""Tests for STE gradient flow, per-block ternary scale isolation, FFN aux loss, and export."""

from __future__ import annotations

import torch

from minicore.config import MiniCoreConfig
from minicore.export import (
    export_ternary_checkpoint,
    pack_trits_4,
    pack_trits_5,
    unpack_trits_4,
    unpack_trits_5,
    verify_export_bit_exactness,
)
from minicore.ffn import SparseMicroBlockFFN
from minicore.model import CPUNativeLM
from minicore.quant import BitLinear, ternary_ste


def _test_cfg(**overrides) -> MiniCoreConfig:
    defaults = dict(
        model_name="test-quant",
        vocab_size=256,
        d_model=128,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        window_size=32,
        max_seq_len=64,
        layer_pattern=["gla", "gla", "gla", "gqa"],
        n_blocks=8,
        block_size=64,
        top_k=2,
        dense_ffn=False,
        use_bitlinear=True,
        aux_loss_coef=0.01,
        enforce_hardware_alignment=True,
    )
    defaults.update(overrides)
    return MiniCoreConfig(**defaults)


def test_ste_gradient_flow_all_latent_weights_nonzero() -> None:
    """Verify full backward pass has zero NaNs/Infs and non-zero STE gradients on all weights."""
    torch.manual_seed(42)
    cfg = _test_cfg(n_blocks=8, top_k=4)  # High top-k with 128 tokens guarantees all blocks activate
    model = CPUNativeLM(cfg).train()

    input_ids = torch.randint(0, cfg.vocab_size, (4, 32))
    targets = torch.randint(0, cfg.vocab_size, (4, 32))

    out = model(input_ids, targets=targets)
    assert out.loss is not None and torch.isfinite(out.loss)
    out.loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient in {name}"
        grad_norm = param.grad.abs().sum().item()
        assert grad_norm > 0.0, f"Zero gradient in latent weight {name}"

    # Specifically confirm every BitLinear and SparseMicroBlockFFN received STE grads
    bitlinear_count = 0
    sparse_ffn_count = 0
    for mod in model.modules():
        if isinstance(mod, BitLinear):
            bitlinear_count += 1
            assert mod.weight.grad is not None and mod.weight.grad.abs().max().item() > 0.0
        elif isinstance(mod, SparseMicroBlockFFN):
            sparse_ffn_count += 1
            assert mod.w_up.grad is not None and mod.w_up.grad.abs().max().item() > 0.0
            assert mod.w_down.grad is not None and mod.w_down.grad.abs().max().item() > 0.0
            assert mod.router.weight.grad is not None and mod.router.weight.grad.abs().max().item() > 0.0

    assert bitlinear_count > 0 and sparse_ffn_count == cfg.n_layers


def test_per_block_scale_independence() -> None:
    """Hardware invariant: mutating block 0 must NEVER affect scales or trits of blocks 1..E-1."""
    torch.manual_seed(7)
    cfg = _test_cfg(n_blocks=16, block_size=64, top_k=4)
    ffn = SparseMicroBlockFFN(cfg)

    w_up_q_before, s_up_before = ternary_ste(ffn.w_up, scale_dims=(1, 2))
    w_down_q_before, s_down_before = ternary_ste(ffn.w_down, scale_dims=(1, 2))

    assert s_up_before.shape == (cfg.n_blocks, 1, 1)
    assert s_down_before.shape == (cfg.n_blocks, 1, 1)

    with torch.no_grad():
        ffn.w_up[0].mul_(250.0).add_(5.0)
        ffn.w_down[0].mul_(250.0).sub_(5.0)

    w_up_q_after, s_up_after = ternary_ste(ffn.w_up, scale_dims=(1, 2))
    w_down_q_after, s_down_after = ternary_ste(ffn.w_down, scale_dims=(1, 2))

    # Block 0 scale must change sharply
    assert (s_up_after[0] - s_up_before[0]).abs().item() > 1.0
    assert (s_down_after[0] - s_down_before[0]).abs().item() > 1.0

    # Blocks 1..E-1 scales and quantized weights MUST be bit-for-bit unchanged
    assert torch.equal(s_up_before[1:], s_up_after[1:])
    assert torch.equal(w_up_q_before[1:], w_up_q_after[1:])
    assert torch.equal(s_down_before[1:], s_down_after[1:])
    assert torch.equal(w_down_q_before[1:], w_down_q_after[1:])

    # Export helper must preserve [n_blocks] scales and {-1, 0, +1} INT8 trits
    exported = ffn.get_per_block_ternary_weights()
    for key in ("w_up", "w_down"):
        q_int8, scales = exported[key]
        assert q_int8.dtype == torch.int8
        assert scales.dtype == torch.float32
        assert scales.shape == (cfg.n_blocks,)
        assert set(torch.unique(q_int8).tolist()).issubset({-1, 0, 1})


def test_load_balancing_aux_loss_and_router_stats() -> None:
    """Verify Switch aux loss penalizes expert collapse and router stats reflect utilization."""
    torch.manual_seed(99)
    cfg = _test_cfg(n_blocks=16, block_size=64, top_k=2)
    ffn = SparseMicroBlockFFN(cfg)
    x = torch.randn(8, 32, cfg.d_model)

    # 1. Near-uniform routing at random small init
    out_bal, aux_bal, stats_bal = ffn(x)
    assert out_bal.shape == x.shape
    assert 0.8 <= aux_bal.item() <= 1.8
    assert abs(stats_bal.structural_skip_ratio - (1.0 - 2 / 16)) < 1e-6
    assert 0.0 < stats_bal.intra_block_zero_ratio < 1.0
    expected_eff = stats_bal.structural_active_ratio * (1.0 - stats_bal.intra_block_zero_ratio)
    assert abs(stats_bal.effective_active_ffn_ratio - expected_eff) < 1e-6
    assert stats_bal.block_hits is not None
    assert int(stats_bal.block_hits.sum().item()) == 8 * 32 * cfg.top_k
    assert stats_bal.router_entropy_norm > 0.7

    # 2. Simulate severe expert collapse onto blocks 0 and 1
    with torch.no_grad():
        ffn.router.weight.zero_()
        # Positive constant feature bias via input direction matching
        x_const = torch.ones(8, 32, cfg.d_model)
        ffn.router.weight[0].fill_(1.0)
        ffn.router.weight[1].fill_(1.0)

    _, aux_col, stats_col = ffn(x_const)
    # Theoretical collapsed aux loss for E=16, K=2 with prob 0.5 on 2 blocks: 16 * 2 * (0.5 * 0.5) = 8.0
    assert aux_col.item() > 5.0, f"Expected collapsed aux loss > 5.0, got {aux_col.item():.3f}"
    assert stats_col.dead_blocks == 14
    assert stats_col.min_block_hits == 0
    assert stats_col.max_block_hits == 8 * 32
    assert stats_col.router_entropy_norm < 0.3

    # 3. Verify aux_loss backpropagates cleanly to router weights
    ffn.zero_grad()
    _, aux_for_grad, _ = ffn(x)
    aux_for_grad.backward()
    assert ffn.router.weight.grad is not None
    assert ffn.router.weight.grad.abs().sum().item() > 0.0


def test_trit_packing_roundtrip_5trit_and_4trit() -> None:
    torch.manual_seed(123)
    for shape in [(8, 64, 128), (16, 128, 768), (3, 17, 23)]:
        q = torch.randint(-1, 2, shape, dtype=torch.int8)
        p5 = pack_trits_5(q)
        u5 = unpack_trits_5(p5, shape)
        assert p5.dtype == torch.uint8
        assert torch.equal(q, u5)

        p4 = pack_trits_4(q)
        u4 = unpack_trits_4(p4, shape)
        assert p4.dtype == torch.uint8
        assert torch.equal(q, u4)


def test_export_and_bit_exactness_verification(tmp_path) -> None:
    """Export trained weights to packed trits + per-block FP32 scales and verify diff < 1e-5."""
    torch.manual_seed(2025)
    cfg = _test_cfg(n_blocks=8, block_size=64, top_k=2)
    model = CPUNativeLM(cfg).eval()
    input_ids = torch.randint(0, cfg.vocab_size, (2, 16))

    for pack_mode in ("5trit", "4trit"):
        out_file = tmp_path / f"minicore_{pack_mode}.pt"
        payload = export_ternary_checkpoint(model, output_path=out_file, packing=pack_mode)
        assert out_file.exists()
        assert out_file.with_suffix(".manifest.json").exists()

        res = verify_export_bit_exactness(model, payload, input_ids=input_ids, atol=1e-5)
        assert res.passed, f"Export verification failed for {pack_mode}: {res}"
        assert res.max_weight_abs_diff < 1e-6
        assert res.max_logit_abs_diff < 1e-5
        assert abs((res.trit_neg1_ratio + res.trit_zero_ratio + res.trit_pos1_ratio) - 1.0) < 1e-6
