"""Numerical equivalence tests: parallel forward() vs O(1) incremental step()."""

from __future__ import annotations

import pytest
import torch

from minicore.config import MiniCoreConfig
from minicore.mixers import GatedLinearAttention, SlidingWindowGQA
from minicore.model import CPUNativeLM


def _small_cfg(**overrides) -> MiniCoreConfig:
    defaults = dict(
        model_name="test-small",
        vocab_size=256,
        d_model=128,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        window_size=16,
        max_seq_len=128,
        layer_pattern=["gla", "gla", "gla", "gqa"],
        n_blocks=8,
        block_size=64,
        top_k=2,
        dense_ffn=False,
        use_bitlinear=True,
        enforce_hardware_alignment=True,
    )
    defaults.update(overrides)
    return MiniCoreConfig(**defaults)


@pytest.mark.parametrize("use_bitlinear", [False, True])
def test_gla_forward_vs_step_equivalence(use_bitlinear: bool) -> None:
    """Verify GLA parallel forward() vs O(1) recurrent step() max abs error < 1e-4."""
    torch.manual_seed(1234)
    cfg = _small_cfg(use_bitlinear=use_bitlinear)
    gla = GatedLinearAttention(cfg).eval()

    bsz, seq_len = 2, 64
    x = torch.randn(bsz, seq_len, cfg.d_model, dtype=torch.float32)

    with torch.no_grad():
        out_par, state_par = gla(x, return_state=True)

        state = gla.init_state(bsz, x.device, x.dtype)
        step_outs = []
        for t in range(seq_len):
            y_t, state = gla.step(x[:, t : t + 1, :], state)
            step_outs.append(y_t)
        out_seq = torch.cat(step_outs, dim=1)

    max_out_diff = (out_par - out_seq).abs().max().item()
    max_state_diff = (state_par - state).abs().max().item()
    assert max_out_diff < 1e-4, f"GLA forward vs step output diff too large: {max_out_diff:.3e}"
    assert max_state_diff < 1e-4, f"GLA final state diff too large: {max_state_diff:.3e}"


def test_gla_prefill_plus_step_continuation() -> None:
    """Verify GLA parallel prefill + step() continuation matches full parallel forward()."""
    torch.manual_seed(2026)
    cfg_fp = _small_cfg(use_bitlinear=False)
    gla_fp = GatedLinearAttention(cfg_fp).eval()

    bsz, seq_len, split = 2, 48, 20
    x = torch.randn(bsz, seq_len, cfg_fp.d_model, dtype=torch.float32)

    with torch.no_grad():
        out_full, state_full = gla_fp(x, return_state=True)
        out_prefix, state = gla_fp(x[:, :split, :], return_state=True)
        tail_outs = []
        for t in range(split, seq_len):
            y_t, state = gla_fp.step(x[:, t : t + 1, :], state)
            tail_outs.append(y_t)
        out_hybrid = torch.cat([out_prefix, *tail_outs], dim=1)

    max_diff = (out_full - out_hybrid).abs().max().item()
    state_diff = (state_full - state).abs().max().item()
    assert max_diff < 1e-4, f"GLA FP32 prefill+step diff too large: {max_diff:.3e}"
    assert state_diff < 1e-4, f"GLA FP32 state diff too large: {state_diff:.3e}"

    # With BitLinear enabled, verify recurrent state matches < 1e-4 and output agrees
    # outside isolated 1-LSB INT8 round() boundary flips (~1e-7 GEMM ULP crossing k+0.5).
    cfg_bit = _small_cfg(use_bitlinear=True)
    gla_bit = GatedLinearAttention(cfg_bit).eval()
    with torch.no_grad():
        out_full_b, state_full_b = gla_bit(x, return_state=True)
        out_pre_b, state_b = gla_bit(x[:, :split, :], return_state=True)
        tail_b = []
        for t in range(split, seq_len):
            y_t, state_b = gla_bit.step(x[:, t : t + 1, :], state_b)
            tail_b.append(y_t)
        out_hyb_b = torch.cat([out_pre_b, *tail_b], dim=1)

    diff_b = (out_full_b - out_hyb_b).abs()
    assert (state_full_b - state_b).abs().max().item() < 1e-4
    assert diff_b.median().item() < 1e-5
    assert diff_b.mean().item() < 1e-4


def test_gla_long_sequence_no_overflow_and_valid_grad() -> None:
    torch.manual_seed(77)
    cfg = _small_cfg(use_bitlinear=True)
    gla = GatedLinearAttention(cfg).train()
    # Stress extreme negative and positive decay biases across a long sequence
    with torch.no_grad():
        gla.decay_proj.bias[0] = -8.0
        gla.decay_proj.bias[1] = 8.0

    x = torch.randn(1, 512, cfg.d_model, requires_grad=True)
    out, _ = gla(x)
    assert torch.isfinite(out).all(), "GLA forward produced NaN/Inf on long sequence"

    loss = out.pow(2).mean()
    loss.backward()
    assert torch.isfinite(x.grad).all(), "GLA backward produced NaN/Inf in input grad"
    for name, p in gla.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad in {name}"


@pytest.mark.parametrize("use_bitlinear", [False, True])
def test_sliding_window_gqa_forward_vs_step_beyond_window(use_bitlinear: bool) -> None:
    """Verify SlidingWindowGQA forward() vs step() for seq_len > 3 * window_size."""
    torch.manual_seed(5678)
    window_size = 16
    seq_len = 52  # Exceeds 3x window_size to thoroughly test ring-buffer wraparound
    cfg = _small_cfg(window_size=window_size, use_bitlinear=use_bitlinear)
    gqa = SlidingWindowGQA(cfg).eval()

    bsz = 2
    x = torch.randn(bsz, seq_len, cfg.d_model, dtype=torch.float32)

    with torch.no_grad():
        out_par, state_par = gqa(x, return_state=True)

        state = gqa.init_state(bsz, x.device, x.dtype)
        step_outs = []
        for t in range(seq_len):
            y_t, state = gqa.step(x[:, t : t + 1, :], state)
            step_outs.append(y_t)
        out_seq = torch.cat(step_outs, dim=1)

    assert state.pos == seq_len
    assert state_par is not None and state_par.pos == seq_len
    max_diff = (out_par - out_seq).abs().max().item()
    assert max_diff < 1e-4, f"SlidingWindowGQA forward vs step diff too large: {max_diff:.3e}"


def test_sliding_window_gqa_prefill_then_step_across_window() -> None:
    torch.manual_seed(9101)
    window_size = 12
    seq_len = 36
    split = 18  # Prefill already exceeds window_size
    cfg = _small_cfg(window_size=window_size, use_bitlinear=True)
    gqa = SlidingWindowGQA(cfg).eval()

    x = torch.randn(2, seq_len, cfg.d_model, dtype=torch.float32)
    with torch.no_grad():
        out_full, _ = gqa(x)
        out_prefix, state = gqa(x[:, :split, :], return_state=True)
        tail_outs = []
        for t in range(split, seq_len):
            y_t, state = gqa.step(x[:, t : t + 1, :], state)
            tail_outs.append(y_t)
        out_hybrid = torch.cat([out_prefix, *tail_outs], dim=1)

    max_diff = (out_full - out_hybrid).abs().max().item()
    assert max_diff < 1e-4, f"GQA prefill+step diff too large: {max_diff:.3e}"


def test_full_hybrid_model_forward_vs_step_equivalence() -> None:
    """End-to-end 3:1 hybrid CPUNativeLM equivalence beyond GQA window size."""
    torch.manual_seed(31415)
    # 1. Exact FP32 continuous equivalence (< 1e-4 across full 4-layer hybrid stack)
    cfg_fp = _small_cfg(window_size=12, n_layers=4, use_bitlinear=False)
    model_fp = CPUNativeLM(cfg_fp).eval()

    bsz, seq_len = 2, 30  # > 2x window_size
    input_ids = torch.randint(0, cfg_fp.vocab_size, (bsz, seq_len))

    with torch.no_grad():
        logits_par = model_fp(input_ids).logits
        states = model_fp.init_states(bsz, device=input_ids.device, dtype=torch.float32)
        step_logits = []
        for t in range(seq_len):
            lg_t, states, _ = model_fp.step(input_ids[:, t : t + 1], states=states)
            step_logits.append(lg_t)
        logits_seq = torch.cat(step_logits, dim=1)

    max_diff_fp = (logits_par - logits_seq).abs().max().item()
    assert max_diff_fp < 1e-4, f"Full CPUNativeLM FP32 diff too large: {max_diff_fp:.3e}"

    # 2. Quantized BitLinear + SparseMicroBlockFFN end-to-end check:
    #    greedy argmax tokens match and median/mean logit difference stays tiny
    #    despite discrete INT8 half-integer round() boundaries.
    cfg_bit = _small_cfg(window_size=12, n_layers=4, use_bitlinear=True)
    model_bit = CPUNativeLM(cfg_bit).eval()
    with torch.no_grad():
        lp_b = model_bit(input_ids).logits
        st_b = model_bit.init_states(bsz, device=input_ids.device, dtype=torch.float32)
        ls_b = []
        for t in range(seq_len):
            lg_t, st_b, _ = model_bit.step(input_ids[:, t : t + 1], states=st_b)
            ls_b.append(lg_t)
        ls_b_t = torch.cat(ls_b, dim=1)

    diff_b = (lp_b - ls_b_t).abs()
    assert diff_b.median().item() < 1e-5
    assert diff_b.mean().item() < 1e-4
    assert torch.equal(lp_b.argmax(dim=-1), ls_b_t.argmax(dim=-1))
