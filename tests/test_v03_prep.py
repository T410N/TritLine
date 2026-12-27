"""Comprehensive unit & integration tests for TritLine v0.3 Pre-Flight Prep modules."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from minicore.config import MiniCoreConfig, compute_budget
from minicore.export import TRIT_MAGIC, export_ternary_checkpoint, verify_export_bit_exactness
from minicore.ffn import SparseMicroBlockFFN
from minicore.lm_head import TwoStageLMHead
from minicore.model import CPUNativeLM
from minicore.pkm import ProductKeyMemory


def _tiny_v03_cfg(**overrides) -> MiniCoreConfig:
    base = dict(
        model_name="test-v03-tiny",
        vocab_size=256,
        d_model=64,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        layer_pattern=["gla", "gla", "gla", "gqa"],
        window_size=6,
        use_bitlinear=True,
        dense_ffn=False,
        d_shared=32,
        n_blocks=8,
        block_size=16,
        top_k=2,
        load_balance_mode="bias",
        router_bias_gamma=0.05,
        use_pkm=True,
        pkm_layer_idx=2,
        pkm_n_keys=8,
        pkm_heads=2,
        pkm_key_dim=16,
        pkm_sub_topk=4,
        pkm_top_k=4,
        pkm_init_mode="zero_values",
        norm_placement="qk_reorder_ln",
        qk_norm=True,
        ffn_dispatch="vectorized",
        hot_vocab_size=64,
        hot_conf_threshold=0.90,
        bitlinear_alpha=1.0,
        enforce_hardware_alignment=False,
    )
    base.update(overrides)
    return MiniCoreConfig(**base)


def test_pkm_zero_values_awakening_and_export_safety() -> None:
    """v0.3 zero_values PKM: Step 0 output == 0.0, Step 1 non-zero grad, all-zero INT8 export safe."""
    torch.manual_seed(0)
    cfg_zv = _tiny_v03_cfg(pkm_init_mode="zero_values")
    cfg_zg = _tiny_v03_cfg(pkm_init_mode="zero_gate")

    pkm_zv = ProductKeyMemory(cfg_zv)
    pkm_zg = ProductKeyMemory(cfg_zg)

    x = torch.randn(2, 8, cfg_zv.d_model, requires_grad=True)

    # Step 0 output must be strictly 0.0 for both modes
    out_zv = pkm_zv(x)
    out_zg = pkm_zg(x)
    assert float(out_zv.abs().max().item()) == 0.0
    assert float(out_zg.abs().max().item()) == 0.0

    # Step 1 backward: zero_values gets full non-zero grad immediately, zero_gate gets 0.0
    target = torch.randn_like(out_zv)
    ((out_zv - target) ** 2).mean().backward()
    ((out_zg - target) ** 2).mean().backward()

    assert pkm_zv.values.weight.grad is not None
    assert float(pkm_zv.values.weight.grad.abs().sum().item()) > 0.0
    assert pkm_zg.values.weight.grad is not None
    assert float(pkm_zg.values.weight.grad.abs().sum().item()) == 0.0

    # All-zero rows must export cleanly with no NaN/Inf and exact 0.0 bit-exactness
    q_i8, sc = pkm_zv.get_int8_values()
    assert not torch.isnan(sc).any() and not torch.isinf(sc).any()
    assert int(q_i8.abs().sum().item()) == 0

    model = CPUNativeLM(cfg_zv)
    payload = export_ternary_checkpoint(model, packing="5trit")
    ver = verify_export_bit_exactness(model, payload, atol=1e-5)
    assert ver.passed, f"Export bit-exactness failed with all-zero PKM values: {ver}"
    assert ver.max_weight_abs_diff == 0.0
    assert ver.max_logit_abs_diff == 0.0


@pytest.mark.parametrize("use_bitlinear,alpha", [(False, 0.0), (True, 0.5), (True, 1.0)])
def test_vectorized_sparse_ffn_matches_loop_forward_and_backward(
    use_bitlinear: bool, alpha: float
) -> None:
    """Vectorized SparseMicroBlockFFN matches loop forward & backward grads (< 1e-4) and per-block scales."""
    torch.manual_seed(123)
    cfg_loop = _tiny_v03_cfg(
        d_model=64,
        d_shared=32,
        n_blocks=16,
        block_size=16,
        top_k=4,
        use_bitlinear=use_bitlinear,
        bitlinear_alpha=alpha,
        ffn_dispatch="loop",
    )
    cfg_vec = copy.deepcopy(cfg_loop)
    cfg_vec.ffn_dispatch = "vectorized"

    ffn_loop = SparseMicroBlockFFN(cfg_loop)
    ffn_vec = SparseMicroBlockFFN(cfg_vec)
    ffn_vec.load_state_dict(ffn_loop.state_dict())
    ffn_loop.auto_update_router_bias = False
    ffn_vec.auto_update_router_bias = False

    x_loop = torch.randn(2, 12, 64, requires_grad=True)
    x_vec = x_loop.detach().clone().requires_grad_(True)

    y_loop, aux_loop, st_loop = ffn_loop(x_loop)
    y_vec, aux_vec, st_vec = ffn_vec(x_vec)

    # Note: In full 1.58-bit STE mode, FP32 GEMM summation order (bmm vs linear) is < 1e-6 before rounding;
    # use generous 5e-4 guard only if a single .5 int8 tie occurs, otherwise < 1e-4.
    tol = 1e-4 if not use_bitlinear else 5e-4
    fwd_diff = float((y_loop - y_vec).abs().max().item())
    assert fwd_diff < tol, f"Forward mismatch loop vs vectorized: {fwd_diff:.3e}"
    assert float((aux_loop - aux_vec).abs().item()) == 0.0
    assert st_loop.starved_blocks == st_vec.starved_blocks

    grad_out = torch.randn_like(y_loop)
    y_loop.backward(grad_out)
    y_vec.backward(grad_out)

    assert float((x_loop.grad - x_vec.grad).abs().max().item()) < tol
    for name, p_l in ffn_loop.named_parameters():
        p_v = dict(ffn_vec.named_parameters())[name]
        assert p_l.grad is not None and p_v.grad is not None
        g_diff = float((p_l.grad - p_v.grad).abs().max().item())
        assert g_diff < tol, f"Grad mismatch on {name}: {g_diff:.3e}"

    # Verify per-block scale_dims=(1, 2) independence in vectorized mode
    if use_bitlinear:
        before = ffn_vec.get_per_block_ternary_weights()
        with torch.no_grad():
            ffn_vec.w_up[0].mul_(10.0)
            ffn_vec.w_down[0].mul_(5.0)
        after = ffn_vec.get_per_block_ternary_weights()
        assert float((after["w_up"][1][0] - before["w_up"][1][0] * 10.0).abs().item()) < 1e-5
        assert torch.allclose(after["w_up"][1][1:], before["w_up"][1][1:], atol=0.0)
        assert torch.allclose(after["w_down"][1][1:], before["w_down"][1][1:], atol=0.0)


def test_two_stage_lm_head_equivalence_and_early_exit() -> None:
    """TwoStageLMHead matches nn.Linear in training and skips Cold matmul on confident Hot predictions."""
    torch.manual_seed(7)
    V, D, V_hot = 256, 32, 64
    head = TwoStageLMHead(d_model=D, vocab_size=V, hot_vocab_size=V_hot, conf_threshold=0.90)

    # 1. Exact full linear equivalence during training / forward()
    x = torch.randn(2, 5, D)
    full_out = head(x)
    ref_out = F.linear(x, head.weight)
    assert float((full_out - ref_out).abs().max().item()) == 0.0

    # 2. Construct hidden vector strongly aligned with Hot token #3 -> must early-exit (cold_calls == 0)
    with torch.no_grad():
        head.weight.zero_()
        head.weight[3, 0] = 15.0  # Hot token
        head.weight[200, 1] = 15.0  # Cold token

        h_hot = torch.zeros(1, 1, D)
        h_hot[0, 0, 0] = 1.0
        head.reset_stats()
        res_hot = head.forward_infer(h_hot)
        assert res_hot.early_exit is True
        assert res_hot.cold_computed is False
        assert int(res_hot.token_ids.item()) == 3
        assert float(res_hot.hot_conf.item()) > 0.90
        assert head.hot_calls == 1 and head.cold_calls == 0 and head.early_exit_hits == 1

        # 3. Construct hidden vector strongly aligned with Cold token #200 -> must evaluate Cold!
        h_cold = torch.zeros(1, 1, D)
        h_cold[0, 0, 1] = 1.0
        res_cold = head.forward_infer(h_cold)
        assert res_cold.early_exit is False
        assert res_cold.cold_computed is True
        assert int(res_cold.token_ids.item()) == 200
        assert head.hot_calls == 2 and head.cold_calls == 1 and head.early_exit_hits == 1
        assert abs(head.early_exit_rate - 0.5) < 1e-9


def test_qk_reorder_ln_forward_vs_step_and_qat_annealing() -> None:
    """EXAONE-4.0 QK-Reorder-LN + qk_norm passes forward()==step() (< 1e-4) and smooth QAT annealing."""
    torch.manual_seed(99)
    cfg = _tiny_v03_cfg(
        norm_placement="qk_reorder_ln",
        qk_norm=True,
        window_size=6,
        bitlinear_alpha=0.0,
    )
    model = CPUNativeLM(cfg).eval()
    ids = torch.randint(0, cfg.vocab_size, (2, 14))  # seq_len=14 > window_size=6

    for alpha in (0.0, 0.5, 1.0):
        model.set_bitlinear_alpha(alpha)
        with torch.no_grad():
            logits_par = model(ids).logits

            states = None
            step_logits = []
            for t in range(ids.shape[1]):
                lt, states, _ = model.step(ids[:, t : t + 1], states)
                step_logits.append(lt)
            logits_step = torch.cat(step_logits, dim=1)

        diff = (logits_par - logits_step).abs()
        max_diff = float(diff.max().item())
        if alpha == 0.0:
            assert max_diff < 1e-4, f"QK-Reorder-LN FP32 forward vs step diff at alpha=0.0: {max_diff:.3e}"
        else:
            # Quantized int8_act_ste can cross a .5 rounding boundary on a ~1e-6 FP summation ULP;
            # verify median < 1e-5, mean < 5e-4, bounded max, and 100% argmax parity (matches v0.2 test).
            assert float(diff.median().item()) < 1e-5
            assert float(diff.mean().item()) < 5e-4
            assert max_diff < 2e-3, f"QK-Reorder-LN quantized forward vs step diff at alpha={alpha}: {max_diff:.3e}"
            assert torch.equal(logits_par.argmax(dim=-1), logits_step.argmax(dim=-1))

    # Verify alpha=0.0, 0.5, 1.0 produce distinct smoothly annealed logits
    with torch.no_grad():
        model.set_bitlinear_alpha(0.0)
        l0 = model(ids).logits
        model.set_bitlinear_alpha(0.5)
        l5 = model(ids).logits
        model.set_bitlinear_alpha(1.0)
        l1 = model(ids).logits
    assert float((l0 - l1).abs().max().item()) > 1e-3
    assert float((l0 - l5).abs().max().item()) > 1e-4
    assert float((l5 - l1).abs().max().item()) > 1e-4


def test_v03_exaone12b_hardware_budgets_and_meta_params() -> None:
    """tritline_v03_exaone12b.yaml meets 24 MiB L3 envelope, 512 MiB PKM, and exact meta param count."""
    cfg = MiniCoreConfig.from_yaml(ROOT / "configs" / "tritline_v03_exaone12b.yaml")
    budget = compute_budget(cfg)

    assert cfg.n_layers == 30
    assert cfg.d_model == 2048
    assert cfg.vocab_size == 49152
    assert cfg.hot_vocab_size == 4096
    assert cfg.norm_placement == "qk_reorder_ln"
    assert cfg.qk_norm is True
    assert cfg.pkm_init_mode == "zero_values"

    # L3 Hardware Envelope (24 MiB 255H L3 budget <= 22.0 MiB)
    assert budget.l3_total_mb == pytest.approx(20.25, abs=1e-3)
    assert budget.l3_total_with_scales_mb <= 22.0
    assert budget.tier2_pkm_ram_mb == pytest.approx(512.0, abs=1e-3)
    assert budget.tier2_pkm_read_kib == pytest.approx(64.0, abs=1e-3)
    assert budget.lm_head_expected_int8_mb < budget.lm_head_full_int8_mb * 0.25

    # Exact integer parameter count verification against meta-device model
    with torch.device("meta"):
        meta_model = CPUNativeLM(cfg)
    actual_params = sum(p.numel() for p in meta_model.parameters())
    assert actual_params == budget.total_params, (
        f"Budget param mismatch: analytical={budget.total_params} vs meta={actual_params}"
    )


def test_exaone4_surgery_dry_run_end_to_end(tmp_path: Path) -> None:
    """Full CPU dry-run: synthetic EXAONE-4.0 surgery -> Stage A -> Stage B QAT -> .trit export."""
    from train_surgery import run_dry_run_mini

    summary = run_dry_run_mini(
        config_path=ROOT / "configs" / "tritline_v03_mini_dryrun.yaml",
        out_dir=tmp_path / "dryrun",
        stage_a_steps=3,
        stage_b_steps=3,
        seed=42,
    )
    assert summary["surgery"]["vocab_pruned"] is True
    assert summary["surgery"]["gla_expanded_layers"] == 3
    assert summary["surgery"]["gqa_copied_layers"] == 1
    assert summary["surgery"]["pkm_init_mode"] == "zero_values"
    assert summary["stage_a_losses"][-1] < summary["stage_a_losses"][0]
    assert summary["stage_b_ce_losses"][-1] < summary["stage_b_ce_losses"][0]
    assert summary["export_verification"]["passed"] is True
    assert summary["export_verification"]["max_logit_abs_diff"] < 1e-5

    trit_file = Path(summary["export_trit"]["path"])
    assert trit_file.exists()
    with open(trit_file, "rb") as f:
        assert f.read(8) == TRIT_MAGIC


def test_vocab_pruner_lossless_roundtrip(tmp_path: Path) -> None:
    """Verify 100% lossless round-trip on offline-mock BBPE pruner (and real 48K EXAONE-4.0 artifact if present)."""
    from prune_vocab import (
        BENCHMARK_DOMAINS,
        build_offline_mock_tokenizer,
        load_hf_tokenizer,
        prune_bbpe_tokenizer,
    )

    mock_src = build_offline_mock_tokenizer(tmp_path / "mock_src" / "tokenizer.json")
    mock_summary = prune_bbpe_tokenizer(
        src_tok_json=mock_src,
        out_dir=tmp_path / "mock_pruned",
        target_vocab=4096,
        hot_vocab_size=512,
    )
    assert mock_summary["target_vocab_size"] <= 4096
    assert mock_summary["hot_vocab_size"] == 512
    assert mock_summary["all_lossless_roundtrip"] is True

    # Also verify real pruned EXAONE-4.0 48K tokenizer artifact if already generated
    real_dir = ROOT / "runs" / "v03_prep" / "pruned_exaone4_48k"
    real_tok_path = real_dir / "pruned_tokenizer.json"
    real_map_path = real_dir / "vocab_map.json"
    if real_tok_path.exists() and real_map_path.exists():
        with open(real_map_path, "r", encoding="utf-8") as f:
            vmap = json.load(f)
        assert vmap["target_vocab_size"] == 49152
        assert vmap["hot_vocab_size"] == 4096
        assert len(vmap["new_to_old"]) == 49152
        assert len(set(vmap["new_to_old"])) == 49152

        tok = load_hf_tokenizer(real_tok_path)
        for domain, text in BENCHMARK_DOMAINS.items():
            ids = tok.encode(text, add_special_tokens=False).ids
            assert max(ids) < 49152
            decoded = tok.decode(ids, skip_special_tokens=False)
            assert decoded == text, f"Lossless round-trip failed on {domain}!"


def test_exaone4_surgery_gqa_layer_exact_fp32_parity_at_step0(tmp_path: Path) -> None:
    """Right after surgery (alpha=0.0, 0 training steps), GQA layer matches EXAONE-4.0 < 1e-4 FP32.

    Exercises:
    - Real EXAONE-4.0-1.2B llama3 RoPE scaling (theta=1e6, factor=16, low=1, high=4, orig=8192)
    - QK-Reorder-LN (`q_norm`, `k_norm`, `post_attention_layernorm`, no GQA `sub_ln`)
    - Both parallel `forward()` and autoregressive `step()`
    - Zero-dependency streaming `SafeTensorsReader` round-trip with BF16 weights
    """
    import struct
    from minicore.surgery import SyntheticExaone4Teacher, load_and_convert_exaone4

    torch.manual_seed(2026)
    rope_scaling = {
        "rope_type": "llama3",
        "factor": 16.0,
        "high_freq_factor": 4.0,
        "low_freq_factor": 1.0,
        "original_max_position_embeddings": 8192,
    }
    cfg = _tiny_v03_cfg(
        d_model=256,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,  # head_dim=64 matching EXAONE-4.0-1.2B!
        window_size=64,
        max_seq_len=128,
        rope_theta=1000000.0,
        rope_scaling=rope_scaling,
        norm_placement="qk_reorder_ln",
        qk_norm=True,
        norm_eps=1e-5,
        d_shared=64,
        n_blocks=8,
        block_size=64,
        top_k=2,
        bitlinear_alpha=0.0,
        enforce_hardware_alignment=True,
    )
    teacher = SyntheticExaone4Teacher(
        vocab_size=cfg.vocab_size,
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        n_kv_heads=cfg.n_kv_heads,
        d_ff=512,
        rope_theta=cfg.rope_theta,
        eps=cfg.norm_eps,
        rope_scaling=rope_scaling,
    ).eval()

    # Non-trivial norm weights to ensure q_norm, k_norm, and post_attention_layernorm are truly exercised
    with torch.no_grad():
        for lyr in teacher.model.layers:
            lyr.self_attn.q_norm.weight.uniform_(0.5, 1.5)
            lyr.self_attn.k_norm.weight.uniform_(0.5, 1.5)
            lyr.post_attention_layernorm.weight.uniform_(0.5, 1.5)
            lyr.post_feedforward_layernorm.weight.uniform_(0.5, 1.5)

    # 1. Convert in-memory FP32 state_dict directly and set alpha=0.0 (Step 0)
    student, report = load_and_convert_exaone4(teacher.state_dict(), cfg, seed=42)
    student.eval()
    student.set_bitlinear_alpha(0.0)
    assert report["gqa_copied_layers"] == 1
    assert report["gqa_sub_ln"] is False

    gqa_idx = 3  # ["gla", "gla", "gla", "gqa"]
    t_layer = teacher.model.layers[gqa_idx]
    s_block = student.blocks[gqa_idx]
    assert s_block.layer_type == "gqa"
    assert s_block.mixer.sub_ln is None
    assert s_block.post_mixer_norm is not None

    x = torch.randn(2, 16, cfg.d_model, dtype=torch.float32)
    with torch.no_grad():
        # Raw GQA mixer output (before post_attention_layernorm)
        t_attn = t_layer.forward_attention(x)
        s_attn_par, _ = s_block.mixer(x)
        attn_diff_par = float((s_attn_par - t_attn).abs().max().item())
        assert attn_diff_par < 1e-4, f"GQA raw attention forward diff: {attn_diff_par:.3e}"

        # Post-attention residual block output (x + post_attention_layernorm(attn(x)))
        t_post = x + t_layer.post_attention_layernorm(t_attn)
        s_post = x + s_block.post_mixer_norm(s_attn_par)
        post_diff = float((s_post - t_post).abs().max().item())
        assert post_diff < 1e-4, f"GQA post-LN residual diff: {post_diff:.3e}"

        # Incremental step() parity against EXAONE-4.0 GQA
        kv_state = s_block.mixer.init_state(x.shape[0], x.device, x.dtype)
        step_outs = []
        for t_i in range(x.shape[1]):
            yt, kv_state = s_block.mixer.step(x[:, t_i : t_i + 1, :], state=kv_state)
            step_outs.append(yt)
        s_attn_step = torch.cat(step_outs, dim=1)
        attn_diff_step = float((s_attn_step - t_attn).abs().max().item())
        assert attn_diff_step < 1e-4, f"GQA raw attention step() diff: {attn_diff_step:.3e}"

    # 2. Verify streaming SafeTensorsReader with BF16 weights -> FP32 parity < 1e-4 vs BF16-cast teacher
    st_path = tmp_path / "mini_exaone4.safetensors"
    sd = {k: v.detach().to(torch.bfloat16).cpu().contiguous() for k, v in teacher.state_dict().items() if k != "lm_head.weight"}
    hdr: dict[str, dict] = {}
    offset = 0
    chunks: list[bytes] = []
    for k, v in sd.items():
        raw = v.view(torch.uint8).numpy().tobytes()
        hdr[k] = {"dtype": "BF16", "shape": list(v.shape), "data_offsets": [offset, offset + len(raw)]}
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(hdr).encode("utf-8")
    with open(st_path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)

    # Compare student loaded from BF16 safetensors vs teacher with same BF16->FP32 weights
    teacher_bf16_f32 = copy.deepcopy(teacher)
    with torch.no_grad():
        for k, p in teacher_bf16_f32.named_parameters():
            p.copy_(p.to(torch.bfloat16).float())
    student_st, _ = load_and_convert_exaone4(st_path, cfg, seed=42)
    student_st.eval()
    student_st.set_bitlinear_alpha(0.0)
    with torch.no_grad():
        t_ref = teacher_bf16_f32.model.layers[gqa_idx].forward_attention(x)
        s_out, _ = student_st.blocks[gqa_idx].mixer(x)
        st_diff = float((s_out - t_ref).abs().max().item())
        assert st_diff < 1e-4, f"SafeTensorsReader BF16->FP32 GQA diff: {st_diff:.3e}"


def test_int4_hot_lm_head_packing_and_trit_export(tmp_path: Path) -> None:
    """M2 INT4 symmetric per-row [-8, 7] packing round-trip and .trit v3 lm_head.hot.int4 export."""
    import struct
    from minicore.export import (
        DTYPE_INT4_SYM_ROW,
        _quantize_rows_int4_sym,
        export_trit_runtime_bundle,
        pack_int4_sym_rows,
        unpack_int4_sym_rows,
    )

    torch.manual_seed(2026)
    # 1. Exact bit-for-bit pack/unpack over full signed [-8, 7] range (64-aligned & non-64 even tail)
    for rows, cols in [(64, 2048), (16, 128), (12, 100)]:
        q_raw = torch.randint(-8, 8, (rows, cols), dtype=torch.int8)
        q_raw[0, 0] = -8
        q_raw[0, 1] = 7
        q_raw[-1, -1] = -8
        packed = pack_int4_sym_rows(q_raw)
        assert packed.dtype == torch.uint8
        assert tuple(packed.shape) == (rows, cols // 2)
        unpacked = unpack_int4_sym_rows(packed, cols)
        assert torch.equal(unpacked, q_raw)

    # 2. Quantizer footprint check for 4096 x 2048 -> 4.01 MiB (4,194,304 B data + 16,384 B scales)
    w_4k = torch.randn(4096, 2048, dtype=torch.float32) * 0.05
    q4, s4 = _quantize_rows_int4_sym(w_4k)
    p4 = pack_int4_sym_rows(q4)
    total_mib = (p4.numel() + s4.numel() * 4) / (1024.0 * 1024.0)
    assert abs(total_mib - 4.015625) < 1e-6

    # 3. Export .trit v3 bundle and verify lm_head.hot.int4 descriptor & exact payload size
    cfg = _tiny_v03_cfg(d_model=128, vocab_size=256, hot_vocab_size=64, block_size=64, d_shared=64)
    model = CPUNativeLM(cfg).eval()
    trit_path = tmp_path / "mini_int4_hot.trit"
    info = export_trit_runtime_bundle(model, trit_path, include_int8_lm_head=True, include_int4_hot_lm_head=True)
    assert info["include_int4_hot_lm_head"] is True

    raw = trit_path.read_bytes()
    num_tensors = struct.unpack_from("<I", raw, 12)[0]
    table_offset = struct.unpack_from("<Q", raw, 16)[0]
    found_hot4 = False
    for idx in range(num_tensors):
        off = table_offset + idx * 128
        name_b, _tier, dtype_id, ndims, s0, s1, _s2, _s3, _pad, _doff, dbytes, _soff, sbytes = struct.unpack_from(
            "<64sIII4IIQQQQ", raw, off
        )
        name = name_b.split(b"\x00", 1)[0].decode("utf-8")
        if name == "lm_head.hot.int4":
            found_hot4 = True
            assert dtype_id == DTYPE_INT4_SYM_ROW
            assert ndims == 2 and s0 == 64 and s1 == 128
            assert dbytes == 64 * (128 // 2)
            assert sbytes == 64 * 4
    assert found_hot4, "Missing lm_head.hot.int4 tensor in exported .trit v3 bundle"
