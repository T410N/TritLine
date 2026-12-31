"""Unit & integration tests for Stage B/C online BF16 Teacher KL and Stage C SFT 1.58-bit fixes.

Covers:
(a) Stage B `alpha=1.0` + online BF16 Teacher KL 2-step dry run (0 NaNs, healthy grads, vocab_map slicing).
(b) Stage C `valid_token_mask` padding invariance for `SparseMicroBlockFFN` Loss-Free `router_bias`.
(c) `--grad-checkpoint` ON + `valid_token_mask` forward/backward parity & bias-update correctness.
(d) Stage C `labels == -100` exact zero KL gradient (both pre-sliced HF `lm_head` and fallback paths).
(e) Stage C `--sft-weight-decay`, `--freeze-pkm`, and `--pkm-lr-mult` optimizer & training controls.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from transformers import Qwen3Config, Qwen3ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import train_surgery as ts
from minicore.config import MiniCoreConfig
from minicore.ffn import SparseMicroBlockFFN
from minicore.model import CPUNativeLM
from minicore.surgery import SyntheticQwen3Teacher


def _mini_qwen3_cfg(**overrides) -> MiniCoreConfig:
    base = dict(
        model_name="test-kl-sft-mini",
        vocab_size=256,
        hot_vocab_size=64,
        hot_conf_threshold=0.85,
        d_model=128,
        n_layers=2,
        layer_pattern=["gla", "gqa"],
        n_heads=4,
        n_kv_heads=2,
        gqa_head_dim=32,
        gla_n_heads=4,
        gla_head_dim=32,
        window_size=16,
        max_seq_len=64,
        rope_theta=1000000.0,
        norm_placement="pre_ln",
        qk_norm=True,
        gqa_sub_ln=False,
        norm_eps=1e-6,
        d_shared=64,
        n_blocks=6,
        block_size=64,
        top_k=2,
        dense_ffn=False,
        ffn_dispatch="vectorized",
        load_balance_mode="bias",
        router_bias_gamma=0.05,
        router_bias_clamp=5.0,
        use_pkm=True,
        pkm_layer_idx=1,
        pkm_n_keys=16,
        pkm_heads=2,
        pkm_key_dim=32,
        pkm_sub_topk=4,
        pkm_top_k=8,
        pkm_lr_mult=5.0,
        pkm_init_mode="zero_values",
        use_bitlinear=True,
        bitlinear_alpha=1.0,
        tie_embeddings=False,
        enforce_hardware_alignment=True,
    )
    base.update(overrides)
    return MiniCoreConfig(**base)


def _make_tiny_hf_qwen3_teacher(src_vocab: int, d_model: int, n_layers: int = 2) -> Qwen3ForCausalLM:
    qcfg = Qwen3Config(
        vocab_size=src_vocab,
        hidden_size=d_model,
        intermediate_size=d_model * 2,
        num_hidden_layers=n_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=d_model // 4,
        tie_word_embeddings=True,
    )
    teacher = Qwen3ForCausalLM(qcfg).to(torch.bfloat16).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher


def test_stage_b_alpha1_with_online_bf16_teacher_kl_two_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """(a) Stage B `alpha=1.0` + online BF16 Teacher KL 2-step dry run: 0 NaNs, healthy grads, vocab_map slicing."""
    torch.manual_seed(42)
    np.random.seed(42)

    cfg = _mini_qwen3_cfg(bitlinear_alpha=1.0)
    src_vocab = cfg.vocab_size + 96
    new_to_old = torch.randperm(src_vocab, generator=torch.Generator().manual_seed(7))[: cfg.vocab_size].tolist()
    vocab_map_path = tmp_path / "vocab_map.json"
    vocab_map_path.write_text(json.dumps({"new_to_old": new_to_old}), encoding="utf-8")
    vocab_idx = torch.tensor(new_to_old, dtype=torch.long)

    # 1. Verify pre-sliced HF lm_head matches full-logit slicing bit-for-bit without allocating full vocab logits
    hf_teacher = _make_tiny_hf_qwen3_teacher(src_vocab=src_vocab, d_model=cfg.d_model, n_layers=cfg.n_layers)
    sliced_head = ts._prepare_sliced_teacher_lm_head(hf_teacher, vocab_idx, vocab_size=cfg.vocab_size)
    assert sliced_head is not None
    assert sliced_head[0].shape == (cfg.vocab_size, cfg.d_model)

    student = CPUNativeLM(cfg).train()
    student.set_bitlinear_alpha(1.0)
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))

    out_check = student(x, targets=y)
    kl_fast, _ = ts.compute_online_teacher_kl(
        student_logits=out_check.logits,
        input_ids=x,
        teacher_model=hf_teacher,
        vocab_size=cfg.vocab_size,
        teacher_vocab_idx=vocab_idx,
        mask_ignored=False,
        need_hiddens=False,
        use_bf16=True,
        sliced_lm_head=sliced_head,
    )
    kl_ref, _ = ts.compute_online_teacher_kl(
        student_logits=out_check.logits,
        input_ids=x,
        teacher_model=hf_teacher,
        vocab_size=cfg.vocab_size,
        teacher_vocab_idx=vocab_idx,
        mask_ignored=False,
        need_hiddens=False,
        use_bf16=True,
        sliced_lm_head=None,
    )
    assert torch.isfinite(kl_fast) and float(kl_fast.item()) > 0.0
    assert float((kl_fast - kl_ref).abs().item()) < 1e-5

    # 2. Direct 2-step Stage B alpha=1.0 dry run with BF16 teacher KL -> inspect EVERY grad
    opt, _ = ts.build_surgery_optimizer(student, lr=5e-4, weight_decay=0.05, prefer_8bit=False)
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        out = student(x, targets=y)
        assert out.loss is not None and out.ce_loss is not None
        kl_loss, _ = ts.compute_online_teacher_kl(
            student_logits=out.logits,
            input_ids=x,
            teacher_model=hf_teacher,
            vocab_size=cfg.vocab_size,
            teacher_vocab_idx=vocab_idx,
            mask_ignored=False,
            need_hiddens=False,
            use_bf16=True,
            sliced_lm_head=sliced_head,
        )
        total_loss = out.loss + 0.5 * kl_loss
        assert torch.isfinite(total_loss) and torch.isfinite(kl_loss)
        total_loss.backward()

        nonzero_grads = 0
        for name, param in student.named_parameters():
            assert param.grad is not None, f"Step {step}: missing grad for {name}"
            assert torch.isfinite(param.grad).all(), f"Step {step}: non-finite grad in {name}"
            if float(param.grad.abs().sum().item()) > 0.0:
                nonzero_grads += 1
        assert nonzero_grads > 0
        for t_param in hf_teacher.parameters():
            assert t_param.grad is None, "Frozen BF16 teacher must never accumulate gradients"
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()

    # 3. End-to-end CLI Stage B alpha=1.0 + --teacher-kl-weight 0.5 (2 steps) + telemetry check
    cfg_path = tmp_path / "mini_stage_b.yaml"
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump({"model": cfg.to_dict(), "train": {"seq_len": 16, "batch_size": 2, "lr": 5e-4}}, f)

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    np.random.default_rng(11).integers(1, cfg.vocab_size, size=512, dtype=np.uint16).tofile(data_dir / "train.bin")

    load_calls: list[tuple[str, bool]] = []

    def _fake_load_teacher(ref: str, vmap_path: Path | None, device: torch.device, use_bf16: bool):
        load_calls.append((ref, use_bf16))
        v_idx = None
        if vmap_path is not None and vmap_path.exists():
            v_idx = torch.tensor(json.loads(vmap_path.read_text())["new_to_old"], dtype=torch.long, device=device)
        return hf_teacher.to(device), v_idx

    monkeypatch.setattr(ts, "_load_online_teacher", _fake_load_teacher)

    out_dir = tmp_path / "stage_b_kl"
    rc = ts.main([
        "--config", str(cfg_path),
        "--base-arch", "qwen3",
        "--stage", "b_qat",
        "--data-dir", str(data_dir),
        "--out-dir", str(out_dir),
        "--device", "cpu",
        "--dtype", "bf16",
        "--no-grad-ckpt",
        "--alpha-start", "1.0",
        "--alpha-end", "1.0",
        "--teacher-model", "mock/qwen3-bf16",
        "--vocab-map", str(vocab_map_path),
        "--teacher-kl-weight", "0.5",
        "--max-steps", "2",
        "--batch-size", "2",
        "--seq-len", "16",
        "--log-interval", "1",
    ])
    assert rc == 0
    assert len(load_calls) == 1 and load_calls[0][1] is True

    tel_lines = [json.loads(line) for line in (out_dir / "telemetry_b_qat.jsonl").read_text().splitlines() if line.strip()]
    assert len(tel_lines) == 2
    for rec in tel_lines:
        assert rec["alpha"] == pytest.approx(1.0)
        assert np.isfinite(rec["loss"]) and np.isfinite(rec["ce"]) and np.isfinite(rec["kl"])
        assert rec["kl"] > 0.0

    # Backward compatibility: default --teacher-kl-weight=0.0 must NOT load teacher even if --teacher-model is passed
    load_calls.clear()
    rc_compat = ts.main([
        "--config", str(cfg_path),
        "--base-arch", "qwen3",
        "--stage", "b_qat",
        "--data-dir", str(data_dir),
        "--out-dir", str(tmp_path / "stage_b_no_kl"),
        "--device", "cpu",
        "--dtype", "fp32",
        "--no-grad-ckpt",
        "--teacher-model", "mock/qwen3-bf16",
        "--max-steps", "1",
        "--batch-size", "2",
        "--seq-len", "16",
    ])
    assert rc_compat == 0
    assert len(load_calls) == 0


@pytest.mark.parametrize("ffn_dispatch", ["vectorized", "loop"])
def test_stage_c_router_bias_invariant_to_padding_tokens(ffn_dispatch: str) -> None:
    """(b) Stage C `valid_token_mask` makes Loss-Free `router_bias` invariant to padding token count."""
    torch.manual_seed(123)
    cfg = _mini_qwen3_cfg(
        ffn_dispatch=ffn_dispatch,
        load_balance_mode="bias",
        router_bias_gamma=0.05,
        bitlinear_alpha=1.0,
        n_blocks=8,
        top_k=2,
    )

    # 1. Standalone SparseMicroBlockFFN invariance across 0, 12 (~43%), and 48 (75%) padding tokens
    ffn_base = SparseMicroBlockFFN(cfg).train()
    ffn_pad12 = copy.deepcopy(ffn_base).train()
    ffn_pad48 = copy.deepcopy(ffn_base).train()
    ffn_unmasked = copy.deepcopy(ffn_base).train()

    x_valid = torch.randn(2, 16, cfg.d_model)
    pad_vec = torch.full((2, 1, cfg.d_model), 3.5)  # Constant pad embedding repeating across pad slots

    x_p12 = torch.cat([x_valid, pad_vec.expand(2, 12, cfg.d_model)], dim=1)
    m_p12 = torch.cat([torch.ones(2, 16, dtype=torch.bool), torch.zeros(2, 12, dtype=torch.bool)], dim=1)

    x_p48 = torch.cat([x_valid, pad_vec.expand(2, 48, cfg.d_model)], dim=1)
    m_p48 = torch.cat([torch.ones(2, 16, dtype=torch.bool), torch.zeros(2, 48, dtype=torch.bool)], dim=1)

    for _ in range(3):
        _, _, st_base = ffn_base(x_valid)
        _, _, st_p12 = ffn_pad12(x_p12, valid_token_mask=m_p12)
        _, _, st_p48 = ffn_pad48(x_p48, valid_token_mask=m_p48)
        _, _, st_unm = ffn_unmasked(x_p48, valid_token_mask=None)

        assert st_base.block_hits is not None and st_p12.block_hits is not None and st_p48.block_hits is not None
        assert torch.equal(st_base.block_hits, st_p12.block_hits)
        assert torch.equal(st_base.block_hits, st_p48.block_hits)
        assert torch.equal(ffn_base.router_bias, ffn_pad12.router_bias)
        assert torch.equal(ffn_base.router_bias, ffn_pad48.router_bias)
        assert int(st_unm.block_hits.sum().item()) > int(st_base.block_hits.sum().item())

    # Without masking, 75% constant padding tokens visibly distort router_bias
    assert not torch.equal(ffn_base.router_bias, ffn_unmasked.router_bias)

    # Degenerate all-False mask must leave router_bias unchanged and produce finite outputs
    bias_before = ffn_pad12.router_bias.clone()
    out_empty, _, st_empty = ffn_pad12(x_p12, valid_token_mask=torch.zeros(2, 28, dtype=torch.bool))
    assert torch.isfinite(out_empty).all()
    assert int(st_empty.block_hits.sum().item()) == 0
    assert torch.equal(ffn_pad12.router_bias, bias_before)

    # 2. Full CPUNativeLM invariance across padding lengths (pad_id=0)
    if ffn_dispatch == "vectorized":
        model_a = CPUNativeLM(cfg).train()
        model_b = copy.deepcopy(model_a).train()
        model_c = copy.deepcopy(model_a).train()

        ids_valid = torch.randint(1, cfg.vocab_size, (2, 12))
        ids_pad10 = torch.cat([ids_valid, torch.zeros((2, 10), dtype=torch.long)], dim=1)
        mask_pad10 = ids_pad10 != 0
        ids_pad36 = torch.cat([ids_valid, torch.zeros((2, 36), dtype=torch.long)], dim=1)
        mask_pad36 = ids_pad36 != 0

        for _ in range(2):
            model_a(ids_valid, valid_token_mask=None)
            model_b(ids_pad10, valid_token_mask=mask_pad10)
            model_c(ids_pad36, valid_token_mask=mask_pad36)

        for blk_a, blk_b, blk_c in zip(model_a.blocks, model_b.blocks, model_c.blocks):
            assert isinstance(blk_a.ffn, SparseMicroBlockFFN)
            assert torch.equal(blk_a.ffn.router_bias, blk_b.ffn.router_bias)
            assert torch.equal(blk_a.ffn.router_bias, blk_c.ffn.router_bias)


def test_grad_checkpoint_with_valid_token_mask_forward_and_backward() -> None:
    """(c) `--grad-checkpoint` ON + `valid_token_mask` (and None) matches non-ckpt forward/backward & router_bias."""
    torch.manual_seed(99)
    cfg_nockpt = _mini_qwen3_cfg(
        gradient_checkpointing=False,
        load_balance_mode="bias",
        router_bias_gamma=0.05,
        bitlinear_alpha=1.0,
    )
    cfg_ckpt = copy.deepcopy(cfg_nockpt)
    cfg_ckpt.gradient_checkpointing = True

    # Build a Stage C-style batch with ~43% trailing padding (pad_id=0, y=-100)
    ids_valid = torch.randint(1, cfg_nockpt.vocab_size, (2, 16))
    ids_pad = torch.cat([ids_valid, torch.zeros((2, 12), dtype=torch.long)], dim=1)
    y_pad = torch.full((2, 28), -100, dtype=torch.long)
    y_pad[:, 6:16] = torch.randint(1, cfg_nockpt.vocab_size, (2, 10))
    valid_mask = (ids_pad != 0) | (y_pad != -100)

    # 1. Parity between grad_checkpoint=False and grad_checkpoint=True with valid_token_mask=Tensor
    m_ref = CPUNativeLM(cfg_nockpt).train()
    m_ckpt = copy.deepcopy(m_ref)
    m_ckpt.cfg.gradient_checkpointing = True
    m_ckpt.train()

    out_ref = m_ref(ids_pad, targets=y_pad, valid_token_mask=valid_mask)
    out_ckpt = m_ckpt(ids_pad, targets=y_pad, valid_token_mask=valid_mask)
    assert out_ref.loss is not None and out_ckpt.loss is not None
    assert torch.isfinite(out_ckpt.loss)
    assert float((out_ref.logits - out_ckpt.logits).abs().max().item()) < 1e-5
    assert float((out_ref.loss - out_ckpt.loss).abs().item()) < 1e-5

    out_ref.loss.backward()
    out_ckpt.loss.backward()

    for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_ckpt.named_parameters()):
        assert n1 == n2
        assert p2.grad is not None, f"grad_checkpoint missing grad on {n2}"
        assert torch.isfinite(p2.grad).all(), f"grad_checkpoint non-finite grad on {n2}"
        assert float((p1.grad - p2.grad).abs().max().item()) < 1e-4, f"grad mismatch on {n2}"

    for blk_ref, blk_ckpt in zip(m_ref.blocks, m_ckpt.blocks):
        assert isinstance(blk_ref.ffn, SparseMicroBlockFFN)
        assert isinstance(blk_ckpt.ffn, SparseMicroBlockFFN)
        assert torch.equal(blk_ref.ffn.router_bias, blk_ckpt.ffn.router_bias)

    # 2. Verify grad_checkpoint=True + valid_token_mask=None also works cleanly without error
    m_ckpt_none = copy.deepcopy(m_ref)
    m_ckpt_none.cfg.gradient_checkpointing = True
    m_ckpt_none.train()
    m_ckpt_none.zero_grad(set_to_none=True)
    out_none = m_ckpt_none(ids_valid, targets=ids_valid, valid_token_mask=None)
    assert out_none.loss is not None and torch.isfinite(out_none.loss)
    out_none.loss.backward()
    for name, p in m_ckpt_none.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"None-mask ckpt grad error on {name}"

    # 3. Verify grad_checkpoint=True + valid_token_mask is invariant to padding length
    m_ckpt_short = copy.deepcopy(m_ref)
    m_ckpt_short.cfg.gradient_checkpointing = True
    m_ckpt_short.train()
    m_ckpt_short.zero_grad(set_to_none=True)
    m_ckpt_long = copy.deepcopy(m_ckpt_short)

    y_short = y_pad[:, :16]
    out_s = m_ckpt_short(ids_valid, targets=y_short, valid_token_mask=torch.ones(2, 16, dtype=torch.bool))
    out_s.loss.backward()

    ids_extra_pad = torch.cat([ids_valid, torch.zeros((2, 24), dtype=torch.long)], dim=1)
    y_extra_pad = torch.cat([y_short, torch.full((2, 24), -100, dtype=torch.long)], dim=1)
    mask_extra = ids_extra_pad != 0
    out_l = m_ckpt_long(ids_extra_pad, targets=y_extra_pad, valid_token_mask=mask_extra)
    out_l.loss.backward()

    for blk_s, blk_l in zip(m_ckpt_short.blocks, m_ckpt_long.blocks):
        assert torch.equal(blk_s.ffn.router_bias, blk_l.ffn.router_bias)


def test_stage_c_kl_grad_zero_on_ignored_label_positions() -> None:
    """(d) Stage C `labels == -100` (prompt + padding) must receive strictly 0.0 KL gradient."""
    torch.manual_seed(2026)
    V_student = 256
    V_teacher = 320
    d_model = 128

    hf_teacher = _make_tiny_hf_qwen3_teacher(src_vocab=V_teacher, d_model=d_model, n_layers=2)
    synth_teacher = SyntheticQwen3Teacher(
        vocab_size=V_teacher,
        d_model=d_model,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=256,
    ).to(torch.bfloat16).eval()
    for p in synth_teacher.parameters():
        p.requires_grad_(False)

    vocab_idx = torch.randperm(V_teacher, generator=torch.Generator().manual_seed(13))[:V_student]
    sliced_head = ts._prepare_sliced_teacher_lm_head(hf_teacher, vocab_idx, vocab_size=V_student)
    assert sliced_head is not None

    # Prompt [0..7] -> -100, Assistant [8..15] -> active, Padding [16..23] -> pad_id=0 & -100
    x = torch.randint(1, V_student, (2, 24))
    x[:, 16:] = 0
    labels = torch.full((2, 24), -100, dtype=torch.long)
    labels[:, 8:16] = torch.randint(1, V_student, (2, 8))

    for teacher_obj, head_arg in [(hf_teacher, sliced_head), (synth_teacher, None)]:
        student_logits = torch.randn(2, 24, V_student, requires_grad=True)
        kl_loss, _ = ts.compute_online_teacher_kl(
            student_logits=student_logits,
            input_ids=x,
            teacher_model=teacher_obj,
            vocab_size=V_student,
            teacher_vocab_idx=vocab_idx,
            labels=labels,
            mask_ignored=True,
            need_hiddens=False,
            use_bf16=True,
            sliced_lm_head=head_arg,
        )
        assert torch.isfinite(kl_loss) and float(kl_loss.item()) > 0.0
        kl_loss.backward()

        grad = student_logits.grad
        assert grad is not None and torch.isfinite(grad).all()
        ignored_mask = labels == -100
        active_mask = labels != -100

        # Strictly ZERO gradient on EVERY prompt & padding token where labels == -100
        assert float(grad[ignored_mask].abs().max().item()) == 0.0
        # Strictly NON-ZERO gradient on assistant response tokens where labels != -100
        assert float(grad[active_mask].abs().sum().item()) > 0.0

    # Degenerate all-(-100) labels: zero KL loss & strictly zero gradient without RuntimeError
    student_logits_all_ign = torch.randn(2, 24, V_student, requires_grad=True)
    all_ignored = torch.full((2, 24), -100, dtype=torch.long)
    kl_zero, _ = ts.compute_online_teacher_kl(
        student_logits=student_logits_all_ign,
        input_ids=x,
        teacher_model=hf_teacher,
        vocab_size=V_student,
        teacher_vocab_idx=vocab_idx,
        labels=all_ignored,
        mask_ignored=True,
        need_hiddens=False,
        use_bf16=True,
        sliced_lm_head=sliced_head,
    )
    assert float(kl_zero.item()) == 0.0
    kl_zero.backward()
    assert student_logits_all_ign.grad is not None
    assert float(student_logits_all_ign.grad.abs().max().item()) == 0.0


def test_stage_c_sft_anti_collapse_options_wd_freeze_pkm_and_pkm_lr_mult(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """(e) Verify `--sft-weight-decay` (default 0.0), `--freeze-pkm`, `--pkm-lr-mult`, and full Stage C CLI."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    torch.manual_seed(77)
    cfg = _mini_qwen3_cfg(bitlinear_alpha=1.0, pkm_lr_mult=5.0)
    model = CPUNativeLM(cfg)

    # 1. Default Stage C pkm_lr_mult=1.0 & custom override via build_surgery_optimizer
    opt_c_default, _ = ts.build_surgery_optimizer(model, lr=1e-4, weight_decay=0.0, prefer_8bit=False, pkm_lr_mult=1.0)
    groups_by_name = {g["name"]: g for g in opt_c_default.param_groups}
    assert groups_by_name["decay"]["weight_decay"] == 0.0
    assert groups_by_name["pkm_values"]["lr_scale"] == pytest.approx(1.0)
    assert groups_by_name["pkm_values"]["lr"] == pytest.approx(1e-4)

    opt_b_default, _ = ts.build_surgery_optimizer(model, lr=1e-4, weight_decay=0.05, prefer_8bit=False)
    groups_b = {g["name"]: g for g in opt_b_default.param_groups}
    assert groups_b["decay"]["weight_decay"] == pytest.approx(0.05)
    assert groups_b["pkm_values"]["lr_scale"] == pytest.approx(5.0)

    # 2. `--freeze-pkm` freezes all PKM parameters & removes pkm_values from optimizer
    n_frozen = ts.freeze_pkm_parameters(model)
    assert n_frozen == 6  # q_proj.weight, keys1, keys2, log_temp, values.weight, gate
    pkm_mod = model.blocks[cfg.resolved_pkm_layer_idx].pkm_memory
    assert pkm_mod is not None
    assert all(not p.requires_grad for p in pkm_mod.parameters())
    opt_frozen, _ = ts.build_surgery_optimizer(model, lr=1e-4, weight_decay=0.0, prefer_8bit=False)
    assert "pkm_values" not in {g["name"] for g in opt_frozen.param_groups}
    pkm_param_ids = {id(p) for p in pkm_mod.parameters()}
    opt_param_ids = {id(p) for g in opt_frozen.param_groups for p in g["params"]}
    assert pkm_param_ids.isdisjoint(opt_param_ids)

    # 3. End-to-end Stage C CLI with --sft-jsonl, --freeze-pkm, --sft-weight-decay 0.0, --teacher-kl-weight 0.3, --grad-checkpoint
    vocab = {"<|endoftext|>": 0, "<|im_start|>": 1, "<|im_end|>": 2, "\n": 3, "user": 4, "assistant": 5, "hello": 6, "world": 7, "ok": 8, "fix": 9}
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<|endoftext|>"))
    tok.pre_tokenizer = Whitespace()
    tok_path = tmp_path / "mini_tok.json"
    tok.save(str(tok_path))

    sft_jsonl = tmp_path / "sft.jsonl"
    records = [
        {"messages": [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "ok fix world"}]},
        {"messages": [{"role": "user", "content": "world"}, {"role": "assistant", "content": "hello ok"}]},
    ]
    sft_jsonl.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    cfg_path = tmp_path / "mini_sft.yaml"
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump({"model": cfg.to_dict(), "train": {"seq_len": 24, "batch_size": 2, "lr": 1e-4, "weight_decay": 0.05}}, f)

    src_vocab = cfg.vocab_size + 32
    hf_teacher = _make_tiny_hf_qwen3_teacher(src_vocab=src_vocab, d_model=cfg.d_model, n_layers=cfg.n_layers)
    vmap_path = tmp_path / "sft_vmap.json"
    vmap_path.write_text(json.dumps({"new_to_old": list(range(cfg.vocab_size))}), encoding="utf-8")

    def _fake_load(ref: str, vp: Path | None, device: torch.device, use_bf16: bool):
        v_idx = torch.tensor(json.loads(vp.read_text())["new_to_old"], dtype=torch.long, device=device) if vp else None
        return hf_teacher.to(device), v_idx

    monkeypatch.setattr(ts, "_load_online_teacher", _fake_load)

    out_dir = tmp_path / "stage_c_out"
    rc = ts.main([
        "--config", str(cfg_path),
        "--base-arch", "qwen3",
        "--stage", "sft",
        "--sft-jsonl", str(sft_jsonl),
        "--tokenizer", str(tok_path),
        "--out-dir", str(out_dir),
        "--device", "cpu",
        "--dtype", "bf16",
        "--grad-checkpoint",
        "--sft-weight-decay", "0.0",
        "--freeze-pkm",
        "--teacher-model", "mock/qwen3-bf16",
        "--vocab-map", str(vmap_path),
        "--teacher-kl-weight", "0.3",
        "--max-steps", "2",
        "--batch-size", "2",
        "--seq-len", "24",
        "--log-interval", "1",
    ])
    assert rc == 0
    ckpt = torch.load(out_dir / "ckpt_sft.pt", map_location="cpu", weights_only=False)
    opt_groups = {g["name"]: g for g in ckpt["optimizer_state_dict"]["param_groups"]}
    assert opt_groups["decay"]["weight_decay"] == 0.0
    assert "pkm_values" not in opt_groups

    tel = [json.loads(line) for line in (out_dir / "telemetry_sft.jsonl").read_text().splitlines() if line.strip()]
    assert len(tel) == 2
    assert all(np.isfinite(r["loss"]) and r["kl"] > 0.0 for r in tel)

    # 4. Stage C CLI defaults (no --freeze-pkm, no --pkm-lr-mult, no --sft-weight-decay) -> wd=0.0 & pkm_lr_mult=1.0
    out_dir_def = tmp_path / "stage_c_defaults"
    rc_def = ts.main([
        "--config", str(cfg_path),
        "--base-arch", "qwen3",
        "--stage", "sft",
        "--sft-jsonl", str(sft_jsonl),
        "--tokenizer", str(tok_path),
        "--out-dir", str(out_dir_def),
        "--device", "cpu",
        "--dtype", "fp32",
        "--no-grad-ckpt",
        "--max-steps", "1",
        "--batch-size", "2",
        "--seq-len", "24",
    ])
    assert rc_def == 0
    ckpt_def = torch.load(out_dir_def / "ckpt_sft.pt", map_location="cpu", weights_only=False)
    opt_def = {g["name"]: g for g in ckpt_def["optimizer_state_dict"]["param_groups"]}
    assert opt_def["decay"]["weight_decay"] == 0.0
    assert opt_def["pkm_values"]["lr_scale"] == pytest.approx(1.0)

    # 5. Guard: --teacher-kl-weight > 0 without --teacher-model must raise ValueError
    with pytest.raises(ValueError, match="requires --teacher-model"):
        ts.main([
            "--config", str(cfg_path),
            "--base-arch", "qwen3",
            "--stage", "sft",
            "--sft-jsonl", str(sft_jsonl),
            "--tokenizer", str(tok_path),
            "--out-dir", str(tmp_path / "stage_c_err"),
            "--device", "cpu",
            "--teacher-kl-weight", "0.2",
            "--max-steps", "1",
        ])
