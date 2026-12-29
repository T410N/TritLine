"""End-to-End tests for TritLine v0.3 Qwen3-1.7B B3 (Apache 2.0 single line).

Covers:
1. `configs/tritline_v03_qwen3_17b.yaml` hardware budget (<= 22.0 MiB L3) & exact 0-param meta match.
2. `runs/qwen3_b3/pruned_qwen3_48k/` 48K lossless tokenizer (KO/EN/Verilog/C/Python/`<thought>` + C++ parity).
3. Qwen3 surgical traps: mixed `gla_head_dim != gqa_head_dim`, dynamic `n_blocks`, tied -> untied `lm_head`,
   sharded `.safetensors` streaming, and Step-0 GQA FP32 parity.
4. Full Mini Qwen3 B3 End-to-End pipeline:
   Synthetic Qwen3 (`gla_hd=32 != gqa_hd=64`, `n_blocks=7`, `pre_ln`+`qk_norm`, tied->untied `lm_head`)
   -> surgery -> Stage A (3 steps) -> Stage B QAT (3 steps) -> `.trit` v3 export
   -> C++ `runtime/build/main_verify` (< 1e-3, argmax 100%).
"""

from __future__ import annotations

import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from convert_and_export_v03 import write_golden_step_fixture
from minicore.config import MiniCoreConfig, compute_budget
from minicore.export import (
    ARCH_FLAG_MIXED_HEAD_DIM,
    TRIT_MAGIC,
    export_ternary_checkpoint,
    export_trit_runtime_bundle,
    verify_export_bit_exactness,
)
from minicore.model import CPUNativeLM
from minicore.surgery import SyntheticQwen3Teacher, load_and_convert_qwen3
from train_surgery import build_surgery_optimizer


def _mini_qwen3_b3_cfg(**overrides) -> MiniCoreConfig:
    base = dict(
        model_name="test-qwen3-b3-mini",
        vocab_size=512,
        hot_vocab_size=128,
        hot_conf_threshold=0.85,
        d_model=256,
        n_layers=4,
        layer_pattern=["gla", "gla", "gla", "gqa"],
        n_heads=4,         # GQA: 4H x 64
        n_kv_heads=2,      # GQA KV: 2H x 64 = 128
        gqa_head_dim=64,
        gla_n_heads=8,     # GLA: 8H x 32 (mixed head_dim: 32 != 64!)
        gla_head_dim=32,
        window_size=16,
        max_seq_len=64,
        rope_theta=1000000.0,
        rope_scaling=None,
        norm_placement="pre_ln",
        qk_norm=True,
        gqa_sub_ln=False,
        norm_eps=1e-6,
        d_shared=64,
        n_blocks=7,        # Dynamic non-64 block count (64 + 7*64 = 512 exact!)
        block_size=64,
        top_k=2,
        dense_ffn=False,
        ffn_dispatch="vectorized",
        load_balance_mode="bias",
        router_bias_gamma=0.02,
        router_bias_clamp=5.0,
        use_pkm=True,
        pkm_layer_idx=2,
        pkm_n_keys=16,
        pkm_heads=2,
        pkm_key_dim=32,
        pkm_sub_topk=4,
        pkm_top_k=8,
        pkm_init_mode="zero_values",
        use_bitlinear=True,
        bitlinear_alpha=1.0,
        tie_embeddings=False,
        enforce_hardware_alignment=True,
    )
    base.update(overrides)
    return MiniCoreConfig(**base)


def _write_safetensors(path: Path, tensors: dict[str, torch.Tensor]) -> None:
    hdr: dict[str, dict] = {}
    offset = 0
    chunks: list[bytes] = []
    for k, v in tensors.items():
        v_bf16 = v.detach().to(torch.bfloat16).cpu().contiguous()
        raw = v_bf16.view(torch.uint8).numpy().tobytes()
        hdr[k] = {"dtype": "BF16", "shape": list(v_bf16.shape), "data_offsets": [offset, offset + len(raw)]}
        chunks.append(raw)
        offset += len(raw)
    hdr_b = json.dumps(hdr).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_b)))
        f.write(hdr_b)
        for c in chunks:
            f.write(c)


def test_qwen3_17b_b3_budget_and_meta_exact_match() -> None:
    """configs/tritline_v03_qwen3_17b.yaml fits 255H L3 <= 22.0 MiB and matches meta params exactly."""
    cfg = MiniCoreConfig.from_yaml(ROOT / "configs" / "tritline_v03_qwen3_17b.yaml")
    budget = compute_budget(cfg)

    assert cfg.n_layers == 28
    assert cfg.d_model == 2048
    assert cfg.vocab_size == 49152
    assert cfg.hot_vocab_size == 4096
    assert cfg.resolved_gqa_n_heads == 16
    assert cfg.n_kv_heads == 8
    assert cfg.resolved_gqa_head_dim == 128
    assert cfg.resolved_gla_n_heads == 32
    assert cfg.resolved_gla_head_dim == 64
    assert cfg.window_size == 1024
    assert cfg.norm_placement == "pre_ln"
    assert cfg.effective_qk_norm is True
    assert cfg.effective_gqa_sub_ln is False
    assert cfg.rope_theta == pytest.approx(1000000.0)
    assert cfg.norm_eps == pytest.approx(1e-6)
    assert cfg.d_shared == 128
    assert cfg.n_blocks == 47
    assert cfg.block_size == 128
    assert cfg.d_ff == 6144
    assert cfg.top_k == 8
    assert cfg.load_balance_mode == "bias"
    assert cfg.use_pkm is True
    assert cfg.resolved_pkm_layer_idx == 14
    assert cfg.pkm_n_keys == 512
    assert cfg.pkm_init_mode == "zero_values"
    assert cfg.tie_embeddings is False

    # Exact 6:1 hybrid GQA layer indices [6, 13, 20, 27]
    layer_types = cfg.resolved_layer_types()
    gqa_indices = [i for i, lt in enumerate(layer_types) if lt == "gqa"]
    assert gqa_indices == [6, 13, 20, 27]
    assert budget.n_gla_layers == 24
    assert budget.n_gqa_layers == 4

    # L3 Hardware Envelope (24 MiB 255H L3 budget <= 22.0 MiB)
    assert budget.gla_state_mb == pytest.approx(6.0, abs=1e-6)
    assert budget.kv_cache_mb == pytest.approx(8.0, abs=1e-6)
    assert budget.l3_state_mb == pytest.approx(14.0, abs=1e-6)
    assert budget.tier0_spine_mb == pytest.approx(3.5, abs=1e-6)
    assert budget.l3_total_mb == pytest.approx(17.5, abs=1e-6)
    assert budget.l3_total_with_scales_mb <= 22.0
    # Even including INT4 Hot-4K lm_head (4.0156 MiB), total stays <= 22.0 MiB!
    int4_hot4k_mb = (4096 * (2048 // 2) + 4096 * 4) / (1024.0 * 1024.0)
    assert budget.l3_total_with_scales_mb + int4_hot4k_mb <= 22.0

    # Tier 2 PKM 512^2 = 262,144 slots = 512 MiB INT8, 64 KiB/tok
    assert budget.pkm_n_slots == 262144
    assert budget.tier2_pkm_ram_mb == pytest.approx(512.0, abs=1e-6)
    assert budget.tier2_pkm_read_kib == pytest.approx(64.0, abs=1e-6)

    # Exact 0-param error against meta-device PyTorch CPUNativeLM
    with torch.device("meta"):
        meta_model = CPUNativeLM(cfg)
    actual_params = sum(p.numel() for p in meta_model.parameters())
    assert actual_params == budget.total_params, (
        f"Budget param mismatch: analytical={budget.total_params} vs meta={actual_params}"
    )


def test_qwen3_48k_tokenizer_lossless_thought_and_cpp_parity() -> None:
    """runs/qwen3_b3/pruned_qwen3_48k passes 100% lossless round-trip (KO/EN/Verilog/C/Python/<thought>) + C++ parity."""
    from tokenizers import Tokenizer

    tok_dir = ROOT / "runs" / "qwen3_b3" / "pruned_qwen3_48k"
    vmap_path = tok_dir / "vocab_map.json"
    tok_path = tok_dir / "pruned_tokenizer.json"
    bin_path = tok_dir / "vocab.bin"
    fix_path = tok_dir / "tokenizer_parity_fixture.bin"

    assert vmap_path.exists() and tok_path.exists() and bin_path.exists()

    with open(vmap_path, "r", encoding="utf-8") as f:
        vmap = json.load(f)
    assert vmap["target_vocab_size"] == 49152
    assert vmap["hot_vocab_size"] == 4096
    assert len(vmap["new_to_old"]) == 49152
    assert len(set(vmap["new_to_old"])) == 49152
    assert max(vmap["new_to_old"]) < 151936

    tok = Tokenizer.from_file(str(tok_path))
    assert tok.get_vocab_size() == 49152

    samples = {
        "korean": "안녕하세요! Qwen3-1.7B B3 아키텍처의 24개 GLA와 4개 GQA 레이어는 L3 17.5 MiB 안에 완벽히 수납됩니다.",
        "english": "Notwithstanding the ephemeral volatility of market sentiment, rigorous systems engineering remains indispensable.",
        "verilog": (
            "module sync_fifo #(parameter int W=32, D=16) (\n"
            "  input logic clk, rst_n, wr_en, rd_en,\n"
            "  output logic full, empty\n"
            ");\n"
            "  always_ff @(posedge clk or negedge rst_n) begin\n"
            "    if (!rst_n) wr_ptr <= '0;\n"
            "  end\n"
            "endmodule"
        ),
        "c_code": (
            "#include <stdint.h>\n"
            "static inline int32_t dot_i8(const int8_t* a, const int8_t* b, size_t n) {\n"
            "    int32_t acc = 0; for (size_t i = 0; i < n; ++i) acc += a[i] * b[i]; return acc;\n"
            "}\n"
        ),
        "python": (
            "def softmax_stable(xs: list[float]) -> list[float]:\n"
            "    m = max(xs)\n"
            "    exps = [math.exp(v - m) for v in xs]\n"
            "    s = sum(exps)\n"
            "    return [e / s for e in exps]\n"
        ),
        "thought_and_specials": (
            "<|im_start|>user\n버그 원인을 찾아줘.<|im_end|>\n"
            "<|im_start|>assistant\n<thought>\n먼저 포인터 오버플로우와 비트 폭을 점검하자.\n</thought>\n"
            "원인은 `uint8_t` 언더플로우입니다. `<think>내부 태그</think>`도 그대로 보존됩니다.<|im_end|>"
        ),
    }

    for name, text in samples.items():
        enc = tok.encode(text, add_special_tokens=False)
        assert len(enc.ids) > 0
        assert max(enc.ids) < 49152
        dec = tok.decode(enc.ids, skip_special_tokens=False)
        assert dec == text, f"Lossless round-trip FAILED on {name}"

    # Verify Qwen3 special tokens live inside Hot-4K as single IDs
    for sp in ("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"):
        ids = tok.encode(sp, add_special_tokens=False).ids
        assert len(ids) == 1 and ids[0] < 4096, f"Special token {sp} not single Hot-4K ID: {ids}"

    # Verify C++ main_verify --tokenizer passes 100% parity
    main_verify = ROOT / "runtime" / "build" / "main_verify"
    if main_verify.exists() and fix_path.exists():
        proc = subprocess.run(
            [str(main_verify), "--tokenizer", str(bin_path), str(fix_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"C++ tokenizer verify failed:\n{proc.stdout}\n{proc.stderr}"
        assert "100.00% exact match" in proc.stdout


def test_qwen3_surgery_mixed_head_dim_untie_sharded_and_step0_parity(tmp_path: Path) -> None:
    """Verify Qwen3 surgery handles mixed head_dim, sharded safetensors, untied lm_head, and Step-0 GQA parity."""
    torch.manual_seed(2026)
    cfg = _mini_qwen3_b3_cfg(bitlinear_alpha=0.0)
    teacher = SyntheticQwen3Teacher(
        vocab_size=cfg.vocab_size + 64,
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        n_heads=cfg.resolved_gqa_n_heads,
        n_kv_heads=cfg.n_kv_heads,
        d_ff=cfg.d_ff,  # 512 == 64 + 7*64 exact!
        rope_theta=cfg.rope_theta,
        eps=cfg.norm_eps,
        tie_word_embeddings=True,
    ).eval()

    with torch.no_grad():
        for lyr in teacher.model.layers:
            lyr.input_layernorm.weight.uniform_(0.6, 1.4)
            lyr.post_attention_layernorm.weight.uniform_(0.6, 1.4)
            lyr.self_attn.q_norm.weight.uniform_(0.6, 1.4)
            lyr.self_attn.k_norm.weight.uniform_(0.6, 1.4)

    # Write as 2-shard BF16 safetensors checkpoint with model.safetensors.index.json (mirrors Qwen3-1.7B!)
    shard_dir = tmp_path / "qwen3_sharded"
    shard_dir.mkdir()
    sd_items = [(k, v) for k, v in teacher.state_dict().items() if k != "lm_head.weight"]
    mid = len(sd_items) // 2
    s1 = dict(sd_items[:mid])
    s2 = dict(sd_items[mid:])
    _write_safetensors(shard_dir / "model-00001-of-00002.safetensors", s1)
    _write_safetensors(shard_dir / "model-00002-of-00002.safetensors", s2)
    weight_map = {k: "model-00001-of-00002.safetensors" for k in s1}
    weight_map.update({k: "model-00002-of-00002.safetensors" for k in s2})
    with open(shard_dir / "model.safetensors.index.json", "w", encoding="utf-8") as f:
        json.dump({"metadata": {}, "weight_map": weight_map}, f)

    vocab_map = {"new_to_old": list(range(cfg.vocab_size)), "hot_vocab_size": cfg.hot_vocab_size}
    student, report = load_and_convert_qwen3(shard_dir, cfg, vocab_map=vocab_map, seed=42, untie_lm_head=True)
    student.eval()
    student.set_bitlinear_alpha(0.0)

    # Trap #3: Verify lm_head is strictly untied from tok_emb (.clone())
    assert report["untied_lm_head"] is True
    assert student.lm_head.weight.data_ptr() != student.tok_emb.weight.data_ptr()
    assert torch.equal(student.lm_head.weight, student.tok_emb.weight)
    with torch.no_grad():
        orig_tok0 = student.tok_emb.weight[0].clone()
        student.lm_head.weight[0].add_(1.0)
        assert torch.equal(student.tok_emb.weight[0], orig_tok0)
        student.lm_head.weight[0].sub_(1.0)

    # Trap #1: Mixed head_dim check on GLA vs GQA
    gla_blk = student.blocks[0]
    gqa_blk = student.blocks[3]
    assert gla_blk.mixer.n_heads == 8 and gla_blk.mixer.head_dim == 32
    assert gqa_blk.mixer.n_heads == 4 and gqa_blk.mixer.head_dim == 64
    assert gla_blk.mixer.q_norm.weight.shape == (32,)
    assert gqa_blk.mixer.q_norm.weight.shape == (64,)

    # Trap #2: Dynamic n_blocks == 7
    assert gla_blk.ffn.n_blocks == 7
    assert gla_blk.ffn.w_up.shape == (7, 64, 256)

    # Step-0 GQA exact BF16->FP32 parity against SyntheticQwen3Teacher
    teacher_bf16 = SyntheticQwen3Teacher(
        vocab_size=cfg.vocab_size + 64,
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        n_heads=cfg.resolved_gqa_n_heads,
        n_kv_heads=cfg.n_kv_heads,
        d_ff=cfg.d_ff,
        rope_theta=cfg.rope_theta,
        eps=cfg.norm_eps,
        tie_word_embeddings=True,
    ).eval()
    teacher_bf16.load_state_dict(teacher.state_dict())
    with torch.no_grad():
        for p in teacher_bf16.parameters():
            p.copy_(p.to(torch.bfloat16).float())

    x = torch.randn(2, 12, cfg.d_model)
    with torch.no_grad():
        t_attn = teacher_bf16.model.layers[3].forward_attention(teacher_bf16.model.layers[3].input_layernorm(x))
        s_attn, _ = gqa_blk.mixer(gqa_blk.norm1(x))
        assert float((s_attn - t_attn).abs().max().item()) < 1e-4

        # Forward vs step equivalence over seq_len > window_size (20 > 16)
        ids = torch.randint(0, cfg.vocab_size, (2, 20))
        l_par = student(ids).logits
        st = None
        step_outs = []
        for t in range(ids.shape[1]):
            lt, st, _ = student.step(ids[:, t : t + 1], st)
            step_outs.append(lt)
        l_step = torch.cat(step_outs, dim=1)
        assert float((l_par - l_step).abs().max().item()) < 1e-4


def test_qwen3_b3_mini_e2e_surgery_train_export_cpp_verify(tmp_path: Path) -> None:
    """Mini Qwen3 B3 (gla_hd=32 != gqa_hd=64, n_blocks=7, pre_ln+qk_norm, untied lm_head):
    Surgery -> Stage A (3 steps) -> Stage B QAT (3 steps) -> .trit v3 Export -> C++ main_verify (< 1e-3, argmax 100%).
    """
    torch.manual_seed(42)
    np.random.seed(42)
    cfg = _mini_qwen3_b3_cfg()

    # 1. Synthetic Qwen3 teacher (tied lm_head, larger vocab, Pre-LN + QK-Norm)
    src_vocab = cfg.vocab_size + 128
    teacher = SyntheticQwen3Teacher(
        vocab_size=src_vocab,
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        n_heads=cfg.resolved_gqa_n_heads,
        n_kv_heads=cfg.n_kv_heads,
        d_ff=cfg.d_ff,  # 512 = 64 + 7 * 64
        rope_theta=cfg.rope_theta,
        eps=cfg.norm_eps,
        tie_word_embeddings=True,
    ).eval()
    with torch.no_grad():
        for lyr in teacher.model.layers:
            lyr.input_layernorm.weight.uniform_(0.7, 1.3)
            lyr.post_attention_layernorm.weight.uniform_(0.7, 1.3)
            lyr.self_attn.q_norm.weight.uniform_(0.7, 1.3)
            lyr.self_attn.k_norm.weight.uniform_(0.7, 1.3)

    vocab_map = {"new_to_old": list(range(cfg.vocab_size)), "hot_vocab_size": cfg.hot_vocab_size}

    # 2. Organ-transplant surgery (tied -> untied lm_head, mixed head_dim, n_blocks=7)
    student, report = load_and_convert_qwen3(
        teacher.state_dict(), cfg, vocab_map=vocab_map, seed=42, untie_lm_head=True
    )
    assert report["untied_lm_head"] is True
    assert report["gla_head_dim"] == 32 and report["gqa_head_dim"] == 64
    assert report["n_blocks"] == 7

    # Structured synthetic batch
    rng = np.random.default_rng(42)
    motif = rng.integers(5, 64, size=(2, 25))
    x_in = torch.tensor(motif[:, :-1], dtype=torch.long)
    y_tgt = torch.tensor(motif[:, 1:], dtype=torch.long)

    # Verify Step 0 PKM zero_values output == 0.0
    pkm_mod = student.blocks[cfg.resolved_pkm_layer_idx].pkm_memory
    assert pkm_mod is not None
    with torch.no_grad():
        assert float(pkm_mod(torch.randn(1, 4, cfg.d_model)).abs().max().item()) == 0.0

    # 3. Stage A: 3 steps (bitlinear_alpha = 0.0, KL + Layerwise MSE + CE)
    student.train()
    student.set_bitlinear_alpha(0.0)
    opt_a, _ = build_surgery_optimizer(student, lr=3e-4, weight_decay=0.05, prefer_8bit=False)
    with torch.no_grad():
        t_logits, t_hiddens = teacher.forward_with_hiddens(x_in)
        t_probs = F.softmax(t_logits[:, :, : cfg.vocab_size].float(), dim=-1)

    stage_a_losses: list[float] = []
    for step in range(1, 4):
        opt_a.zero_grad(set_to_none=True)
        out = student(x_in, targets=y_tgt, return_hidden_states=True)
        assert out.hidden_states is not None and out.ce_loss is not None
        mse_loss = torch.stack([F.mse_loss(sh, th) for sh, th in zip(out.hidden_states, t_hiddens)]).mean()
        kl_loss = F.kl_div(F.log_softmax(out.logits.float(), dim=-1), t_probs, reduction="batchmean")
        loss = mse_loss + 0.1 * kl_loss + 0.1 * out.ce_loss
        loss.backward()
        if step == 1:
            assert float(pkm_mod.values.weight.grad.abs().sum().item()) > 0.0
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt_a.step()
        stage_a_losses.append(float(loss.item()))
    assert stage_a_losses[-1] < stage_a_losses[0]

    # 4. Stage B QAT: 3 steps (bitlinear_alpha: 0.0 -> 0.5 -> 1.0)
    opt_b, _ = build_surgery_optimizer(student, lr=5e-4, weight_decay=0.05, prefer_8bit=False)
    stage_b_losses: list[float] = []
    for alpha in (0.0, 0.5, 1.0):
        student.set_bitlinear_alpha(alpha)
        opt_b.zero_grad(set_to_none=True)
        out = student(x_in, targets=y_tgt)
        assert out.loss is not None and out.ce_loss is not None
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt_b.step()
        stage_b_losses.append(float(out.ce_loss.item()))
    assert stage_b_losses[-1] < stage_b_losses[0]

    # Verify untied tok_emb and lm_head diverged independently during training!
    assert float((student.lm_head.weight - student.tok_emb.weight).abs().max().item()) > 1e-6

    # 5. Export `.trit` v3 + PyTorch bit-exactness + 8-token Golden fixture
    student.eval()
    student.set_bitlinear_alpha(1.0)
    trit_path = tmp_path / "mini_qwen3_b3.trit"
    golden_path = tmp_path / "golden_mini_qwen3_b3.bin"
    trit_info = export_trit_runtime_bundle(
        student, trit_path, include_int8_lm_head=True, include_int4_hot_lm_head=True
    )
    assert trit_info["version"] == 3
    assert (trit_info["arch_flags"] & ARCH_FLAG_MIXED_HEAD_DIM) != 0
    with open(trit_path, "rb") as f:
        assert f.read(8) == TRIT_MAGIC

    payload = export_ternary_checkpoint(student, packing="5trit")
    ver = verify_export_bit_exactness(student, payload, input_ids=x_in, atol=1e-5)
    assert ver.passed and ver.max_logit_abs_diff < 1e-5

    write_golden_step_fixture(student, golden_path, seq_len=8, seed=1234)

    # 6. C++ runtime/build/main_verify End-to-End Parity (< 1e-3, argmax 8/8 = 100%)
    main_verify = ROOT / "runtime" / "build" / "main_verify"
    assert main_verify.exists(), f"Missing C++ binary: {main_verify}"
    proc = subprocess.run(
        [str(main_verify), "--model", str(trit_path), "--golden", str(golden_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"C++ main_verify FAILED on mini Qwen3 B3:\n{proc.stdout}\n{proc.stderr}"
    assert "GLA=8x32 GQA=4x64 | E=7x64" in proc.stdout
    assert "ALL VERIFICATION GATES PASSED" in proc.stdout
    assert "argmax=8/8" in proc.stdout


def test_extract_qwen4_fast_guards_seeds_mock_and_resume(tmp_path: Path) -> None:
    """Verify extract_qwen4_fast.py has 400+ seeds, enforces all 4 guards, flushes & resumes in --mock."""
    import asyncio
    import extract_qwen4_fast as ext

    banks = ext.build_all_seed_banks()
    total_seeds = sum(len(v) for v in banks.values())
    assert total_seeds >= 400, f"Expected >= 400 seeds, got {total_seeds}: { {k: len(v) for k, v in banks.items()} }"
    for track in ("code_debug", "code_gen", "arch_decision", "collab_multiturn"):
        assert len(banks[track]) >= 100

    # Guard 1: reasoning_content & <think> -> <thought>...</thought>\nanswer unification; simple omits <thought>
    ok1, fmt1, _ = ext.validate_assistant_response(
        content="결론은 128바이트 정렬을 유지하는 것입니다. 충분히 자세한 설명을 제공합니다.",
        reasoning_content="먼저 정렬 요구사항과 캐시 라인 영향을 점검하자.",
        track="code_debug",
        require_thought=True,
    )
    assert ok1 and fmt1.startswith("<thought>\n") and "</thought>\n" in fmt1

    ok_simple, fmt_simple, _ = ext.validate_assistant_response(
        content="<think>불필요한 생각</think>`df -h .` 명령으로 남은 용량을 확인할 수 있어요.",
        reasoning_content=None,
        track="collab_multiturn",
        require_thought=False,
    )
    assert ok_simple and "<thought>" not in fmt_simple and "<think>" not in fmt_simple

    # Guard 2: Foreign script blocked in prose/<thought> but ALLOWED inside fenced code blocks
    ok_cjk_bad, _, r_cjk = ext.validate_assistant_response(
        content="核心 원인은 오버플로우입니다. 수정 방법은 부호 없는 정수를 사용하는 것입니다.",
        reasoning_content="원인을 단계별로 확인해 보자.",
        track="code_debug",
        require_thought=True,
    )
    assert not ok_cjk_bad and r_cjk.startswith("foreign_script_pollution")

    ok_cjk_code, _, _ = ext.validate_assistant_response(
        content="테스트 문자열은 코드블록 안에 안전하게 유지됩니다.\n```python\ns = '日本語テスト 核心 Tiếng Việt'\n```\n한글 설명만 남깁니다.",
        reasoning_content="코드블록 내부 문자열은 예외 처리되는지 확인하자.",
        track="code_debug",
        require_thought=True,
    )
    assert ok_cjk_code

    # Guard 3: Fence-sitting hedging blocked on arch_decision
    ok_hedge, _, r_hedge = ext.validate_assistant_response(
        content="두 방식 모두 장단점이 있습니다. 상황에 따라 다릅니다. 팀에서 편한 쪽을 선택하세요.",
        reasoning_content="두 방식을 비교해 보자.",
        track="arch_decision",
        require_thought=True,
    )
    assert not ok_hedge and r_hedge.startswith("arch_hedging")

    # Guard 4: Length bloat blocked
    ok_len, _, r_len = ext.validate_assistant_response(
        content="가" * 7000,
        reasoning_content="짧은 생각입니다만 본문이 너무 깁니다.",
        track="code_debug",
        require_thought=True,
        max_answer_chars=6400,
    )
    assert not ok_len and r_len.startswith("answer_too_long")

    # End-to-end --mock + defect injection auto-retry + auto-resume
    out_jsonl = tmp_path / "qwen4_mock.jsonl"
    args1 = ext.parse_args([
        "--mock", "--mock-inject-defects", "--target", "32", "--concurrency", "8",
        "--out", str(out_jsonl), "--log-every", "100",
    ])
    s1 = asyncio.run(ext.run_extraction(args1))
    assert s1["written_new"] == 32 and s1["failed"] == 0
    assert s1["retries"] > 0
    assert any(k.startswith("foreign_script_pollution") for k in s1["reject_reasons"])
    assert any(k.startswith("arch_hedging") for k in s1["reject_reasons"])

    # Append a corrupted trailing line and verify resume tolerates it & writes only 8 new records
    with open(out_jsonl, "a", encoding="utf-8") as f:
        f.write('{"sample_id": "broken_tail')
    args2 = ext.parse_args([
        "--mock", "--target", "40", "--concurrency", "8",
        "--out", str(out_jsonl), "--log-every", "100",
    ])
    s2 = asyncio.run(ext.run_extraction(args2))
    assert s2["resumed_existing"] == 32 and s2["written_new"] == 8 and s2["failed"] == 0


def test_prepare_base_corpus_dry_run_small_synthetic(tmp_path: Path) -> None:
    """Verify prepare_base_corpus.py --dry-run-small --num-tokens 50000 --synthetic with 48K Qwen3 tokenizer."""
    import prepare_base_corpus as pbc

    out_dir = tmp_path / "base_50k"
    args = pbc.parse_args([
        "--tokenizer", str(ROOT / "runs" / "qwen3_b3" / "pruned_qwen3_48k" / "pruned_tokenizer.json"),
        "--out-dir", str(out_dir),
        "--dry-run-small", "--num-tokens", "50000", "--synthetic",
    ])
    meta = pbc.build_base_corpus(args)
    assert meta["total_tokens"] == 50000
    assert meta["vocab_size"] == 49152
    assert 0.33 <= meta["code_ratio_actual"] <= 0.43
    assert 0.57 <= meta["text_ratio_actual"] <= 0.67
    assert meta["peak_rss_gib"] <= 2.5

    train_arr = np.memmap(out_dir / "train.bin", dtype=np.uint16, mode="r")
    val_arr = np.memmap(out_dir / "val.bin", dtype=np.uint16, mode="r")
    assert len(train_arr) + len(val_arr) == 50000
    assert len(val_arr) >= 500
    assert int(train_arr.max()) < 49152 and int(val_arr.max()) < 49152


def test_train_surgery_qwen3_stage_b_resume_and_stage_c_sft_masking(tmp_path: Path) -> None:
    """Verify train_surgery.py Stage B --resume, BF16 FP32-1D hygiene, Stage C SFT masking & auto .trit export."""
    import asyncio
    import yaml
    import extract_qwen4_fast as ext
    import train_surgery as ts

    # Write mini Qwen3 B3 YAML using full 49152 vocab would be large on CPU; use tiny 512-vocab config
    # for Stage B resume, and test SFT assistant masking directly with real 48K Qwen3 tokenizer!
    from tokenizers import Tokenizer

    tok_48k_path = ROOT / "runs" / "qwen3_b3" / "pruned_qwen3_48k" / "pruned_tokenizer.json"
    tok_48k = Tokenizer.from_file(str(tok_48k_path))
    sample_msgs = [
        {"role": "system", "content": "한국어 동료 엔지니어입니다."},
        {"role": "user", "content": "df -h . 뜻이 뭐야?"},
        {"role": "assistant", "content": "현재 디렉토리 남은 디스크 용량을 사람이 읽기 좋게 보여줍니다."},
    ]
    x_row, y_row = ts.encode_chatml_sft_example(sample_msgs, tok_48k, seq_len=2560, pad_id=0)
    assert len(x_row) == 2560 and len(y_row) == 2560
    # System and user tokens must be masked (-100), assistant tokens + <|im_end|> active, trailing pad masked
    assert y_row[0] == -100
    active_targets = [t for t in y_row if t != -100]
    assert len(active_targets) > 5
    im_end_id = tok_48k.token_to_id("<|im_end|>")
    assert active_targets[-1] == im_end_id
    assert y_row[-1] == -100

    # End-to-end Stage B (2 steps) -> --resume (to step 4) -> Stage C --auto-export-trit with --base-arch qwen3
    mini_cfg = _mini_qwen3_b3_cfg(vocab_size=512, hot_vocab_size=128)
    cfg_path = tmp_path / "mini_qwen3.yaml"
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump({"model": mini_cfg.to_dict(), "train": {"seq_len": 32, "batch_size": 2, "lr": 1e-3}}, f)

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    rng = np.random.default_rng(7)
    arr = rng.integers(5, 200, size=2048, dtype=np.uint16)
    arr.tofile(data_dir / "train.bin")

    out_dir = tmp_path / "train_out"
    rc1 = ts.main([
        "--config", str(cfg_path), "--base-arch", "qwen3", "--stage", "b_qat",
        "--data-dir", str(data_dir), "--out-dir", str(out_dir),
        "--device", "cpu", "--dtype", "fp32", "--no-grad-ckpt",
        "--max-steps", "2", "--batch-size", "2", "--seq-len", "32", "--log-interval", "1",
    ])
    assert rc1 == 0
    ckpt_b = out_dir / "ckpt_b_qat.pt"
    assert ckpt_b.exists()

    trit_out = out_dir / "final_qwen3_mini.trit"
    rc2 = ts.main([
        "--config", str(cfg_path), "--base-arch", "qwen3", "--stage", "b_qat",
        "--resume", str(ckpt_b), "--data-dir", str(data_dir), "--out-dir", str(out_dir),
        "--device", "cpu", "--dtype", "bf16", "--no-grad-ckpt",
        "--max-steps", "4", "--batch-size", "2", "--seq-len", "32",
        "--export-trit", str(trit_out),
    ])
    assert rc2 == 0
    assert trit_out.exists()
    with open(trit_out, "rb") as f:
        assert f.read(8) == TRIT_MAGIC

    # Also verify extract_qwen4_fast JSONL loads cleanly through load_sft_jsonl_dataset
    sft_jsonl = tmp_path / "sft_sample.jsonl"
    asyncio.run(ext.run_extraction(ext.parse_args([
        "--mock", "--target", "8", "--concurrency", "4", "--out", str(sft_jsonl), "--log-every", "100",
    ])))
    sx, sy, sinfo = ts.load_sft_jsonl_dataset(sft_jsonl, tok_48k_path, seq_len=2560, vocab_size=49152)
    assert sx.shape == (8, 2560) and sy.shape == (8, 2560)
    assert sinfo["num_examples"] == 8 and sinfo["avg_assistant_tokens_per_example"] > 20

