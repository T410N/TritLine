"""Tests for MiniCore-v0.2 3-Tier CPU Memory Hierarchy (Spine, Loss-Free Bias, PKM, Export)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

from minicore.config import MiniCoreConfig, compute_budget
from minicore.export import export_ternary_checkpoint, verify_export_bit_exactness
from minicore.ffn import SparseMicroBlockFFN
from minicore.model import CPUNativeLM
from minicore.pkm import ProductKeyMemory

ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = ROOT / "configs"


def _small_v02_cfg(**overrides) -> MiniCoreConfig:
    defaults = dict(
        model_name="test-v02-small",
        vocab_size=256,
        d_model=128,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        window_size=12,
        max_seq_len=128,
        layer_pattern=["gla", "gla", "gla", "gqa"],
        d_shared=64,
        n_blocks=8,
        block_size=64,
        top_k=2,
        load_balance_mode="bias",
        router_bias_gamma=0.1,
        aux_loss_coef=0.0,
        use_pkm=True,
        pkm_layer_idx=2,
        pkm_n_keys=16,
        pkm_heads=2,
        pkm_key_dim=32,
        pkm_sub_topk=4,
        pkm_top_k=8,
        pkm_lr_mult=5.0,
        use_bitlinear=True,
        enforce_hardware_alignment=True,
    )
    defaults.update(overrides)
    return MiniCoreConfig(**defaults)


def _load_train_module():
    spec = importlib.util.spec_from_file_location("train_script", ROOT / "scripts" / "train.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_v02_full_model_forward_vs_step_equivalence() -> None:
    """Verify v0.2 full model (Spine + Loss-Free Bias + PKM) forward() vs step() < 1e-4."""
    torch.manual_seed(2026)
    cfg_fp = _small_v02_cfg(use_bitlinear=False)
    model_fp = CPUNativeLM(cfg_fp).eval()

    # Activate non-zero router_bias and non-zero PKM residual gate so all 3 tiers contribute
    with torch.no_grad():
        for b in model_fp.blocks:
            if isinstance(b.ffn, SparseMicroBlockFFN) and b.ffn.router_bias is not None:
                b.ffn.router_bias.copy_(torch.linspace(-0.4, 0.4, cfg_fp.n_blocks))
            if b.pkm_memory is not None:
                b.pkm_memory.gate.fill_(0.5)

    bsz, seq_len = 2, 28  # > 2x sliding window
    input_ids = torch.randint(0, cfg_fp.vocab_size, (bsz, seq_len))

    with torch.no_grad():
        logits_par = model_fp(input_ids).logits
        states = model_fp.init_states(bsz, device=input_ids.device, dtype=torch.float32)
        step_logits = []
        for t in range(seq_len):
            lg_t, states, _ = model_fp.step(input_ids[:, t : t + 1], states=states)
            step_logits.append(lg_t)
        logits_seq = torch.cat(step_logits, dim=1)

    max_diff = (logits_par - logits_seq).abs().max().item()
    assert max_diff < 1e-4, f"v0.2 FP32 forward vs step diff too large: {max_diff:.3e}"

    # Verify standalone PKM and Spine+Bias FFN equivalence under quantized BitLinear mode (< 1e-4)
    cfg_q = _small_v02_cfg(use_bitlinear=True)
    pkm = ProductKeyMemory(cfg_q).eval()
    ffn = SparseMicroBlockFFN(cfg_q).eval()
    with torch.no_grad():
        pkm.gate.fill_(0.75)
        assert ffn.router_bias is not None
        ffn.router_bias.copy_(torch.linspace(-0.3, 0.3, cfg_q.n_blocks))

    x = torch.randn(2, 24, cfg_q.d_model)
    with torch.no_grad():
        pkm_par = pkm(x)
        pkm_seq = torch.cat([pkm(x[:, t : t + 1, :]) for t in range(24)], dim=1)
        assert (pkm_par - pkm_seq).abs().max().item() < 1e-4

        ffn_par, _, _ = ffn(x)
        ffn_seq = torch.cat([ffn(x[:, t : t + 1, :])[0] for t in range(24)], dim=1)
        assert (ffn_par - ffn_seq).abs().max().item() < 1e-4

    # Full quantized v0.2 model check: greedy argmax identical & median/mean diff tiny
    model_q = CPUNativeLM(cfg_q).eval()
    with torch.no_grad():
        for b in model_q.blocks:
            if isinstance(b.ffn, SparseMicroBlockFFN) and b.ffn.router_bias is not None:
                b.ffn.router_bias.copy_(torch.linspace(-0.2, 0.2, cfg_q.n_blocks))
            if b.pkm_memory is not None:
                b.pkm_memory.gate.fill_(0.5)
        lp_q = model_q(input_ids).logits
        st_q = model_q.init_states(bsz, device=input_ids.device, dtype=torch.float32)
        ls_q = []
        for t in range(seq_len):
            lg_t, st_q, _ = model_q.step(input_ids[:, t : t + 1], states=st_q)
            ls_q.append(lg_t)
        ls_q_t = torch.cat(ls_q, dim=1)
    diff_q = (lp_q - ls_q_t).abs()
    assert diff_q.median().item() < 1e-5
    assert diff_q.mean().item() < 5e-4
    assert torch.equal(lp_q.argmax(dim=-1), ls_q_t.argmax(dim=-1))


def test_loss_free_dynamic_bias_rescues_starved_blocks_with_zero_aux_loss() -> None:
    """Verify Loss-Free Bias reduces starved_blocks under artificial skew while aux_loss == 0.0."""
    torch.manual_seed(11)
    cfg = _small_v02_cfg(
        n_blocks=16,
        block_size=64,
        top_k=2,
        d_shared=64,
        load_balance_mode="bias",
        router_bias_gamma=0.1,
    )
    ffn = SparseMicroBlockFFN(cfg).train()

    # Force severe initial collapse onto blocks 0 and 1 over diverse tokens
    with torch.no_grad():
        ffn.router.weight.normal_(0.0, 0.05)
        ffn.router.weight[0].add_(0.06)
        ffn.router.weight[1].add_(0.06)

    x = 0.5 + torch.randn(8, 32, cfg.d_model)

    # First forward observes severe starvation and aux_loss == 0.0
    _, aux0, stats0 = ffn(x)
    assert aux0.item() == 0.0
    assert stats0.aux_loss == 0.0
    assert stats0.starved_blocks >= 8

    # Run 50 training forwards: zero-centered dynamic router_bias eliminates starvation
    last_stats = stats0
    for _ in range(50):
        _, aux_i, last_stats = ffn(x)
        assert aux_i.item() == 0.0

    assert last_stats.starved_blocks < stats0.starved_blocks
    assert last_stats.starved_blocks == 0, (
        f"Expected 0 starved blocks after bias adaptation, got {last_stats.starved_blocks}"
    )
    assert last_stats.router_bias_min < 0.0
    assert last_stats.router_bias_max > 0.0
    assert last_stats.router_entropy > stats0.router_entropy

    # Verify gating weights strictly use UNBIASED softmax(logits), not (logits + router_bias)
    ffn_check = SparseMicroBlockFFN(
        _small_v02_cfg(n_blocks=4, block_size=64, top_k=2, d_shared=0, use_bitlinear=False, load_balance_mode="bias")
    ).eval()
    with torch.no_grad():
        ffn_check.router.weight.zero_()
        assert ffn_check.router_bias is not None
        # Zero logits => unbiased softmax is [0.25, 0.25, 0.25, 0.25] => renormalized top-2 weights MUST be [0.5, 0.5]
        # even when router_bias is heavily asymmetric [+4.0, +1.0, 0.0, 0.0]
        ffn_check.router_bias.copy_(torch.tensor([4.0, 1.0, 0.0, 0.0]))
        x1 = torch.randn(1, 1, ffn_check.d_model)
        out_actual, aux_c, _ = ffn_check(x1)
        assert aux_c.item() == 0.0

        # Manually compute 0.5 * block0(x1) + 0.5 * block1(x1)
        h0 = torch.relu(torch.nn.functional.linear(x1, ffn_check.w_up[0])).pow(2)
        y0 = torch.nn.functional.linear(h0, ffn_check.w_down[0])
        h1 = torch.relu(torch.nn.functional.linear(x1, ffn_check.w_up[1])).pow(2)
        y1 = torch.nn.functional.linear(h1, ffn_check.w_down[1])
        out_expected = 0.5 * y0 + 0.5 * y1
        assert (out_actual - out_expected).abs().max().item() < 1e-5


def test_v02_hardware_budgets_and_exact_param_counts() -> None:
    """Assert v0.2 L3 (State + Spine <= 6.0 MiB), Tier 1 DRAM < v0.1, Tier 2 PKM 48 MiB / 24 KiB."""
    cfg_v01 = MiniCoreConfig.from_yaml(CONFIGS_DIR / "minicore_v01.yaml")
    cfg_v02a = MiniCoreConfig.from_yaml(CONFIGS_DIR / "minicore_v02_spine_bias.yaml")
    cfg_v02b = MiniCoreConfig.from_yaml(CONFIGS_DIR / "minicore_v02_full_pkm.yaml")

    r_v01 = compute_budget(cfg_v01)
    r_v02a = compute_budget(cfg_v02a)
    r_v02b = compute_budget(cfg_v02b)

    # Iso-Active FFN dim check: 8*128 == 256 + 6*128 == 1024
    assert cfg_v01.active_d_ff == 1024
    assert cfg_v02a.active_d_ff == 1024
    assert cfg_v02b.active_d_ff == 1024

    # Tier 0 L3 budget: State (3.844 MiB) + Shared Spine 2.0 bpw (1.125 MiB) = 4.969 MiB <= 6.0 MiB
    assert abs(r_v02a.tier0_spine_mb - 1.125) < 1e-6
    assert abs(r_v02a.l3_total_mb - 4.96875) < 1e-6
    assert r_v02a.l3_total_mb <= 6.0
    assert r_v02a.l3_total_with_scales_mb <= 6.0
    assert r_v02b.l3_total_mb <= 6.0

    # Tier 1 active DRAM/tok strictly drops below v0.1 (9.326 MiB -> ~8.426 MiB)
    assert r_v02a.tier1_dram_mb < r_v01.tier1_dram_mb
    assert r_v02b.tier1_dram_mb < r_v01.tier1_dram_mb
    assert r_v02a.tier1_dram_mb < 8.5

    # Tier 2 PKM RAM & per-token random gather budget
    assert r_v02a.tier2_pkm_ram_bytes == 0 and r_v02a.tier2_pkm_read_bytes_per_tok == 0
    assert abs(r_v02b.tier2_pkm_ram_mb - 48.0) < 1e-6
    assert abs(r_v02b.tier2_pkm_read_kib - 24.0) < 1e-6

    # Exact parameter count match against meta-device PyTorch CPUNativeLM for both v0.2 configs
    for cfg, rep in [(cfg_v02a, r_v02a), (cfg_v02b, r_v02b)]:
        with torch.device("meta"):
            meta_model = CPUNativeLM(cfg)
        actual_params = sum(p.numel() for p in meta_model.parameters())
        assert actual_params == rep.total_params, (
            f"{cfg.model_name}: budget ({rep.total_params}) != actual ({actual_params})"
        )


def test_train_optimizer_pkm_values_zero_weight_decay_and_lr_mult() -> None:
    """Verify train.py places pkm.values in a dedicated AdamW group with WD=0.0 and lr*pkm_lr_mult."""
    train_mod = _load_train_module()
    cfg = _small_v02_cfg(use_pkm=True, pkm_lr_mult=5.0)
    model = CPUNativeLM(cfg).train()
    base_lr = 1.5e-3

    opt = train_mod.build_optimizer(model, lr=base_lr, weight_decay=0.1, betas=(0.9, 0.95))
    groups = {pg["name"]: pg for pg in opt.param_groups}

    assert "pkm_values" in groups
    pkm_group = groups["pkm_values"]
    assert pkm_group["weight_decay"] == 0.0
    assert abs(pkm_group["lr"] - base_lr * 5.0) < 1e-12
    assert pkm_group["lr_scale"] == 5.0

    pkm_block = model.blocks[cfg.resolved_pkm_layer_idx]
    assert pkm_block.pkm_memory is not None
    pkm_val_param = pkm_block.pkm_memory.values.weight

    assert any(p is pkm_val_param for p in pkm_group["params"])
    assert not any(p is pkm_val_param for p in groups["decay"]["params"])
    assert groups["no_decay"]["weight_decay"] == 0.0

    # Verify 2 optimizer steps move zero-init gate off zero and flow gradients into pkm.values + keys
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        out = model(x, targets=y)
        assert out.loss is not None
        out.loss.backward()
        opt.step()

    assert pkm_block.pkm_memory.gate.abs().item() > 0.0
    assert pkm_block.pkm_memory.values.weight.grad is not None
    assert pkm_block.pkm_memory.values.weight.grad.abs().sum().item() > 0.0
    assert out.telemetry is not None and out.telemetry["pkm_slot_coverage_pct"] > 0.0


def test_v02_tiered_export_and_bit_exactness(tmp_path) -> None:
    """Verify v0.2 Export tags TIER0_SPINE(4trit), TIER1_SPARSE(5trit), TIER2_PKM(INT8) & diff < 1e-5."""
    torch.manual_seed(777)
    cfg = _small_v02_cfg(use_bitlinear=True, d_shared=64, load_balance_mode="bias", use_pkm=True)
    model = CPUNativeLM(cfg).eval()

    # Set non-zero router_bias and PKM gate to ensure buffers and Tier 2 INT8 values are exercised
    with torch.no_grad():
        for b in model.blocks:
            if isinstance(b.ffn, SparseMicroBlockFFN) and b.ffn.router_bias is not None:
                b.ffn.router_bias.copy_(torch.linspace(-0.5, 0.5, cfg.n_blocks))
            if b.pkm_memory is not None:
                b.pkm_memory.gate.fill_(0.4)

    out_file = tmp_path / "minicore_v02_export.pt"
    payload = export_ternary_checkpoint(model, output_path=out_file)
    manifest = payload["manifest"]

    assert manifest["schema_version"] == "minicore-v0.2-trackA"
    assert manifest["tier0_packing"] == "4trit"
    assert manifest["tier1_packing"] == "5trit"
    assert manifest["tier2_quant"] == "int8_sym_per_row"

    # Confirm per-entry tier tags and packing rates
    entries = manifest["entries"]
    t0_entries = [e for e in entries if e["tier"] == "TIER0_SPINE"]
    t1_entries = [e for e in entries if e["tier"] == "TIER1_SPARSE"]
    mixer_entries = [e for e in entries if e["tier"] == "CORE_MIXER"]
    t2_entries = [e for e in entries if e["tier"] == "TIER2_PKM"]

    assert len(t0_entries) == 2 * cfg.n_layers
    assert all(e["packing"] == "4trit" for e in t0_entries)
    assert len(t1_entries) == 2 * cfg.n_layers
    assert all(e["packing"] == "5trit" and e["scale_dims"] == [1, 2] for e in t1_entries)
    assert len(mixer_entries) == 4 * cfg.n_layers
    assert len(t2_entries) == 1
    assert t2_entries[0]["quant"] == "int8_sym_per_row"
    assert len(payload["fp_buffers"]) == cfg.n_layers

    input_ids = torch.randint(0, cfg.vocab_size, (2, 16))
    ver = verify_export_bit_exactness(model, payload, input_ids=input_ids, atol=1e-5)
    assert ver.passed, f"v0.2 export verification failed: {ver}"
    assert ver.max_weight_abs_diff < 1e-6
    assert ver.max_logit_abs_diff < 1e-5
    assert ver.n_int8_tensors == 1
    assert ver.tier_bytes["TIER0_SPINE"] > 0
    assert ver.tier_bytes["TIER1_SPARSE"] > 0
    assert ver.tier_bytes["TIER2_PKM"] > 0
