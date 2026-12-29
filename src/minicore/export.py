"""Ternary & 3-Tier weight packing, Track A C++ export schema, and bit-exactness verifier.

Tier Mapping (MiniCore-v0.2):
- `TIER0_SPINE`: Shared Spine BitLinear weights -> `4trit` (2.0 bpw, zero-unpack L3 execution).
- `TIER1_SPARSE`: SparseMicroBlockFFN per-block weights -> `5trit` (1.6 bpw, `scale_dims=(1, 2)`).
- `CORE_MIXER`: GLA & SlidingWindowGQA BitLinear weights -> `5trit` (1.6 bpw).
- `TIER2_PKM`: ProductKeyMemory RAM-resident value table -> per-slot symmetric INT8 + FP32 scales.
"""

from __future__ import annotations

import copy
import gc
import json
import struct
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from .ffn import FFNStats, SparseMicroBlockFFN
from .mixers import RotaryEmbedding
from .model import CPUNativeLM
from .pkm import ProductKeyMemory
from .quant import BitLinear, int8_act_quant, int8_act_ste, ternary_quantize


def pack_trits_5(q_int8: Tensor) -> Tensor:
    """Pack INT8 ternary tensor `{-1, 0, +1}` at 5 trits per uint8 byte (1.6 bpw)."""
    if q_int8.dtype != torch.int8:
        q_int8 = q_int8.to(torch.int8)
    if bool(((q_int8 < -1) | (q_int8 > 1)).any()):
        raise ValueError("pack_trits_5 expects values strictly in {-1, 0, +1}.")

    orig_shape = q_int8.shape
    last_dim = orig_shape[-1]
    pad = (5 - (last_dim % 5)) % 5

    mapped = q_int8.to(torch.int16) + 1
    if pad > 0:
        mapped = F.pad(mapped, (0, pad), value=1)

    grouped = mapped.reshape(*orig_shape[:-1], -1, 5)
    weights = torch.tensor([1, 3, 9, 27, 81], dtype=torch.int16, device=q_int8.device)
    packed = (grouped * weights).sum(dim=-1).to(torch.uint8)
    return packed.contiguous()


def unpack_trits_5(packed: Tensor, orig_shape: tuple[int, ...] | list[int]) -> Tensor:
    """Unpack 5-trit-per-byte uint8 tensor back to exact INT8 `{-1, 0, +1}`."""
    orig_shape = tuple(orig_shape)
    last_dim = orig_shape[-1]
    vals = packed.to(torch.int16)

    trits = []
    rem = vals
    for _ in range(5):
        trits.append((rem % 3) - 1)
        rem = rem // 3
    unpacked = torch.stack(trits, dim=-1).reshape(*orig_shape[:-1], -1)
    return unpacked[..., :last_dim].to(torch.int8).contiguous()


def pack_trits_4(q_int8: Tensor) -> Tensor:
    """Pack INT8 ternary tensor `{-1, 0, +1}` at 4 trits per uint8 byte (2.0 bpw, 2-Trit/Nibble)."""
    if q_int8.dtype != torch.int8:
        q_int8 = q_int8.to(torch.int8)
    if bool(((q_int8 < -1) | (q_int8 > 1)).any()):
        raise ValueError("pack_trits_4 expects values strictly in {-1, 0, +1}.")

    orig_shape = q_int8.shape
    last_dim = orig_shape[-1]
    pad = (4 - (last_dim % 4)) % 4

    mapped = q_int8.to(torch.uint8) + 1
    if pad > 0:
        mapped = F.pad(mapped, (0, pad), value=1)

    grouped = mapped.reshape(*orig_shape[:-1], -1, 4)
    packed = (
        grouped[..., 0]
        | (grouped[..., 1] << 2)
        | (grouped[..., 2] << 4)
        | (grouped[..., 3] << 6)
    ).to(torch.uint8)
    return packed.contiguous()


def unpack_trits_4(packed: Tensor, orig_shape: tuple[int, ...] | list[int]) -> Tensor:
    """Unpack 4-trit-per-byte uint8 tensor back to exact INT8 `{-1, 0, +1}`."""
    orig_shape = tuple(orig_shape)
    last_dim = orig_shape[-1]
    u = packed.to(torch.int16)
    t0 = (u & 0x03) - 1
    t1 = ((u >> 2) & 0x03) - 1
    t2 = ((u >> 4) & 0x03) - 1
    t3 = ((u >> 6) & 0x03) - 1
    unpacked = torch.stack([t0, t1, t2, t3], dim=-1).reshape(*orig_shape[:-1], -1)
    return unpacked[..., :last_dim].to(torch.int8).contiguous()


def _pack_trits(q_int8: Tensor, packing: str) -> Tensor:
    if packing == "5trit":
        return pack_trits_5(q_int8)
    if packing == "4trit":
        return pack_trits_4(q_int8)
    raise ValueError(f"Unsupported packing mode: {packing}")


def _unpack_trits(packed: Tensor, orig_shape: tuple[int, ...] | list[int], packing: str) -> Tensor:
    if packing == "5trit":
        return unpack_trits_5(packed, orig_shape)
    if packing == "4trit":
        return unpack_trits_4(packed, orig_shape)
    raise ValueError(f"Unsupported packing mode: {packing}")


def _quantize_int8_symmetric(w: Tensor, eps: float = 1e-5) -> tuple[Tensor, Tensor]:
    abs_max = w.abs().amax().clamp(min=eps)
    scale = (abs_max / 127.0).to(torch.float32)
    q = torch.clamp(torch.round(w / scale), -127.0, 127.0).to(torch.int8)
    return q, scale.reshape(1)


def _classify_bitlinear_tier(mod_name: str) -> str:
    if ".ffn.shared_" in mod_name:
        return "TIER0_SPINE"
    if ".mixer." in mod_name:
        return "CORE_MIXER"
    return "TIER1_SPARSE"


@torch.no_grad()
def export_ternary_checkpoint(
    model: CPUNativeLM,
    output_path: str | Path | None = None,
    packing: str | None = None,
    include_int8_trits: bool = True,
) -> dict[str, Any]:
    """Export trained MiniCore (v0.1 or v0.2) to Track A C++ tiered checkpoint format.

    - `TIER0_SPINE`: always packed at `4trit` (2.0 bpw, zero-unpack L3 execution).
    - `TIER1_SPARSE` & `CORE_MIXER`: packed at `packing` (default `5trit` = 1.6 bpw).
    - `TIER2_PKM`: exported as per-slot symmetric INT8 + FP32 scales in `int8_tensors`.
    """
    default_pack = packing or model.cfg.packing_mode
    ternary_tensors: dict[str, dict[str, Any]] = {}
    int8_tensors: dict[str, dict[str, Any]] = {}
    fp_tensors: dict[str, Tensor] = {}
    fp_buffers: dict[str, Tensor] = {}
    router_int8_preview: dict[str, dict[str, Any]] = {}
    manifest_entries: list[dict[str, Any]] = []

    consumed_params: set[str] = set()
    total_packed_bytes = 0
    total_scale_bytes = 0
    tier_bytes: dict[str, int] = {
        "TIER0_SPINE": 0,
        "TIER1_SPARSE": 0,
        "CORE_MIXER": 0,
        "TIER2_PKM": 0,
    }

    for mod_name, module in model.named_modules():
        if isinstance(module, BitLinear) and module.use_bitlinear:
            w_name = f"{mod_name}.weight"
            consumed_params.add(w_name)
            tier = _classify_bitlinear_tier(mod_name)
            # Tier 0 Spine is ALWAYS packed as 2-Trit/Nibble (4trit, 2.0 bpw) for L3 zero-unpack
            entry_pack = "4trit" if tier == "TIER0_SPINE" else default_pack

            q_int8, scale = module.get_ternary_weights()
            q_cpu = q_int8.cpu()
            s_cpu = scale.cpu()
            packed = _pack_trits(q_cpu, entry_pack)

            entry: dict[str, Any] = {
                "kind": "bitlinear",
                "tier": tier,
                "shape": list(q_cpu.shape),
                "scale_dims": None,
                "packing": entry_pack,
                "packed": packed,
                "scale": s_cpu,
            }
            if include_int8_trits:
                entry["q_int8"] = q_cpu
            ternary_tensors[w_name] = entry

            nbytes = int(packed.numel())
            total_packed_bytes += nbytes
            total_scale_bytes += s_cpu.numel() * 4
            tier_bytes[tier] = tier_bytes.get(tier, 0) + nbytes
            manifest_entries.append(
                {
                    "name": w_name,
                    "kind": "bitlinear",
                    "tier": tier,
                    "shape": list(q_cpu.shape),
                    "scale_shape": list(s_cpu.shape),
                    "scale_dims": None,
                    "packing": entry_pack,
                    "packed_bytes": nbytes,
                }
            )

        elif isinstance(module, SparseMicroBlockFFN) and module.use_bitlinear:
            per_block = module.get_per_block_ternary_weights()
            for pname in ("w_up", "w_down"):
                full_name = f"{mod_name}.{pname}"
                consumed_params.add(full_name)
                q_int8, scales = per_block[pname]
                q_cpu = q_int8.cpu()
                s_cpu = scales.cpu()
                packed = _pack_trits(q_cpu, default_pack)

                entry = {
                    "kind": "micro_block_ffn",
                    "tier": "TIER1_SPARSE",
                    "shape": list(q_cpu.shape),
                    "scale_dims": [1, 2],
                    "packing": default_pack,
                    "packed": packed,
                    "scale": s_cpu,  # Independent FP32 scale per micro-block: [n_blocks]
                }
                if include_int8_trits:
                    entry["q_int8"] = q_cpu
                ternary_tensors[full_name] = entry

                nbytes = int(packed.numel())
                total_packed_bytes += nbytes
                total_scale_bytes += s_cpu.numel() * 4
                tier_bytes["TIER1_SPARSE"] += nbytes
                manifest_entries.append(
                    {
                        "name": full_name,
                        "kind": "micro_block_ffn",
                        "tier": "TIER1_SPARSE",
                        "shape": list(q_cpu.shape),
                        "scale_shape": list(s_cpu.shape),
                        "scale_dims": [1, 2],
                        "packing": default_pack,
                        "packed_bytes": nbytes,
                    }
                )

            r_name = f"{mod_name}.router.weight"
            rq, rs = _quantize_int8_symmetric(module.router.weight.detach().float().cpu())
            router_int8_preview[r_name] = {
                "tier": "TIER1_SPARSE",
                "shape": list(rq.shape),
                "q_int8": rq,
                "scale": rs,
            }

        elif isinstance(module, ProductKeyMemory):
            v_name = f"{mod_name}.values.weight"
            consumed_params.add(v_name)
            q_int8, scales = module.get_int8_values()
            q_cpu = q_int8.cpu()
            s_cpu = scales.cpu()
            int8_tensors[v_name] = {
                "kind": "pkm_values",
                "tier": "TIER2_PKM",
                "quant": "int8_sym_per_row",
                "shape": list(q_cpu.shape),
                "q_int8": q_cpu,
                "scale": s_cpu,
            }
            nbytes = int(q_cpu.numel())
            total_scale_bytes += s_cpu.numel() * 4
            tier_bytes["TIER2_PKM"] += nbytes
            manifest_entries.append(
                {
                    "name": v_name,
                    "kind": "pkm_values",
                    "tier": "TIER2_PKM",
                    "quant": "int8_sym_per_row",
                    "shape": list(q_cpu.shape),
                    "scale_shape": list(s_cpu.shape),
                    "int8_bytes": nbytes,
                }
            )

    # Export all remaining non-quantized parameters (embeddings, norms, decay_proj, routers, PKM keys/q_proj/gate)
    for name, param in model.named_parameters():
        if name not in consumed_params:
            fp_tensors[name] = param.detach().float().cpu().clone()

    # Export persistent buffers (e.g., v0.2 Loss-Free router_bias)
    for name, buf in model.named_buffers():
        if buf is not None and name.endswith("router_bias"):
            fp_buffers[name] = buf.detach().float().cpu().clone()

    schema_ver = (
        "minicore-v0.2-trackA"
        if (model.cfg.d_shared > 0 or model.cfg.use_pkm or model.cfg.load_balance_mode == "bias")
        else "minicore-v0.1-trackA"
    )
    payload: dict[str, Any] = {
        "manifest": {
            "schema_version": schema_ver,
            "model_name": model.cfg.model_name,
            "alignment_bytes": 64,
            "packing": default_pack,
            "tier0_packing": "4trit",
            "tier1_packing": default_pack,
            "tier2_quant": "int8_sym_per_row" if int8_tensors else None,
            "config": model.cfg.to_dict(),
            "n_ternary_tensors": len(ternary_tensors),
            "n_int8_tensors": len(int8_tensors),
            "total_packed_bytes": int(total_packed_bytes),
            "total_scale_bytes": int(total_scale_bytes),
            "tier_bytes": tier_bytes,
            "entries": manifest_entries,
        },
        "ternary_tensors": ternary_tensors,
        "int8_tensors": int8_tensors,
        "fp_tensors": fp_tensors,
        "fp_buffers": fp_buffers,
        "router_int8_preview": router_int8_preview,
    }

    if output_path is not None:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, out_path)
        manifest_path = out_path.with_suffix(".manifest.json")
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(payload["manifest"], f, indent=2)

    return payload


@dataclass
class ExportVerificationResult:
    """Bit-exactness verification summary comparing PyTorch STE vs exported 3-Tier weights."""

    passed: bool
    packing: str
    n_ternary_tensors: int
    total_trits: int
    packed_bytes: int
    fp32_equivalent_bytes: int
    compression_ratio: float
    max_weight_abs_diff: float
    max_logit_abs_diff: float
    trit_neg1_ratio: float
    trit_zero_ratio: float
    trit_pos1_ratio: float
    n_int8_tensors: int = 0
    tier_bytes: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@torch.no_grad()
def verify_export_bit_exactness(
    model: CPUNativeLM,
    exported_payload: dict[str, Any],
    input_ids: Tensor | None = None,
    atol: float = 1e-5,
) -> ExportVerificationResult:
    """Verify exported Tier 0 (4trit), Tier 1 (5trit), and Tier 2 (INT8) match PyTorch STE (< 1e-5)."""
    model.eval()
    manifest = exported_payload["manifest"]
    default_pack = manifest["packing"]
    ternary_tensors = exported_payload["ternary_tensors"]
    int8_tensors = exported_payload.get("int8_tensors", {})
    fp_tensors = exported_payload["fp_tensors"]
    fp_buffers = exported_payload.get("fp_buffers", {})

    max_weight_diff = 0.0
    total_trits = 0
    neg_cnt = 0
    zero_cnt = 0
    pos_cnt = 0
    packed_bytes = 0
    reconstructed_weights: dict[str, Tensor] = {}
    reconstructed_trits: dict[str, tuple[Tensor, Tensor]] = {}
    reconstructed_int8: dict[str, Tensor] = {}

    live_params = dict(model.named_parameters())

    # 1. Verify all ternary tensors (Tier 0 4trit, Tier 1 5trit, Core Mixer 5trit)
    for name, entry in ternary_tensors.items():
        shape = tuple(entry["shape"])
        entry_pack = entry.get("packing", default_pack)
        packed = entry["packed"]
        scale = entry["scale"].to(torch.float32)
        unpacked = _unpack_trits(packed, shape, entry_pack)

        if bool(((unpacked < -1) | (unpacked > 1)).any()):
            raise AssertionError(f"Unpacked tensor '{name}' contains values outside {{-1, 0, +1}}.")

        if "q_int8" in entry and not torch.equal(unpacked, entry["q_int8"]):
            raise AssertionError(f"Pack/unpack mismatch on tensor '{name}'.")

        scale_dims = entry["scale_dims"]
        if scale_dims is None:
            w_recon = unpacked.to(torch.float32) * scale.reshape(1)
            live_q, live_scale = ternary_quantize(live_params[name].detach().float().cpu(), scale_dims=None)
        else:
            w_recon = unpacked.to(torch.float32) * scale.reshape(-1, 1, 1)
            live_q, live_scale = ternary_quantize(
                live_params[name].detach().float().cpu(), scale_dims=tuple(scale_dims)
            )

        diff = float((w_recon - (live_q * live_scale)).abs().max().item())
        max_weight_diff = max(max_weight_diff, diff)

        reconstructed_weights[name] = w_recon
        reconstructed_trits[name] = (unpacked.to(torch.float32), scale)
        packed_bytes += int(packed.numel())
        total_trits += int(unpacked.numel())
        neg_cnt += int((unpacked == -1).sum().item())
        zero_cnt += int((unpacked == 0).sum().item())
        pos_cnt += int((unpacked == 1).sum().item())

    # 2. Verify all Tier 2 PKM INT8 tensors
    for name, entry in int8_tensors.items():
        q_int8 = entry["q_int8"]
        scale = entry["scale"].to(torch.float32)
        if q_int8.dtype != torch.int8:
            raise AssertionError(f"Tier 2 tensor '{name}' must be int8, got {q_int8.dtype}.")
        if bool(((q_int8 < -127) | (q_int8 > 127)).any()):
            raise AssertionError(f"Tier 2 tensor '{name}' outside symmetric INT8 [-127, 127].")

        w_recon = q_int8.to(torch.float32) * scale.unsqueeze(-1)
        live_w = live_params[name].detach().float().cpu()
        live_quant = int8_act_ste(live_w, eps=1e-5)
        diff = float((w_recon - live_quant).abs().max().item())
        max_weight_diff = max(max_weight_diff, diff)
        reconstructed_int8[name] = w_recon

    # 3. Reconstruct independent Track A inference model using ONLY exported tensors + buffers
    recon_model = copy.deepcopy(model).to(dtype=torch.float32, device="cpu")
    recon_model.eval()
    recon_params = dict(recon_model.named_parameters())
    recon_buffers = dict(recon_model.named_buffers())

    for name, w_recon in reconstructed_weights.items():
        recon_params[name].copy_(w_recon)
    for name, w_recon in reconstructed_int8.items():
        recon_params[name].copy_(w_recon)
    for name, fp_val in fp_tensors.items():
        if name in recon_params:
            recon_params[name].copy_(fp_val.to(torch.float32))
    for name, buf_val in fp_buffers.items():
        if name in recon_buffers and recon_buffers[name] is not None:
            recon_buffers[name].copy_(buf_val.to(torch.float32))

    # Bind exact unpacked weights into BitLinear, SparseMicroBlockFFN, and ProductKeyMemory
    for mod_name, module in recon_model.named_modules():
        if isinstance(module, BitLinear) and module.use_bitlinear:
            q_trit_fixed, s_fixed = reconstructed_trits[f"{mod_name}.weight"]

            def _make_bitlinear_fwd(qt: Tensor, sw: Tensor, mod_ref: BitLinear):
                def _fwd(x: Tensor) -> Tensor:
                    x_int, sx = int8_act_quant(x, eps=mod_ref.eps)
                    out = F.linear(x_int, qt) * (sx * sw.reshape(1))
                    if mod_ref.bias is not None:
                        out = out + mod_ref.bias
                    return out

                return _fwd

            module.forward = _make_bitlinear_fwd(q_trit_fixed, s_fixed, module)  # type: ignore[method-assign]

        elif isinstance(module, SparseMicroBlockFFN) and module.use_bitlinear:
            q_up_fixed, s_up_fixed = reconstructed_trits[f"{mod_name}.w_up"]
            q_down_fixed, s_down_fixed = reconstructed_trits[f"{mod_name}.w_down"]

            def _make_ffn_fwd(qu: Tensor, su: Tensor, qd: Tensor, sd: Tensor, mod_ref: SparseMicroBlockFFN):
                def _fwd(x: Tensor):
                    orig_shape = x.shape
                    x_flat = x.reshape(-1, mod_ref.d_model)
                    n_tokens = x_flat.shape[0]
                    router_logits = mod_ref.router(x_flat)
                    router_probs = F.softmax(router_logits.float(), dim=-1)
                    if mod_ref.load_balance_mode == "bias" and mod_ref.router_bias is not None:
                        biased = router_logits.float() + mod_ref.router_bias.unsqueeze(0)
                        _, topk_idx = torch.topk(biased, k=mod_ref.top_k, dim=-1)
                        topk_vals = router_probs.gather(dim=-1, index=topk_idx)
                    else:
                        topk_vals, topk_idx = torch.topk(router_probs, k=mod_ref.top_k, dim=-1)
                    topk_weights = topk_vals / (topk_vals.sum(dim=-1, keepdim=True) + 1e-9)

                    flat_blocks = topk_idx.reshape(-1)
                    flat_tokens = torch.arange(n_tokens, device=x.device).repeat_interleave(mod_ref.top_k)
                    flat_weights = topk_weights.reshape(-1).to(x.dtype)

                    order = torch.argsort(flat_blocks, stable=True)
                    sorted_blocks = flat_blocks[order]
                    sorted_tokens = flat_tokens[order]
                    sorted_weights = flat_weights[order]
                    unique_blocks, counts = torch.unique_consecutive(sorted_blocks, return_counts=True)

                    out_flat, _, _ = mod_ref._dispatch_exact_int_eval(
                        x_flat, sorted_tokens, sorted_weights, unique_blocks, counts,
                        qu.index_select(0, unique_blocks),
                        su.index_select(0, unique_blocks),
                        qd.index_select(0, unique_blocks),
                        sd.index_select(0, unique_blocks),
                    )

                    # Tier 0 Shared Spine (uses already-patched BitLinear `shared_up`/`shared_down`)
                    if mod_ref.shared_up is not None and mod_ref.shared_down is not None:
                        h_s = F.relu(mod_ref.shared_up(x_flat))
                        out_flat = out_flat + mod_ref.shared_down(h_s * h_s)

                    zero_aux = torch.zeros((), device=x.device, dtype=x.dtype)
                    dummy_stats = FFNStats(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0)
                    return out_flat.view(orig_shape), zero_aux, dummy_stats

                return _fwd

            module.forward = _make_ffn_fwd(q_up_fixed, s_up_fixed, q_down_fixed, s_down_fixed, module)  # type: ignore[method-assign]

        elif isinstance(module, ProductKeyMemory):
            # Values already replaced with exact INT8-dequantized `q_int8 * scale`; disable double quant
            module.use_int8_values = False

    if input_ids is None:
        gen = torch.Generator(device="cpu").manual_seed(42)
        input_ids = torch.randint(0, model.cfg.vocab_size, (2, 16), generator=gen)

    orig_fp32 = copy.deepcopy(model).to(dtype=torch.float32, device="cpu")
    orig_fp32.eval()
    ids_cpu = input_ids.to("cpu")

    logits_orig = orig_fp32(ids_cpu).logits
    logits_recon = recon_model(ids_cpu).logits
    max_logit_diff = float((logits_orig - logits_recon).abs().max().item())

    fp32_equiv_bytes = total_trits * 4
    compression_ratio = fp32_equiv_bytes / max(packed_bytes, 1)
    passed = (max_weight_diff < atol) and (max_logit_diff < atol)

    return ExportVerificationResult(
        passed=passed,
        packing=default_pack,
        n_ternary_tensors=len(ternary_tensors),
        total_trits=total_trits,
        packed_bytes=packed_bytes,
        fp32_equivalent_bytes=fp32_equiv_bytes,
        compression_ratio=compression_ratio,
        max_weight_abs_diff=max_weight_diff,
        max_logit_abs_diff=max_logit_diff,
        trit_neg1_ratio=neg_cnt / max(total_trits, 1),
        trit_zero_ratio=zero_cnt / max(total_trits, 1),
        trit_pos1_ratio=pos_cnt / max(total_trits, 1),
        n_int8_tensors=len(int8_tensors),
        tier_bytes=dict(manifest.get("tier_bytes", {})),
    )


# ---------------------------------------------------------------------------
# Track A Flat Binary Container (.trit, 128-byte aligned, zero dependencies)
# ---------------------------------------------------------------------------

TRIT_MAGIC = b"TRIT0002"
TRIT_VERSION = 2
TRIT_VERSION_V3 = 3
TRIT_ALIGN = 128

ARCH_FLAG_QK_REORDER_LN = 1 << 0
ARCH_FLAG_QK_NORM = 1 << 1
ARCH_FLAG_NO_GQA_SUB_LN = 1 << 2
ARCH_FLAG_ROPE_INV_FREQ = 1 << 3
ARCH_FLAG_MIXED_HEAD_DIM = 1 << 4
ARCH_GLA_HEADS_SHIFT = 16
ARCH_GLA_HEADS_MASK = 0xFF << ARCH_GLA_HEADS_SHIFT

TIER_CORE_MIXER = 0
TIER_TIER0_SPINE = 1
TIER_TIER1_SPARSE = 2
TIER_TIER2_PKM = 3
TIER_AUX_FP = 4
TIER_LM_HEAD = 5

DTYPE_FP32 = 0
DTYPE_INT8_SYM_ROW = 1
DTYPE_TRIT_4PACK = 2
DTYPE_TRIT_5PACK = 3
DTYPE_INT4_SYM_ROW = 4

# Header: 128 bytes, natural alignment (no implicit padding)
# Last 12 bytes (previously 12x zero reserved in v0.2): arch_flags(u32), hot_vocab_size(u32), hot_conf_threshold(f32)
# <8sIIQQ19I2fIIf
_TRIT_HEADER_FMT = "<8sIIQQ19I2fIIf"
# TensorDesc: 128 bytes, natural alignment
# <64sIII4IIQQQQ
_TRIT_DESC_FMT = "<64sIII4IIQQQQ"

assert struct.calcsize(_TRIT_HEADER_FMT) == 128
assert struct.calcsize(_TRIT_DESC_FMT) == 128


def _align_up(offset: int, align: int = TRIT_ALIGN) -> int:
    return (offset + align - 1) // align * align


def _quantize_rows_int8_sym(w: Tensor, eps: float = 1e-5) -> tuple[Tensor, Tensor]:
    w_f32 = w.detach().float().cpu()
    abs_max = w_f32.abs().amax(dim=-1, keepdim=True).clamp(min=eps)
    scale = abs_max / 127.0
    q_int8 = torch.clamp(torch.round(w_f32 / scale), -127.0, 127.0).to(torch.int8)
    return q_int8.contiguous(), scale.squeeze(-1).to(torch.float32).contiguous()


def _quantize_rows_int4_sym(w: Tensor, eps: float = 1e-5) -> tuple[Tensor, Tensor]:
    """Symmetric per-row 4-bit signed quantization in [-8, 7] + FP32 row scale."""
    w_f32 = w.detach().float().cpu()
    abs_max = w_f32.abs().amax(dim=-1, keepdim=True).clamp(min=eps)
    scale = abs_max / 7.0
    q_int4 = torch.clamp(torch.round(w_f32 / scale), -8.0, 7.0).to(torch.int8)
    return q_int4.contiguous(), scale.squeeze(-1).to(torch.float32).contiguous()


def pack_int4_sym_rows(q_int4: Tensor) -> Tensor:
    """Pack signed INT4 matrix `[rows, cols]` (`[-8, 7]`) into `uint8 [rows, cols // 2]`.

    Uses offset-binary encoding `u = q + 8` in `[0, 15]` and 64-weight AVX2-friendly blocks:
    each 32-byte block stores `lo_nibble = u[c0..c0+31]`, `hi_nibble = u[c0+32..c0+63]`.
    Any even trailing remainder `< 64` splits into `[first half -> lo, second half -> hi]`.
    """
    if q_int4.ndim != 2:
        raise ValueError(f"pack_int4_sym_rows expects 2D tensor, got shape {tuple(q_int4.shape)}.")
    rows, cols = int(q_int4.shape[0]), int(q_int4.shape[1])
    if cols % 2 != 0:
        raise ValueError(f"pack_int4_sym_rows requires even cols, got {cols}.")
    if q_int4.dtype != torch.int8:
        q_int4 = q_int4.to(torch.int8)
    if bool(((q_int4 < -8) | (q_int4 > 7)).any()):
        raise ValueError("pack_int4_sym_rows expects values strictly in [-8, 7].")

    u = (q_int4.to(torch.int16) + 8).to(torch.uint8)
    n_full = cols // 64
    full_cols = n_full * 64
    parts: list[Tensor] = []
    if n_full > 0:
        u_full = u[:, :full_cols].reshape(rows, n_full, 2, 32)
        packed_full = (u_full[:, :, 0, :] | (u_full[:, :, 1, :] << 4)).reshape(rows, n_full * 32)
        parts.append(packed_full)
    rem = cols - full_cols
    if rem > 0:
        half = rem // 2
        u_tail = u[:, full_cols:]
        packed_tail = u_tail[:, :half] | (u_tail[:, half:] << 4)
        parts.append(packed_tail)
    return parts[0].contiguous() if len(parts) == 1 else torch.cat(parts, dim=1).contiguous()


def unpack_int4_sym_rows(packed: Tensor, cols: int) -> Tensor:
    """Unpack `pack_int4_sym_rows` uint8 tensor back to exact signed `int8 [-8, 7]`."""
    if packed.ndim != 2 or cols % 2 != 0 or int(packed.shape[1]) != cols // 2:
        raise ValueError(f"Invalid packed shape {tuple(packed.shape)} for cols={cols}.")
    rows = int(packed.shape[0])
    n_full = cols // 64
    full_cols = n_full * 64
    parts: list[Tensor] = []
    if n_full > 0:
        p_full = packed[:, : n_full * 32].reshape(rows, n_full, 32)
        lo = (p_full & 0x0F).to(torch.int16) - 8
        hi = ((p_full >> 4) & 0x0F).to(torch.int16) - 8
        parts.append(torch.cat([lo, hi], dim=-1).reshape(rows, full_cols).to(torch.int8))
    rem = cols - full_cols
    if rem > 0:
        p_tail = packed[:, n_full * 32 :]
        lo = (p_tail & 0x0F).to(torch.int16) - 8
        hi = ((p_tail >> 4) & 0x0F).to(torch.int16) - 8
        parts.append(torch.cat([lo, hi], dim=-1).to(torch.int8))
    return parts[0].contiguous() if len(parts) == 1 else torch.cat(parts, dim=1).contiguous()


@torch.no_grad()
def export_trit_runtime_bundle(
    model: CPUNativeLM,
    output_path: str | Path,
    include_int8_lm_head: bool = True,
    include_int4_hot_lm_head: bool = True,
) -> dict[str, Any]:
    """Export MiniCore/TritLine (v0.1, v0.2, v0.3) to a single 128B-aligned flat binary `.trit` file.

    Streams quantized tensors directly to disk one tensor at a time (keeping RAM overhead
    minimal for 1.2B+ models) with zero-dependency C++20 loading:
    - TIER0_SPINE: 4-trit/byte (2.0 bpw) + FP32 scale
    - TIER1_SPARSE & CORE_MIXER: 5-trit/byte (1.6 bpw) + per-block/scalar FP32 scales
    - TIER2_PKM: per-row INT8 symmetric values + FP32 row scales + FP32 keys/projections
    - LM_HEAD: FP32 tied embedding + optional INT8 per-row copy (`lm_head.int8`)
    - v0.3 extensions: `qk_reorder_ln`, `qk_norm`, optional GQA `sub_ln` skip, `rope.inv_freq`
      (for llama3 RoPE scaling), `hot_vocab_size` & `hot_conf_threshold`.
    """
    model.eval()
    cfg = model.cfg
    if cfg.dense_ffn or not cfg.use_bitlinear:
        raise ValueError("export_trit_runtime_bundle requires SparseMicroBlockFFN + BitLinear.")
    if cfg.n_layers > 32:
        raise ValueError("TRIT0002 layer_mask supports up to 32 layers.")

    # Compute v0.3 architecture flags (strictly 0 for v0.1/v0.2 backward compatibility)
    arch_flags = 0
    if cfg.norm_placement == "qk_reorder_ln":
        arch_flags |= ARCH_FLAG_QK_REORDER_LN
    if cfg.effective_qk_norm:
        arch_flags |= ARCH_FLAG_QK_NORM
    if not cfg.effective_gqa_sub_ln:
        arch_flags |= ARCH_FLAG_NO_GQA_SUB_LN
    has_rope_inv_freq = cfg.rope_scaling is not None
    if has_rope_inv_freq:
        arch_flags |= ARCH_FLAG_ROPE_INV_FREQ
    if cfg.resolved_gla_n_heads != cfg.resolved_gqa_n_heads:
        if not (1 <= cfg.resolved_gla_n_heads <= 255):
            raise ValueError(f"TRIT v3 supports gla_n_heads in [1, 255], got {cfg.resolved_gla_n_heads}")
        arch_flags |= ARCH_FLAG_MIXED_HEAD_DIM | (cfg.resolved_gla_n_heads << ARCH_GLA_HEADS_SHIFT)

    hot_v = int(cfg.hot_vocab_size)
    hot_thresh = float(cfg.hot_conf_threshold) if hot_v > 0 else 0.0
    emit_int4_hot = bool(include_int4_hot_lm_head and hot_v > 0)
    version = TRIT_VERSION_V3 if (arch_flags != 0 or hot_v > 0) else TRIT_VERSION

    # Pre-count exact tensor descriptors so payload can stream directly to disk
    expected_tensors = 2  # tok_emb.weight, norm_f.weight
    if not cfg.tie_embeddings:
        expected_tensors += 1
    if include_int8_lm_head:
        expected_tensors += 1
    if emit_int4_hot:
        expected_tensors += 1
    if has_rope_inv_freq:
        expected_tensors += 1
    for block in model.blocks:
        if block.norm1 is not None and block.norm2 is not None:
            expected_tensors += 2
        if block.post_mixer_norm is not None and block.post_ffn_norm is not None:
            expected_tensors += 2
        if block.mixer.q_norm is not None and block.mixer.k_norm is not None:
            expected_tensors += 2
        if block.mixer.sub_ln is not None:
            expected_tensors += 1
        expected_tensors += 4  # q, k, v, o
        if block.layer_type == "gla":
            expected_tensors += 2  # decay weight + bias
        ffn = block.ffn
        assert isinstance(ffn, SparseMicroBlockFFN)
        expected_tensors += 1  # router.weight
        if ffn.router_bias is not None:
            expected_tensors += 1
        if ffn.shared_up is not None and ffn.shared_down is not None:
            expected_tensors += 2
        expected_tensors += 2  # w_up, w_down
        if block.pkm_memory is not None:
            expected_tensors += 6

    table_offset = 128
    payload_offset = _align_up(table_offset + expected_tensors * 128, TRIT_ALIGN)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    descs_bytes = bytearray()
    written_tensors = 0

    with open(out_path, "wb") as f:
        # Reserve header + descriptor table space
        f.write(b"\x00" * payload_offset)
        cursor = payload_offset

        def _write_aligned_record(
            name: str,
            tier_id: int,
            dtype_id: int,
            shape: list[int],
            data_b: bytes,
            scale_b: bytes,
        ) -> None:
            nonlocal cursor, written_tensors
            name_b = name.encode("utf-8")
            if len(name_b) >= 64:
                raise ValueError(f"Tensor name exceeds 63 bytes: {name}")
            name_fixed = name_b + b"\x00" * (64 - len(name_b))

            ndims = len(shape)
            if ndims > 4:
                raise ValueError(f"Tensor ndims > 4 unsupported: {name} {shape}")
            shape4 = list(shape) + [1] * (4 - ndims)

            data_off = _align_up(cursor, TRIT_ALIGN)
            if data_off > cursor:
                f.write(b"\x00" * (data_off - cursor))
                cursor = data_off
            f.write(data_b)
            cursor += len(data_b)

            if scale_b:
                scale_off = _align_up(cursor, TRIT_ALIGN)
                if scale_off > cursor:
                    f.write(b"\x00" * (scale_off - cursor))
                    cursor = scale_off
                f.write(scale_b)
                cursor += len(scale_b)
            else:
                scale_off = 0

            descs_bytes.extend(
                struct.pack(
                    _TRIT_DESC_FMT,
                    name_fixed,
                    tier_id,
                    dtype_id,
                    ndims,
                    shape4[0],
                    shape4[1],
                    shape4[2],
                    shape4[3],
                    0,  # pad0
                    data_off,
                    len(data_b),
                    scale_off,
                    len(scale_b),
                )
            )
            written_tensors += 1

        def add_fp32(name: str, tier_id: int, tensor: Tensor) -> None:
            arr = tensor.detach().float().cpu().contiguous()
            data_b = arr.numpy().tobytes()
            shape = list(arr.shape)
            del arr
            _write_aligned_record(name, tier_id, DTYPE_FP32, shape, data_b, b"")
            del data_b

        def add_int8_row(name: str, tier_id: int, q_int8: Tensor, scales: Tensor) -> None:
            q_c = q_int8.detach().to(torch.int8).cpu().contiguous()
            s_c = scales.detach().to(torch.float32).cpu().contiguous()
            data_b = q_c.numpy().tobytes()
            scale_b = s_c.numpy().tobytes()
            shape = list(q_c.shape)
            del q_c, s_c
            _write_aligned_record(name, tier_id, DTYPE_INT8_SYM_ROW, shape, data_b, scale_b)
            del data_b, scale_b

        def add_int4_row(name: str, tier_id: int, q_int4: Tensor, scales: Tensor) -> None:
            packed = pack_int4_sym_rows(q_int4)
            s_c = scales.detach().to(torch.float32).cpu().contiguous()
            data_b = packed.numpy().tobytes()
            scale_b = s_c.numpy().tobytes()
            shape = list(q_int4.shape)
            del packed, s_c
            _write_aligned_record(name, tier_id, DTYPE_INT4_SYM_ROW, shape, data_b, scale_b)
            del data_b, scale_b

        def add_trit(name: str, tier_id: int, q_int8: Tensor, scales: Tensor, pack_mode: str) -> None:
            q_c = q_int8.detach().to(torch.int8).cpu().contiguous()
            s_c = scales.detach().to(torch.float32).cpu().contiguous()
            packed = pack_trits_4(q_c) if pack_mode == "4trit" else pack_trits_5(q_c)
            dtype_id = DTYPE_TRIT_4PACK if pack_mode == "4trit" else DTYPE_TRIT_5PACK
            data_b = packed.numpy().tobytes()
            scale_b = s_c.numpy().tobytes()
            shape = list(q_c.shape)
            del q_c, s_c, packed
            _write_aligned_record(name, tier_id, dtype_id, shape, data_b, scale_b)
            del data_b, scale_b

        # 1. Embeddings / lm_head, final norm, and optional scaled RoPE inv_freq
        add_fp32("tok_emb.weight", TIER_LM_HEAD, model.tok_emb.weight)
        if not cfg.tie_embeddings:
            add_fp32("lm_head.weight", TIER_LM_HEAD, model.lm_head.weight)
        if include_int8_lm_head:
            lm_q, lm_s = _quantize_rows_int8_sym(model.lm_head.weight)
            add_int8_row("lm_head.int8", TIER_LM_HEAD, lm_q, lm_s)
            del lm_q, lm_s
        if emit_int4_hot:
            hot_q4, hot_s4 = _quantize_rows_int4_sym(model.lm_head.weight[:hot_v])
            add_int4_row("lm_head.hot.int4", TIER_LM_HEAD, hot_q4, hot_s4)
            del hot_q4, hot_s4
        add_fp32("norm_f.weight", TIER_AUX_FP, model.norm_f.weight)
        if has_rope_inv_freq:
            rope_ref = RotaryEmbedding(cfg.resolved_gqa_head_dim, theta=cfg.rope_theta, rope_scaling=cfg.rope_scaling)
            add_fp32("rope.inv_freq", TIER_AUX_FP, rope_ref.inv_freq)
            del rope_ref

        # 2. Per-layer tensors (streamed layer-by-layer with immediate cleanup)
        layer_mask = 0
        for idx, block in enumerate(model.blocks):
            prefix = f"blocks.{idx}"
            if block.layer_type == "gqa":
                layer_mask |= (1 << idx)

            if block.norm1 is not None and block.norm2 is not None:
                add_fp32(f"{prefix}.norm1.weight", TIER_AUX_FP, block.norm1.weight)
                add_fp32(f"{prefix}.norm2.weight", TIER_AUX_FP, block.norm2.weight)
            if block.post_mixer_norm is not None and block.post_ffn_norm is not None:
                add_fp32(f"{prefix}.post_mixer_norm.weight", TIER_AUX_FP, block.post_mixer_norm.weight)
                add_fp32(f"{prefix}.post_ffn_norm.weight", TIER_AUX_FP, block.post_ffn_norm.weight)
            if block.mixer.q_norm is not None and block.mixer.k_norm is not None:
                add_fp32(f"{prefix}.mixer.q_norm.weight", TIER_AUX_FP, block.mixer.q_norm.weight)
                add_fp32(f"{prefix}.mixer.k_norm.weight", TIER_AUX_FP, block.mixer.k_norm.weight)
            if block.mixer.sub_ln is not None:
                add_fp32(f"{prefix}.mixer.sub_ln.weight", TIER_AUX_FP, block.mixer.sub_ln.weight)

            for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                proj = getattr(block.mixer, proj_name)
                q_i8, sc = proj.get_ternary_weights()
                add_trit(f"{prefix}.mixer.{proj_name}.weight", TIER_CORE_MIXER, q_i8, sc, "5trit")
                del q_i8, sc

            if block.layer_type == "gla":
                add_fp32(f"{prefix}.mixer.decay_proj.weight", TIER_AUX_FP, block.mixer.decay_proj.weight)
                add_fp32(f"{prefix}.mixer.decay_proj.bias", TIER_AUX_FP, block.mixer.decay_proj.bias)

            ffn = block.ffn
            assert isinstance(ffn, SparseMicroBlockFFN)
            add_fp32(f"{prefix}.ffn.router.weight", TIER_AUX_FP, ffn.router.weight)
            if ffn.router_bias is not None:
                add_fp32(f"{prefix}.ffn.router_bias", TIER_AUX_FP, ffn.router_bias)

            if ffn.shared_up is not None and ffn.shared_down is not None:
                qu, su = ffn.shared_up.get_ternary_weights()
                qd, sd = ffn.shared_down.get_ternary_weights()
                add_trit(f"{prefix}.ffn.shared_up.weight", TIER_TIER0_SPINE, qu, su, "4trit")
                add_trit(f"{prefix}.ffn.shared_down.weight", TIER_TIER0_SPINE, qd, sd, "4trit")
                del qu, su, qd, sd

            per_block = ffn.get_per_block_ternary_weights()
            add_trit(f"{prefix}.ffn.w_up", TIER_TIER1_SPARSE, *per_block["w_up"], "5trit")
            add_trit(f"{prefix}.ffn.w_down", TIER_TIER1_SPARSE, *per_block["w_down"], "5trit")
            del per_block

            if block.pkm_memory is not None:
                pkm = block.pkm_memory
                add_fp32(f"{prefix}.pkm_memory.q_proj.weight", TIER_TIER2_PKM, pkm.q_proj.weight)
                add_fp32(f"{prefix}.pkm_memory.keys1", TIER_TIER2_PKM, pkm.keys1)
                add_fp32(f"{prefix}.pkm_memory.keys2", TIER_TIER2_PKM, pkm.keys2)
                add_fp32(f"{prefix}.pkm_memory.log_temp", TIER_TIER2_PKM, pkm.log_temp)
                add_fp32(f"{prefix}.pkm_memory.gate", TIER_TIER2_PKM, pkm.gate)
                vq, vs = pkm.get_int8_values()
                add_int8_row(f"{prefix}.pkm_memory.values.weight", TIER_TIER2_PKM, vq, vs)
                del vq, vs

            if cfg.d_model >= 1024:
                gc.collect()

        assert written_tensors == expected_tensors, (
            f"Internal tensor count mismatch: wrote {written_tensors} vs expected {expected_tensors}"
        )

        total_size = _align_up(cursor, TRIT_ALIGN)
        if total_size > cursor:
            f.write(b"\x00" * (total_size - cursor))

        header_bytes = struct.pack(
            _TRIT_HEADER_FMT,
            TRIT_MAGIC,
            version,
            written_tensors,
            table_offset,
            payload_offset,
            cfg.vocab_size,
            cfg.d_model,
            cfg.n_layers,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.window_size,
            cfg.d_shared,
            cfg.n_blocks,
            cfg.block_size,
            cfg.top_k,
            1 if cfg.load_balance_mode == "bias" else 0,
            1 if cfg.use_pkm else 0,
            cfg.resolved_pkm_layer_idx if cfg.use_pkm else 0,
            cfg.pkm_n_keys,
            cfg.pkm_heads,
            cfg.pkm_key_dim,
            cfg.pkm_sub_topk,
            cfg.pkm_top_k,
            layer_mask,
            float(cfg.rope_theta),
            float(cfg.norm_eps),
            arch_flags,
            hot_v,
            hot_thresh,
        )
        f.seek(0)
        f.write(header_bytes)
        f.write(descs_bytes)

    return {
        "path": str(out_path),
        "version": version,
        "arch_flags": arch_flags,
        "hot_vocab_size": hot_v,
        "hot_conf_threshold": hot_thresh,
        "num_tensors": written_tensors,
        "total_bytes": total_size,
        "model_name": cfg.model_name,
        "include_int8_lm_head": include_int8_lm_head,
        "include_int4_hot_lm_head": emit_int4_hot,
    }

