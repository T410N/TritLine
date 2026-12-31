"""Tier 2 RAM-Resident O(sqrt(N)) Product Key Memory (PKM) for MiniCore v0.2 & v0.3.

Supports:
- `pkm_init_mode="zero_gate"` (v0.2): `values ~ N(0, 0.02)`, `gate = 0.0`.
- `pkm_init_mode="zero_values"` (v0.3): `values = 0.0`, `gate = 1.0` (LoRA-B principle:
  Step 0 residual is strictly 0.0 while Step 1 flows 100% gradient straight into `values.weight`).
- Gradual QAT annealing via `bitlinear_alpha` (0.0 -> 1.0) and all-zero-row INT8 safety.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .config import MiniCoreConfig
from .quant import int8_act_ste


@dataclass
class PKMStats:
    """Detached slot coverage and routing entropy telemetry for Product Key Memory."""

    pkm_slot_coverage_pct: float
    pkm_unique_slots_seen: int
    pkm_total_slots: int
    pkm_batch_unique_slots: int
    pkm_entropy: float
    pkm_entropy_norm: float
    pkm_gate: float


class ProductKeyMemory(nn.Module):
    """O(sqrt(N)) Product Key Memory with L2-normalized keys, learnable temp, and configurable init."""

    def __init__(self, cfg: MiniCoreConfig) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.n_keys = cfg.pkm_n_keys
        self.n_slots = self.n_keys * self.n_keys
        self.heads = cfg.pkm_heads
        self.key_dim = cfg.pkm_key_dim
        self.sub_key_dim = self.key_dim // 2
        self.sub_topk = cfg.pkm_sub_topk
        self.top_k = cfg.pkm_top_k
        self.use_int8_values = cfg.use_bitlinear
        self.bitlinear_alpha = float(cfg.bitlinear_alpha)
        self.init_mode = cfg.pkm_init_mode
        self.eps = 1e-5

        self.q_proj = nn.Linear(self.d_model, self.heads * self.key_dim, bias=False)
        self.keys1 = nn.Parameter(torch.empty(self.heads, self.n_keys, self.sub_key_dim))
        self.keys2 = nn.Parameter(torch.empty(self.heads, self.n_keys, self.sub_key_dim))
        self.log_temp = nn.Parameter(torch.full((self.heads,), math.log(10.0)))
        self.values = nn.Embedding(self.n_slots, self.d_model)
        self.gate = nn.Parameter(torch.zeros(1))

        self.register_buffer("seen_slots", torch.zeros(self.n_slots, dtype=torch.bool), persistent=False)
        self.last_stats: PKMStats | None = None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.q_proj.weight, mean=0.0, std=1.0 / math.sqrt(self.d_model))
        nn.init.normal_(self.keys1, mean=0.0, std=1.0 / math.sqrt(self.sub_key_dim))
        nn.init.normal_(self.keys2, mean=0.0, std=1.0 / math.sqrt(self.sub_key_dim))
        if self.init_mode == "zero_values":
            # v0.3 Awakening Fix (LoRA-B principle): Step 0 output == 0.0, Step 1 full grad to values!
            nn.init.zeros_(self.values.weight)
            nn.init.ones_(self.gate)
        else:
            # v0.2 default: non-zero values + zero-initialized gate
            nn.init.normal_(self.values.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.gate)

    @torch.no_grad()
    def reset_coverage_stats(self) -> None:
        self.seen_slots.zero_()

    @torch.no_grad()
    def get_int8_values(self) -> tuple[Tensor, Tensor]:
        """Export Tier 2 value table as per-slot symmetric INT8 `[-127, 127]` + FP32 scales `[N]`.

        Safe for all-zero rows (`abs_max` clamped to `eps`, producing exact zero int8 rows).
        """
        w = self.values.weight.detach().float()
        abs_max = w.abs().amax(dim=-1, keepdim=True).clamp(min=self.eps)
        scale = abs_max / 127.0
        q_int8 = torch.clamp(torch.round(w / scale), -127.0, 127.0).to(torch.int8)
        return q_int8.contiguous(), scale.squeeze(-1).to(torch.float32).contiguous()

    def lookup(self, x_flat: Tensor) -> tuple[Tensor, Tensor]:
        """Compute global Top-K slot indices `[M, top_k]` and normalized weights `[M, top_k]`."""
        n_tokens = x_flat.shape[0]

        q = self.q_proj(x_flat).view(n_tokens, self.heads, 2, self.sub_key_dim)
        q1 = F.normalize(q[:, :, 0, :].float(), p=2, dim=-1, eps=1e-6)
        q2 = F.normalize(q[:, :, 1, :].float(), p=2, dim=-1, eps=1e-6)
        k1 = F.normalize(self.keys1.float(), p=2, dim=-1, eps=1e-6)
        k2 = F.normalize(self.keys2.float(), p=2, dim=-1, eps=1e-6)

        temp = torch.exp(self.log_temp.float().clamp(-2.0, 4.5)).view(1, self.heads, 1)
        s1 = torch.einsum("mhd,hkd->mhk", q1, k1) * temp
        s2 = torch.einsum("mhd,hkd->mhk", q2, k2) * temp

        v1, i1 = torch.topk(s1, k=self.sub_topk, dim=-1)
        v2, i2 = torch.topk(s2, k=self.sub_topk, dim=-1)

        cand_scores = (v1.unsqueeze(-1) + v2.unsqueeze(-2)).reshape(n_tokens, -1)
        cand_indices = (i1.unsqueeze(-1) * self.n_keys + i2.unsqueeze(-2)).reshape(n_tokens, -1)

        top_scores, top_pos = torch.topk(cand_scores, k=self.top_k, dim=-1)
        slot_indices = cand_indices.gather(dim=-1, index=top_pos)
        slot_weights = F.softmax(top_scores, dim=-1)
        return slot_indices, slot_weights

    def forward(self, x: Tensor) -> Tensor:
        """Tokenwise PKM forward pass (identical for parallel `forward()` and single-token `step()`)."""
        orig_shape = x.shape
        x_flat = x.reshape(-1, self.d_model)

        slot_indices, slot_weights = self.lookup(x_flat)
        if not (self.use_int8_values and self.bitlinear_alpha > 0.0):
            mem_out = F.embedding_bag(
                slot_indices,
                self.values.weight.float(),
                per_sample_weights=slot_weights,
                mode="sum",
            ).to(x.dtype)
        else:
            uniq_idx, inv_idx = torch.unique(slot_indices, return_inverse=True)
            u_vals = self.values(uniq_idx)
            u_q = int8_act_ste(u_vals, eps=self.eps)
            if self.bitlinear_alpha >= 1.0:
                u_eff = u_q.float()
            else:
                a = self.bitlinear_alpha
                u_eff = ((1.0 - a) * u_vals + a * u_q).float()
            mem_out = F.embedding_bag(
                inv_idx.view(slot_indices.shape),
                u_eff,
                per_sample_weights=slot_weights,
                mode="sum",
            ).to(x.dtype)
        out = (self.gate.to(x.dtype) * mem_out).view(orig_shape)

        with torch.no_grad():
            flat_idx = slot_indices.reshape(-1)
            if self.training:
                self.seen_slots[flat_idx] = True

            unique_batch, counts_batch = torch.unique(flat_idx, return_counts=True)
            probs = counts_batch.float() / float(max(flat_idx.numel(), 1))
            entropy = float(-(probs * torch.log(probs)).sum().item())
            max_ent = math.log(self.n_slots) if self.n_slots > 1 else 1.0
            seen_count = int(self.seen_slots.sum().item())

            self.last_stats = PKMStats(
                pkm_slot_coverage_pct=100.0 * seen_count / float(self.n_slots),
                pkm_unique_slots_seen=seen_count,
                pkm_total_slots=self.n_slots,
                pkm_batch_unique_slots=int(unique_batch.numel()),
                pkm_entropy=entropy,
                pkm_entropy_norm=entropy / max_ent if max_ent > 0 else 0.0,
                pkm_gate=float(self.gate.detach().item()),
            )

        return out
