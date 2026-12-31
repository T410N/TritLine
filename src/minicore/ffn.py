"""Feed-Forward Networks: Tier 0 Shared Spine + Tier 1 SparseMicroBlockFFN (loop & vectorized) and DenseFFN.

Engineering Invariants:
- Per-block independent ternary scale (`scale_dims=(1, 2)`) is strictly preserved in BOTH
  `ffn_dispatch="loop"` and `ffn_dispatch="vectorized"` (`torch.bmm` bucketed GEMM).
- Supports gradual QAT annealing via `bitlinear_alpha` (`0.0 -> 1.0`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .config import MiniCoreConfig
from .quant import BitLinear, int8_act_quant, int8_act_ste, ternary_quantize, ternary_ste


@dataclass
class FFNStats:
    """Detached per-layer routing and sparsity telemetry."""

    aux_loss: float
    structural_skip_ratio: float
    structural_active_ratio: float
    intra_block_zero_ratio: float
    effective_active_ffn_ratio: float
    router_entropy: float
    router_entropy_norm: float
    min_block_hits: int
    max_block_hits: int
    dead_blocks: int
    block_hits: Tensor | None = None
    starved_blocks: int = 0
    router_bias_min: float = 0.0
    router_bias_max: float = 0.0
    shared_relu2_zero_ratio: float = 0.0


class SparseMicroBlockFFN(nn.Module):
    """64B-aligned Tier 0 Shared Spine + Tier 1 Sparse Micro-Block ReLU^2 FFN."""

    def __init__(self, cfg: MiniCoreConfig) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.n_blocks = cfg.n_blocks
        self.block_size = cfg.block_size
        self.top_k = cfg.top_k
        self.d_shared = cfg.d_shared
        self.use_bitlinear = cfg.use_bitlinear
        self.bitlinear_alpha = float(cfg.bitlinear_alpha)
        self.load_balance_mode = cfg.load_balance_mode
        self.router_bias_gamma = cfg.router_bias_gamma
        self.router_bias_clamp = cfg.router_bias_clamp
        self.ffn_dispatch = cfg.ffn_dispatch
        self.auto_update_router_bias = True
        self.eps = 1e-5

        self.router = nn.Linear(self.d_model, self.n_blocks, bias=False)

        if self.load_balance_mode == "bias":
            self.register_buffer("router_bias", torch.zeros(self.n_blocks, dtype=torch.float32))
        else:
            self.register_buffer("router_bias", None)

        if self.d_shared > 0:
            self.shared_up: BitLinear | None = BitLinear(
                self.d_model,
                self.d_shared,
                bias=False,
                use_bitlinear=cfg.use_bitlinear,
                eps=self.eps,
                bitlinear_alpha=self.bitlinear_alpha,
            )
            self.shared_down: BitLinear | None = BitLinear(
                self.d_shared,
                self.d_model,
                bias=False,
                use_bitlinear=cfg.use_bitlinear,
                eps=self.eps,
                bitlinear_alpha=self.bitlinear_alpha,
            )
        else:
            self.shared_up = None
            self.shared_down = None

        self.w_up = nn.Parameter(torch.empty(self.n_blocks, self.block_size, self.d_model))
        self.w_down = nn.Parameter(torch.empty(self.n_blocks, self.d_model, self.block_size))

        self.last_stats: FFNStats | None = None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.router.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.w_up, mean=0.0, std=1.0 / math.sqrt(self.d_model))
        nn.init.normal_(self.w_down, mean=0.0, std=1.0 / math.sqrt(self.top_k * self.block_size))
        if self.shared_up is not None and self.shared_down is not None:
            nn.init.normal_(self.shared_up.weight, mean=0.0, std=1.0 / math.sqrt(self.d_model))
            nn.init.normal_(self.shared_down.weight, mean=0.0, std=1.0 / math.sqrt(self.d_shared))

    @torch.no_grad()
    def update_router_bias(self, block_hits: Tensor) -> None:
        """Loss-Free Dynamic Bias update with zero-centering to prevent clamp saturation."""
        if self.load_balance_mode != "bias" or self.router_bias is None:
            return
        total_slots = float(block_hits.sum().item())
        if total_slots <= 0.0:
            return
        expected = total_slots / float(self.n_blocks)
        diff = expected - block_hits.to(device=self.router_bias.device, dtype=self.router_bias.dtype)
        self.router_bias.add_(self.router_bias_gamma * torch.sign(diff))
        self.router_bias.sub_(self.router_bias.mean())
        self.router_bias.clamp_(-self.router_bias_clamp, self.router_bias_clamp)

    @torch.no_grad()
    def get_per_block_ternary_weights(self) -> dict[str, tuple[Tensor, Tensor]]:
        """Extract exact INT8 {-1, 0, +1} trits and independent per-block FP32 scales."""
        q_up, s_up = ternary_quantize(self.w_up.detach().float(), scale_dims=(1, 2), eps=self.eps)
        q_down, s_down = ternary_quantize(
            self.w_down.detach().float(), scale_dims=(1, 2), eps=self.eps
        )
        return {
            "w_up": (q_up.to(torch.int8), s_up.reshape(self.n_blocks).to(torch.float32)),
            "w_down": (q_down.to(torch.int8), s_down.reshape(self.n_blocks).to(torch.float32)),
        }

    def _quantize_act(self, x: Tensor) -> Tensor:
        if not self.use_bitlinear or self.bitlinear_alpha <= 0.0:
            return x
        x_q = int8_act_ste(x, eps=self.eps)
        if self.bitlinear_alpha >= 1.0:
            return x_q
        a = self.bitlinear_alpha
        return (1.0 - a) * x + a * x_q

    def _quantize_active_blocks(self, unique_blocks: Tensor) -> tuple[Tensor, Tensor]:
        w_up_sel = self.w_up.index_select(0, unique_blocks)
        w_down_sel = self.w_down.index_select(0, unique_blocks)
        if not self.use_bitlinear or self.bitlinear_alpha <= 0.0:
            return w_up_sel, w_down_sel
        w_up_q, _ = ternary_ste(w_up_sel, scale_dims=(1, 2), eps=self.eps)
        w_down_q, _ = ternary_ste(w_down_sel, scale_dims=(1, 2), eps=self.eps)
        if self.bitlinear_alpha >= 1.0:
            return w_up_q, w_down_q
        a = self.bitlinear_alpha
        return (1.0 - a) * w_up_sel + a * w_up_q, (1.0 - a) * w_down_sel + a * w_down_q

    def _dispatch_loop(
        self,
        x_in: Tensor,
        x_flat: Tensor,
        sorted_tokens: Tensor,
        sorted_weights: Tensor,
        unique_blocks: Tensor,
        counts: Tensor,
        active_w_up_q: Tensor,
        active_w_down_q: Tensor,
    ) -> tuple[Tensor, int, int]:
        outputs_per_group: list[Tensor] = []
        relu2_zeros = 0
        relu2_total = 0
        cursor = 0

        for local_idx, count in enumerate(counts.tolist()):
            end = cursor + count
            tok_ids = sorted_tokens[cursor:end]
            gate_w = sorted_weights[cursor:end].unsqueeze(-1)

            x_b = x_in.index_select(0, tok_ids)
            h = F.linear(x_b, active_w_up_q[local_idx])
            h = F.relu(h)
            h = h * h

            with torch.no_grad():
                relu2_zeros += int((h == 0).sum().item())
                relu2_total += h.numel()

            h = self._quantize_act(h)
            y_b = F.linear(h, active_w_down_q[local_idx])
            outputs_per_group.append(y_b * gate_w)
            cursor = end

        y_cat = torch.cat(outputs_per_group, dim=0)
        out_flat = torch.zeros_like(x_flat)
        out_flat.index_add_(0, sorted_tokens, y_cat.to(out_flat.dtype))
        return out_flat, relu2_zeros, relu2_total

    def _dispatch_vectorized(
        self,
        x_in: Tensor,
        x_flat: Tensor,
        sorted_tokens: Tensor,
        sorted_weights: Tensor,
        unique_blocks: Tensor,
        counts: Tensor,
        active_w_up_q: Tensor,
        active_w_down_q: Tensor,
    ) -> tuple[Tensor, int, int]:
        """Loop-free batched `torch.bmm` sparse dispatch preserving exact per-block scales."""
        device = x_flat.device
        num_active = unique_blocks.shape[0]
        total_slots = sorted_tokens.shape[0]
        max_c = int(counts.max().item())

        # Compute (group_id, pos_within_group) indices without Python loops
        group_ids = torch.repeat_interleave(
            torch.arange(num_active, device=device, dtype=torch.long), counts
        )
        group_starts = torch.cumsum(counts, dim=0) - counts
        pos_in_group = torch.arange(total_slots, device=device, dtype=torch.long) - group_starts[group_ids]

        # Scatter token activations into padded [U, max_c, D] buckets
        x_padded = torch.zeros(
            (num_active, max_c, self.d_model), device=device, dtype=x_in.dtype
        )
        x_padded[group_ids, pos_in_group] = x_in.index_select(0, sorted_tokens)

        # Single batched Up GEMM: [U, max_c, D] @ [U, D, block_size] -> [U, max_c, block_size]
        h_padded = torch.bmm(x_padded, active_w_up_q.transpose(1, 2))
        h_padded = F.relu(h_padded)
        h_padded = h_padded * h_padded

        with torch.no_grad():
            h_valid = h_padded[group_ids, pos_in_group]
            relu2_zeros = (h_valid == 0).sum()
            relu2_total = h_valid.numel()

        h_padded = self._quantize_act(h_padded)

        # Single batched Down GEMM: [U, max_c, block_size] @ [U, block_size, D] -> [U, max_c, D]
        y_padded = torch.bmm(h_padded, active_w_down_q.transpose(1, 2))

        # Gather valid slots only (padded slots stay unused -> zero grad contamination)
        y_valid = y_padded[group_ids, pos_in_group] * sorted_weights.unsqueeze(-1)
        out_flat = torch.zeros_like(x_flat)
        out_flat.index_add_(0, sorted_tokens, y_valid.to(out_flat.dtype))
        return out_flat, relu2_zeros, relu2_total

    def _dispatch_exact_int_eval(
        self,
        x_flat: Tensor,
        sorted_tokens: Tensor,
        sorted_weights: Tensor,
        unique_blocks: Tensor,
        counts: Tensor,
        active_q_up: Tensor,
        active_s_up: Tensor,
        active_q_down: Tensor,
        active_s_down: Tensor,
    ) -> tuple[Tensor, int, int]:
        """Exact Track A INT32-LUT inference dispatch (no_grad, alpha=1.0, per-block scales)."""
        x_int_all, x_scale_all = int8_act_quant(x_flat, eps=self.eps)
        outputs_per_group: list[Tensor] = []
        relu2_zeros = 0
        relu2_total = 0
        cursor = 0

        for local_idx, count in enumerate(counts.tolist()):
            end = cursor + count
            tok_ids = sorted_tokens[cursor:end]
            gate_w = sorted_weights[cursor:end].unsqueeze(-1)

            xi = x_int_all.index_select(0, tok_ids)
            xs = x_scale_all.index_select(0, tok_ids)
            h = F.linear(xi, active_q_up[local_idx]) * (xs * active_s_up[local_idx].reshape(1))
            h = F.relu(h)
            h = h * h

            relu2_zeros += int((h == 0).sum().item())
            relu2_total += h.numel()

            hi, hs = int8_act_quant(h, eps=self.eps)
            y_b = F.linear(hi, active_q_down[local_idx]) * (hs * active_s_down[local_idx].reshape(1) * gate_w)
            outputs_per_group.append(y_b)
            cursor = end

        y_cat = torch.cat(outputs_per_group, dim=0)
        out_flat = torch.zeros_like(x_flat)
        out_flat.index_add_(0, sorted_tokens, y_cat.to(out_flat.dtype))
        return out_flat, relu2_zeros, relu2_total

    def forward(
        self,
        x: Tensor,
        valid_token_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, FFNStats]:
        orig_shape = x.shape
        x_flat = x.reshape(-1, self.d_model)
        n_tokens = x_flat.shape[0]
        device = x.device

        valid_mask_flat: Tensor | None = None
        if valid_token_mask is not None:
            valid_mask_flat = valid_token_mask.reshape(-1).to(device=device, dtype=torch.bool)
            if valid_mask_flat.shape[0] != n_tokens:
                raise ValueError(
                    f"valid_token_mask length ({valid_mask_flat.shape[0]}) != n_tokens ({n_tokens})."
                )

        # 1. Routing: "aux" (Switch loss) vs "bias" (Loss-Free Dynamic Bias)
        router_logits = self.router(x_flat)
        router_probs = F.softmax(router_logits.float(), dim=-1)

        if self.load_balance_mode == "bias":
            assert self.router_bias is not None
            biased_scores = router_logits.float() + self.router_bias.unsqueeze(0)
            _, topk_idx = torch.topk(biased_scores, k=self.top_k, dim=-1)
            topk_vals = router_probs.gather(dim=-1, index=topk_idx)
            topk_weights = topk_vals / (topk_vals.sum(dim=-1, keepdim=True) + 1e-9)
        else:
            topk_vals, topk_idx = torch.topk(router_probs, k=self.top_k, dim=-1)
            topk_weights = topk_vals / (topk_vals.sum(dim=-1, keepdim=True) + 1e-9)

        flat_blocks = topk_idx.reshape(-1)
        if valid_mask_flat is not None:
            flat_valid = valid_mask_flat.unsqueeze(1).expand(-1, self.top_k).reshape(-1).to(torch.long)
            block_hits = torch.zeros(self.n_blocks, device=device, dtype=torch.long)
            block_hits.scatter_add_(0, flat_blocks, flat_valid)
            valid_slots = flat_valid.sum().float().clamp(min=1.0)
            f_i = block_hits.float() / valid_slots
        else:
            block_hits = torch.bincount(flat_blocks, minlength=self.n_blocks)
            f_i = block_hits.float() / float(n_tokens * self.top_k)

        if self.load_balance_mode == "bias":
            aux_loss = torch.zeros((), device=device, dtype=x.dtype)
        else:
            if valid_mask_flat is not None:
                m = valid_mask_flat.float().unsqueeze(-1)
                p_i = (router_probs * m).sum(dim=0) / m.sum().clamp(min=1.0)
            else:
                p_i = router_probs.mean(dim=0)
            aux_loss = (self.n_blocks * torch.sum(f_i * p_i)).to(x.dtype)

        # 2. Sort token-slot assignments by block ID
        flat_tokens = torch.arange(n_tokens, device=device).repeat_interleave(self.top_k)
        flat_weights = topk_weights.reshape(-1).to(x.dtype)

        order = torch.argsort(flat_blocks, stable=True)
        sorted_blocks = flat_blocks[order]
        sorted_tokens = flat_tokens[order]
        sorted_weights = flat_weights[order]

        unique_blocks, counts = torch.unique_consecutive(sorted_blocks, return_counts=True)

        # 3. Quantize activations & ONLY active Tier 1 blocks via independent scale_dims=(1, 2)
        if (
            self.use_bitlinear
            and self.bitlinear_alpha >= 1.0
            and not torch.is_grad_enabled()
            and x_flat.dtype == torch.float32
        ):
            w_up_sel = self.w_up.index_select(0, unique_blocks)
            w_down_sel = self.w_down.index_select(0, unique_blocks)
            q_up_act, s_up_act = ternary_quantize(w_up_sel.detach(), scale_dims=(1, 2), eps=self.eps)
            q_down_act, s_down_act = ternary_quantize(w_down_sel.detach(), scale_dims=(1, 2), eps=self.eps)
            out_flat, relu2_zeros, relu2_total = self._dispatch_exact_int_eval(
                x_flat, sorted_tokens, sorted_weights,
                unique_blocks, counts, q_up_act, s_up_act, q_down_act, s_down_act,
            )
        else:
            x_in = self._quantize_act(x_flat)
            active_w_up_q, active_w_down_q = self._quantize_active_blocks(unique_blocks)

            if self.ffn_dispatch == "vectorized":
                out_flat, relu2_zeros, relu2_total = self._dispatch_vectorized(
                    x_in, x_flat, sorted_tokens, sorted_weights,
                    unique_blocks, counts, active_w_up_q, active_w_down_q,
                )
            else:
                out_flat, relu2_zeros, relu2_total = self._dispatch_loop(
                    x_in, x_flat, sorted_tokens, sorted_weights,
                    unique_blocks, counts, active_w_up_q, active_w_down_q,
                )

        # 4. Tier 0 Shared Spine parallel path (always-on 1.58-bit Ternary + ReLU^2)
        shared_zeros: int | Tensor = 0
        shared_total = 0
        if self.shared_up is not None and self.shared_down is not None:
            h_s = F.relu(self.shared_up(x_flat))
            h_s = h_s * h_s
            with torch.no_grad():
                shared_zeros = (h_s == 0).sum()
                shared_total = h_s.numel()
            out_flat = out_flat + self.shared_down(h_s)

        # 5. Update Loss-Free router_bias after training forward (no grad)
        if self.training and self.load_balance_mode == "bias" and self.auto_update_router_bias:
            self.update_router_bias(block_hits)

        # 6. Detached routing & sparsity telemetry (single batched GPU->CPU sync!)
        with torch.no_grad():
            total_ffn_dim = float(self.d_shared + self.n_blocks * self.block_size)
            active_ffn_dim = float(self.d_shared + self.top_k * self.block_size)
            structural_active = active_ffn_dim / total_ffn_dim
            structural_skip = 1.0 - structural_active

            z_t1 = relu2_zeros.float() if isinstance(relu2_zeros, Tensor) else torch.tensor(float(relu2_zeros), device=device)
            z_sh = shared_zeros.float() if isinstance(shared_zeros, Tensor) else torch.tensor(float(shared_zeros), device=device)
            probs_nz = f_i.clamp(min=1e-12)
            ent_t = -(torch.where(f_i > 0, f_i * torch.log(probs_nz), torch.zeros_like(f_i))).sum()
            starved_t = (block_hits == 0).sum().float()
            min_hit_t = block_hits.min().float()
            max_hit_t = block_hits.max().float()
            if self.router_bias is not None:
                bmin_t = self.router_bias.min().float()
                bmax_t = self.router_bias.max().float()
            else:
                bmin_t = torch.zeros((), device=device)
                bmax_t = torch.zeros((), device=device)

            scalars = torch.stack(
                [aux_loss.detach().float(), z_t1, z_sh, ent_t, starved_t, min_hit_t, max_hit_t, bmin_t, bmax_t]
            ).tolist()
            aux_val, z1_val, zsh_val, entropy, starved_f, min_h_f, max_h_f, bias_min, bias_max = scalars

            combined_zeros = z1_val + zsh_val
            combined_total = relu2_total + shared_total
            intra_zero = combined_zeros / float(max(combined_total, 1))
            shared_zero_ratio = zsh_val / float(max(shared_total, 1)) if shared_total > 0 else 0.0
            effective_active = structural_active * (1.0 - intra_zero)

            max_entropy = math.log(self.n_blocks) if self.n_blocks > 1 else 1.0
            entropy_norm = entropy / max_entropy if max_entropy > 0 else 1.0

            stats = FFNStats(
                aux_loss=float(aux_val),
                structural_skip_ratio=structural_skip,
                structural_active_ratio=structural_active,
                intra_block_zero_ratio=intra_zero,
                effective_active_ffn_ratio=effective_active,
                router_entropy=float(entropy),
                router_entropy_norm=entropy_norm,
                min_block_hits=int(min_h_f),
                max_block_hits=int(max_h_f),
                dead_blocks=int(starved_f),
                block_hits=block_hits.detach(),
                starved_blocks=int(starved_f),
                router_bias_min=float(bias_min),
                router_bias_max=float(bias_max),
                shared_relu2_zero_ratio=shared_zero_ratio,
            )
            self.last_stats = stats

        return out_flat.view(orig_shape), aux_loss, stats


class DenseFFN(nn.Module):
    """Dense 2-matrix ReLU^2 FFN control baseline matching active parameters."""

    def __init__(self, cfg: MiniCoreConfig) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.d_ff = cfg.dense_d_ff
        self.use_bitlinear = cfg.use_bitlinear
        self.eps = 1e-5

        self.w_up = BitLinear(
            self.d_model, self.d_ff, bias=False,
            use_bitlinear=cfg.use_bitlinear, bitlinear_alpha=cfg.bitlinear_alpha,
        )
        self.w_down = BitLinear(
            self.d_ff, self.d_model, bias=False,
            use_bitlinear=cfg.use_bitlinear, bitlinear_alpha=cfg.bitlinear_alpha,
        )
        self.last_stats: FFNStats | None = None

    def forward(
        self,
        x: Tensor,
        valid_token_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, FFNStats]:
        del valid_token_mask
        h = self.w_up(x)
        h = F.relu(h)
        h = h * h

        with torch.no_grad():
            intra_zero = float((h == 0).float().mean().item())

        out = self.w_down(h)
        aux_loss = torch.zeros((), device=x.device, dtype=x.dtype)

        stats = FFNStats(
            aux_loss=0.0,
            structural_skip_ratio=0.0,
            structural_active_ratio=1.0,
            intra_block_zero_ratio=intra_zero,
            effective_active_ffn_ratio=1.0 - intra_zero,
            router_entropy=0.0,
            router_entropy_norm=1.0,
            min_block_hits=0,
            max_block_hits=0,
            dead_blocks=0,
            block_hits=None,
            starved_blocks=0,
            router_bias_min=0.0,
            router_bias_max=0.0,
            shared_relu2_zero_ratio=0.0,
        )
        self.last_stats = stats
        return out, aux_loss, stats
