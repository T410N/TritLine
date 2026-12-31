"""Sequence mixers: GatedLinearAttention (GLA) and SlidingWindowGQA + RoPE + optional QK-Norm."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .config import MiniCoreConfig
from .quant import BitLinear, RMSNorm


class RotaryEmbedding(nn.Module):
    """Rotary Positional Embedding (RoPE) supporting default & HF Llama-3 scaling (`EXAONE-4.0`)."""

    def __init__(
        self,
        head_dim: int,
        theta: float = 10000.0,
        rope_scaling: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE head_dim must be even, got {head_dim}.")
        self.head_dim = head_dim
        self.theta = float(theta)
        self.rope_scaling = dict(rope_scaling) if rope_scaling is not None else None

        inv_freq = 1.0 / (self.theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        if self.rope_scaling is not None:
            rtype = self.rope_scaling.get("rope_type", self.rope_scaling.get("type", "default"))
            if rtype == "llama3":
                # Exact HF transformers `_compute_llama3_parameters` (EXAONE-4.0-1.2B)
                factor = float(self.rope_scaling["factor"])
                low_freq_factor = float(self.rope_scaling["low_freq_factor"])
                high_freq_factor = float(self.rope_scaling["high_freq_factor"])
                old_context_len = float(self.rope_scaling["original_max_position_embeddings"])

                low_freq_wavelen = old_context_len / low_freq_factor
                high_freq_wavelen = old_context_len / high_freq_factor

                wavelen = 2.0 * math.pi / inv_freq
                inv_freq_llama = torch.where(wavelen > low_freq_wavelen, inv_freq / factor, inv_freq)
                smooth_factor = (old_context_len / wavelen - low_freq_factor) / (
                    high_freq_factor - low_freq_factor
                )
                smoothed_inv_freq = (
                    (1.0 - smooth_factor) * inv_freq_llama / factor + smooth_factor * inv_freq_llama
                )
                is_medium_freq = ~(wavelen < high_freq_wavelen) & ~(wavelen > low_freq_wavelen)
                inv_freq = torch.where(is_medium_freq, smoothed_inv_freq, inv_freq_llama)
            elif rtype != "default":
                raise ValueError(f"Unsupported rope_scaling rope_type: {rtype!r}")

        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def get_cos_sin(self, positions: Tensor) -> tuple[Tensor, Tensor]:
        freqs = torch.outer(positions.float(), self.inv_freq.to(positions.device))
        emb = torch.cat([freqs, freqs], dim=-1)
        cos = emb.cos().unsqueeze(0).unsqueeze(0)
        sin = emb.sin().unsqueeze(0).unsqueeze(0)
        return cos, sin

    @staticmethod
    def _rotate_half(x: Tensor) -> Tensor:
        half = x.shape[-1] // 2
        return torch.cat([-x[..., half:], x[..., :half]], dim=-1)

    def apply(self, x: Tensor, positions: Tensor) -> Tensor:
        cos, sin = self.get_cos_sin(positions)
        x_f32 = x.float()
        rotated = x_f32 * cos + self._rotate_half(x_f32) * sin
        return rotated.to(x.dtype)


class GatedLinearAttention(nn.Module):
    """Overflow-free Gated Linear Attention with O(1) fixed-size recurrent state and optional QK-Norm."""

    def __init__(self, cfg: MiniCoreConfig) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.resolved_gla_n_heads
        self.head_dim = cfg.resolved_gla_head_dim
        self.state_update_rule = cfg.gla_state_update
        self.use_qk_norm = cfg.effective_qk_norm

        self.q_proj = BitLinear(
            self.d_model, self.d_model, bias=False,
            use_bitlinear=cfg.use_bitlinear, bitlinear_alpha=cfg.bitlinear_alpha,
        )
        self.k_proj = BitLinear(
            self.d_model, self.d_model, bias=False,
            use_bitlinear=cfg.use_bitlinear, bitlinear_alpha=cfg.bitlinear_alpha,
        )
        self.v_proj = BitLinear(
            self.d_model, self.d_model, bias=False,
            use_bitlinear=cfg.use_bitlinear, bitlinear_alpha=cfg.bitlinear_alpha,
        )
        self.o_proj = BitLinear(
            self.d_model, self.d_model, bias=False,
            use_bitlinear=cfg.use_bitlinear, bitlinear_alpha=cfg.bitlinear_alpha,
        )

        if self.use_qk_norm:
            self.q_norm: RMSNorm | None = RMSNorm(self.head_dim, eps=cfg.norm_eps)
            self.k_norm: RMSNorm | None = RMSNorm(self.head_dim, eps=cfg.norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None

        self.decay_proj = nn.Linear(self.d_model, self.n_heads, bias=True)
        nn.init.normal_(self.decay_proj.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.decay_proj.bias, cfg.gla_decay_bias_init)

        self.sub_ln = RMSNorm(self.d_model, eps=cfg.norm_eps)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        return torch.zeros(
            batch_size, self.n_heads, self.head_dim, self.head_dim, device=device, dtype=dtype
        )

    def _project_qkv_decay(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = F.normalize(F.silu(q), p=2, dim=-1, eps=1e-6)
        k = F.normalize(F.silu(k), p=2, dim=-1, eps=1e-6)

        decay_logits = self.decay_proj(x).transpose(1, 2)
        return q, k, v, decay_logits

    def _update_state_step(
        self,
        state: Tensor,
        k_t: Tensor,
        v_t: Tensor,
        alpha_t: Tensor,
    ) -> Tensor:
        if self.state_update_rule == "gla":
            return alpha_t * state + torch.einsum("bhm,bhn->bhmn", k_t, v_t)
        if self.state_update_rule == "deltanet":
            raise NotImplementedError("DeltaNet error-correction state update is reserved.")
        raise ValueError(f"Unknown state_update_rule: {self.state_update_rule}")

    def _forward_chunkwise(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        log_alpha: Tensor,
        state: Tensor | None,
        return_state: bool,
        chunk_size: int = 64,
    ) -> tuple[Tensor, Tensor | None]:
        """Exact O(S * C) chunkwise parallel GLA (algebraically equivalent to full SxS & step())."""
        bsz, n_heads, seq_len, head_dim = q.shape
        compute_dtype = q.dtype if q.dtype in (torch.bfloat16, torch.float16) else torch.float32
        pad = (chunk_size - (seq_len % chunk_size)) % chunk_size
        if pad > 0:
            q_in = F.pad(q, (0, 0, 0, pad))
            k_in = F.pad(k, (0, 0, 0, pad))
            v_in = F.pad(v, (0, 0, 0, pad))
            la_in = F.pad(log_alpha, (0, pad), value=0.0)
        else:
            q_in, k_in, v_in, la_in = q, k, v, log_alpha

        n_chunks = (seq_len + pad) // chunk_size
        q_c = q_in.to(compute_dtype).view(bsz, n_heads, n_chunks, chunk_size, head_dim)
        k_c = k_in.to(compute_dtype).view(bsz, n_heads, n_chunks, chunk_size, head_dim)
        v_c = v_in.to(compute_dtype).view(bsz, n_heads, n_chunks, chunk_size, head_dim)
        la_c = la_in.view(bsz, n_heads, n_chunks, chunk_size)

        # Intra-chunk cumulative log-decay in FP32 (strictly <= 0 -> overflow-free)
        g_c = torch.cumsum(la_c, dim=-1)  # [B, H, M, C]
        causal_mask = torch.ones(chunk_size, chunk_size, device=q.device, dtype=torch.bool).tril()
        diff = g_c.unsqueeze(-1) - g_c.unsqueeze(-2)
        safe_diff = torch.where(causal_mask, diff, torch.zeros_like(diff))
        decay_mat = (torch.exp(safe_diff) * causal_mask.to(safe_diff.dtype)).to(compute_dtype)

        # Parallel intra-chunk output across all M chunks
        intra_scores = torch.matmul(q_c, k_c.transpose(-2, -1)) * decay_mat
        y_intra = torch.matmul(intra_scores, v_c).float()

        # Parallel chunk summary states: Delta_S[m] = (K_m * exp(g_end - g_m))^T @ V_m
        g_end = g_c[..., -1:]  # [B, H, M, 1]
        tail_decay = torch.exp(g_end - g_c).unsqueeze(-1).to(compute_dtype)
        delta_s = torch.matmul((k_c * tail_decay).transpose(-2, -1), v_c).float()

        chunk_decay = torch.exp(g_end).unsqueeze(-1)  # [B, H, M, 1, 1] FP32
        q_decay = torch.exp(g_c).unsqueeze(-1)        # [B, H, M, C, 1] FP32

        s_cur = (
            state.float()
            if state is not None
            else torch.zeros(bsz, n_heads, head_dim, head_dim, device=q.device, dtype=torch.float32)
        )
        q_c_f32 = q_c.float()
        inter_outs: list[Tensor] = []
        for m in range(n_chunks):
            inter_outs.append(torch.matmul(q_c_f32[:, :, m], s_cur) * q_decay[:, :, m])
            if m + 1 < n_chunks or return_state:
                if pad > 0 and m + 1 == n_chunks and return_state:
                    valid_len = chunk_size - pad
                    g_last_v = g_c[:, :, m, valid_len - 1 : valid_len]
                    td_v = torch.exp(g_last_v - g_c[:, :, m, :valid_len]).unsqueeze(-1)
                    ds_v = torch.matmul(
                        (k_c[:, :, m, :valid_len].float() * td_v).transpose(-2, -1),
                        v_c[:, :, m, :valid_len].float(),
                    )
                    s_cur = torch.exp(g_last_v).unsqueeze(-1) * s_cur + ds_v
                else:
                    s_cur = chunk_decay[:, :, m] * s_cur + delta_s[:, :, m]

        y = (y_intra + torch.stack(inter_outs, dim=2)).view(bsz, n_heads, n_chunks * chunk_size, head_dim)
        if pad > 0:
            y = y[:, :, :seq_len, :]
        next_state = s_cur.to(state.dtype if state is not None else q.dtype) if return_state else None
        return y, next_state

    def forward(
        self,
        x: Tensor,
        state: Tensor | None = None,
        return_state: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        if self.state_update_rule != "gla":
            raise NotImplementedError(f"Parallel forward for '{self.state_update_rule}' is reserved.")

        bsz, seq_len, _ = x.shape
        q, k, v, decay_logits = self._project_qkv_decay(x)

        log_alpha = F.logsigmoid(decay_logits.float())
        if seq_len > 64:
            y, next_state = self._forward_chunkwise(
                q, k, v, log_alpha, state=state, return_state=return_state, chunk_size=64
            )
            y = y.to(x.dtype).transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
            out = self.o_proj(self.sub_ln(y))
            return out, next_state

        cum_log_alpha = torch.cumsum(log_alpha, dim=-1)

        causal_mask = torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool).tril()
        diff = cum_log_alpha.unsqueeze(-1) - cum_log_alpha.unsqueeze(-2)
        safe_diff = torch.where(causal_mask, diff, torch.zeros_like(diff))
        decay_mat = torch.exp(safe_diff) * causal_mask.to(safe_diff.dtype)

        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * decay_mat
        y = torch.matmul(scores, v.float())

        if state is not None:
            init_decay = torch.exp(cum_log_alpha).unsqueeze(-1)
            y_init = torch.matmul(q.float(), state.float()) * init_decay
            y = y + y_init

        next_state: Tensor | None = None
        if return_state:
            last_cum = cum_log_alpha[:, :, -1:]
            tail_decay = torch.exp(last_cum - cum_log_alpha).unsqueeze(-1)
            weighted_k = k.float() * tail_decay
            next_state_f32 = torch.matmul(weighted_k.transpose(-2, -1), v.float())
            if state is not None:
                prev_decay = torch.exp(last_cum).unsqueeze(-1)
                next_state_f32 = next_state_f32 + prev_decay * state.float()
            next_state = next_state_f32.to(state.dtype if state is not None else x.dtype)

        y = y.to(x.dtype).transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        out = self.o_proj(self.sub_ln(y))
        return out, next_state

    def step(
        self,
        x_t: Tensor,
        state: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        squeeze_seq = x_t.dim() == 2
        if squeeze_seq:
            x_t = x_t.unsqueeze(1)
        bsz, seq_len, _ = x_t.shape
        if seq_len != 1:
            raise ValueError(f"GLA.step() expects seq_len=1, got {seq_len}.")

        if state is None:
            state = self.init_state(bsz, x_t.device, x_t.dtype)

        q, k, v, decay_logits = self._project_qkv_decay(x_t)
        q_t = q[:, :, 0, :].float()
        k_t = k[:, :, 0, :].float()
        v_t = v[:, :, 0, :].float()
        alpha_t = torch.sigmoid(decay_logits[:, :, 0].float()).unsqueeze(-1).unsqueeze(-1)

        next_state_f32 = self._update_state_step(state.float(), k_t, v_t, alpha_t)
        y_t = torch.einsum("bhm,bhmn->bhn", q_t, next_state_f32)

        y_t = y_t.to(x_t.dtype).contiguous().view(bsz, 1, self.d_model)
        out_t = self.o_proj(self.sub_ln(y_t))
        if squeeze_seq:
            out_t = out_t.squeeze(1)
        return out_t, next_state_f32.to(state.dtype)


@dataclass
class SlidingWindowKVState:
    """Bounded ring-buffer KV cache for O(W) memory SlidingWindowGQA."""

    k_cache: Tensor
    v_cache: Tensor
    pos: int = 0

    def clone(self) -> SlidingWindowKVState:
        return SlidingWindowKVState(
            k_cache=self.k_cache.clone(),
            v_cache=self.v_cache.clone(),
            pos=self.pos,
        )


class SlidingWindowGQA(nn.Module):
    """Grouped-Query Attention with hard sliding-window cap, RoPE, and optional QK-Norm."""

    def __init__(self, cfg: MiniCoreConfig) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.resolved_gqa_n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.n_rep = self.n_heads // self.n_kv_heads
        self.head_dim = cfg.resolved_gqa_head_dim
        self.window_size = cfg.window_size
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.use_qk_norm = cfg.effective_qk_norm

        kv_dim = self.n_kv_heads * self.head_dim
        self.q_proj = BitLinear(
            self.d_model, self.d_model, bias=False,
            use_bitlinear=cfg.use_bitlinear, bitlinear_alpha=cfg.bitlinear_alpha,
        )
        self.k_proj = BitLinear(
            self.d_model, kv_dim, bias=False,
            use_bitlinear=cfg.use_bitlinear, bitlinear_alpha=cfg.bitlinear_alpha,
        )
        self.v_proj = BitLinear(
            self.d_model, kv_dim, bias=False,
            use_bitlinear=cfg.use_bitlinear, bitlinear_alpha=cfg.bitlinear_alpha,
        )
        self.o_proj = BitLinear(
            self.d_model, self.d_model, bias=False,
            use_bitlinear=cfg.use_bitlinear, bitlinear_alpha=cfg.bitlinear_alpha,
        )

        if self.use_qk_norm:
            self.q_norm: RMSNorm | None = RMSNorm(self.head_dim, eps=cfg.norm_eps)
            self.k_norm: RMSNorm | None = RMSNorm(self.head_dim, eps=cfg.norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None

        self.rope = RotaryEmbedding(self.head_dim, theta=cfg.rope_theta, rope_scaling=cfg.rope_scaling)
        self.sub_ln: RMSNorm | None = (
            RMSNorm(self.d_model, eps=cfg.norm_eps) if cfg.effective_gqa_sub_ln else None
        )

    def init_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> SlidingWindowKVState:
        return SlidingWindowKVState(
            k_cache=torch.zeros(
                batch_size, self.n_kv_heads, self.window_size, self.head_dim, device=device, dtype=dtype
            ),
            v_cache=torch.zeros(
                batch_size, self.n_kv_heads, self.window_size, self.head_dim, device=device, dtype=dtype
            ),
            pos=0,
        )

    def _repeat_kv(self, x: Tensor) -> Tensor:
        if self.n_rep == 1:
            return x
        bsz, n_kv, seq_len, hd = x.shape
        return (
            x[:, :, None, :, :]
            .expand(bsz, n_kv, self.n_rep, seq_len, hd)
            .reshape(bsz, self.n_heads, seq_len, hd)
        )

    def _extract_ordered_cache(
        self,
        state: SlidingWindowKVState,
    ) -> tuple[Tensor, Tensor, Tensor]:
        w = self.window_size
        pos = state.pos
        device = state.k_cache.device
        if pos == 0:
            return (
                state.k_cache[:, :, :0, :],
                state.v_cache[:, :, :0, :],
                torch.empty(0, device=device, dtype=torch.long),
            )
        if pos <= w:
            return (
                state.k_cache[:, :, :pos, :],
                state.v_cache[:, :, :pos, :],
                torch.arange(0, pos, device=device, dtype=torch.long),
            )
        start = pos % w
        idx = (torch.arange(w, device=device, dtype=torch.long) + start) % w
        return (
            state.k_cache.index_select(2, idx),
            state.v_cache.index_select(2, idx),
            torch.arange(pos - w, pos, device=device, dtype=torch.long),
        )

    def forward(
        self,
        x: Tensor,
        state: SlidingWindowKVState | None = None,
        return_state: bool = False,
    ) -> tuple[Tensor, SlidingWindowKVState | None]:
        bsz, seq_len, _ = x.shape
        device = x.device
        pos_offset = state.pos if state is not None else 0

        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q_pos = torch.arange(pos_offset, pos_offset + seq_len, device=device, dtype=torch.long)
        q = self.rope.apply(q, q_pos)
        k = self.rope.apply(k, q_pos)

        if state is not None and state.pos > 0:
            k_past, v_past, past_pos = self._extract_ordered_cache(state)
            k_all = torch.cat([k_past, k], dim=2)
            v_all = torch.cat([v_past, v], dim=2)
            k_pos = torch.cat([past_pos, q_pos], dim=0)
        else:
            k_all, v_all, k_pos = k, v, q_pos

        k_exp = self._repeat_kv(k_all)
        v_exp = self._repeat_kv(v_all)

        delta = q_pos.unsqueeze(1) - k_pos.unsqueeze(0)
        mask = (delta >= 0) & (delta < self.window_size)

        if (
            x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16)
            and (state is None or state.pos == 0)
        ):
            if seq_len <= self.window_size:
                y = F.scaled_dot_product_attention(
                    q.to(x.dtype), k_exp.to(x.dtype), v_exp.to(x.dtype), is_causal=True
                )
            else:
                y = F.scaled_dot_product_attention(
                    q.to(x.dtype),
                    k_exp.to(x.dtype),
                    v_exp.to(x.dtype),
                    attn_mask=mask.unsqueeze(0).unsqueeze(0),
                )
        else:
            scores = torch.matmul(q.float(), k_exp.float().transpose(-2, -1)) * self.scale
            scores = scores.masked_fill(~mask.unsqueeze(0).unsqueeze(0), float("-inf"))
            attn = F.softmax(scores, dim=-1)
            y = torch.matmul(attn, v_exp.float()).to(x.dtype)

        next_state: SlidingWindowKVState | None = None
        if return_state:
            next_state = (
                state.clone()
                if state is not None
                else self.init_state(bsz, device, x.dtype)
            )
            w = self.window_size
            write_count = min(seq_len, w)
            start_offset = seq_len - write_count
            abs_positions = torch.arange(
                pos_offset + start_offset,
                pos_offset + seq_len,
                device=device,
                dtype=torch.long,
            )
            slots = abs_positions % w
            next_state.k_cache[:, :, slots, :] = k[:, :, start_offset:, :].to(next_state.k_cache.dtype)
            next_state.v_cache[:, :, slots, :] = v[:, :, start_offset:, :].to(next_state.v_cache.dtype)
            next_state.pos = pos_offset + seq_len

        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        if self.sub_ln is not None:
            y = self.sub_ln(y)
        out = self.o_proj(y)
        return out, next_state

    def step(
        self,
        x_t: Tensor,
        state: SlidingWindowKVState | None = None,
    ) -> tuple[Tensor, SlidingWindowKVState]:
        squeeze_seq = x_t.dim() == 2
        if squeeze_seq:
            x_t = x_t.unsqueeze(1)
        bsz, seq_len, _ = x_t.shape
        if seq_len != 1:
            raise ValueError(f"SlidingWindowGQA.step() expects seq_len=1, got {seq_len}.")

        if state is None:
            state = self.init_state(bsz, x_t.device, x_t.dtype)

        pos = state.pos
        pos_tensor = torch.tensor([pos], device=x_t.device, dtype=torch.long)

        q_t = self.q_proj(x_t).view(bsz, 1, self.n_heads, self.head_dim).transpose(1, 2)
        k_t = self.k_proj(x_t).view(bsz, 1, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v_t = self.v_proj(x_t).view(bsz, 1, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.q_norm is not None and self.k_norm is not None:
            q_t = self.q_norm(q_t)
            k_t = self.k_norm(k_t)

        q_t = self.rope.apply(q_t, pos_tensor)
        k_t = self.rope.apply(k_t, pos_tensor)

        slot = pos % self.window_size
        state.k_cache[:, :, slot, :] = k_t[:, :, 0, :].to(state.k_cache.dtype)
        state.v_cache[:, :, slot, :] = v_t[:, :, 0, :].to(state.v_cache.dtype)
        state.pos = pos + 1

        valid_len = min(state.pos, self.window_size)
        if state.pos <= self.window_size:
            k_active = state.k_cache[:, :, :valid_len, :]
            v_active = state.v_cache[:, :, :valid_len, :]
        else:
            k_active = state.k_cache
            v_active = state.v_cache

        k_exp = self._repeat_kv(k_active)
        v_exp = self._repeat_kv(v_active)

        scores = torch.matmul(q_t.float(), k_exp.float().transpose(-2, -1)) * self.scale
        attn = F.softmax(scores, dim=-1)
        y_t = torch.matmul(attn, v_exp.float()).to(x_t.dtype)

        y_t = y_t.transpose(1, 2).contiguous().view(bsz, 1, self.d_model)
        if self.sub_ln is not None:
            y_t = self.sub_ln(y_t)
        out_t = self.o_proj(y_t)
        if squeeze_seq:
            out_t = out_t.squeeze(1)
        return out_t, state
