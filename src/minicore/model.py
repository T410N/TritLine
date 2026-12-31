"""HybridBlock and CPUNativeLM supporting v0.1, v0.2, and v0.3 (QK-Reorder-LN, TwoStageLMHead, QAT annealing)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .config import MiniCoreConfig
from .ffn import DenseFFN, FFNStats, SparseMicroBlockFFN
from .lm_head import TwoStageLMHead
from .mixers import GatedLinearAttention, SlidingWindowGQA, SlidingWindowKVState
from .pkm import PKMStats, ProductKeyMemory
from .quant import BitLinear, RMSNorm, ternary_quantize

LayerState = Tensor | SlidingWindowKVState | None


class PKMMemoryHook(nn.Module):
    """Backward-compatible base hook interface superseded by `ProductKeyMemory`."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model

    def forward(self, x: Tensor) -> Tensor:
        raise NotImplementedError("Use `ProductKeyMemory` via `cfg.use_pkm = True`.")


class HybridBlock(nn.Module):
    """Single MiniCore/TritLine block supporting Pre-LN (v0.1/v0.2) and QK-Reorder-LN (v0.3 EXAONE-4.0)."""

    def __init__(self, cfg: MiniCoreConfig, layer_idx: int, layer_type: str) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = layer_type
        self.norm_placement = cfg.norm_placement

        if self.norm_placement == "qk_reorder_ln":
            # HF Exaone4DecoderLayer / OLMo-2 style: post-sublayer norms, no pre-sublayer norms
            self.norm1: RMSNorm | None = None
            self.norm2: RMSNorm | None = None
            self.post_mixer_norm: RMSNorm | None = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
            self.post_ffn_norm: RMSNorm | None = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        else:
            self.norm1 = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
            self.norm2 = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
            self.post_mixer_norm = None
            self.post_ffn_norm = None

        if layer_type == "gla":
            self.mixer: GatedLinearAttention | SlidingWindowGQA = GatedLinearAttention(cfg)
        elif layer_type == "gqa":
            self.mixer = SlidingWindowGQA(cfg)
        else:
            raise ValueError(f"Unsupported layer_type: {layer_type}")

        if cfg.dense_ffn:
            self.ffn: SparseMicroBlockFFN | DenseFFN = DenseFFN(cfg)
        else:
            self.ffn = SparseMicroBlockFFN(cfg)

        self.pkm_memory: ProductKeyMemory | None = (
            ProductKeyMemory(cfg)
            if (cfg.use_pkm and layer_idx == cfg.resolved_pkm_layer_idx)
            else None
        )

    def init_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> LayerState:
        return self.mixer.init_state(batch_size, device, dtype)

    def forward(
        self,
        x: Tensor,
        state: LayerState = None,
        return_state: bool = False,
        apply_pkm: bool = True,
        valid_token_mask: Tensor | None = None,
    ) -> tuple[Tensor, LayerState, Tensor, FFNStats]:
        if self.norm_placement == "qk_reorder_ln":
            assert self.post_mixer_norm is not None and self.post_ffn_norm is not None
            mixed, next_state = self.mixer(x, state=state, return_state=return_state)
            x = x + self.post_mixer_norm(mixed)
            if valid_token_mask is not None:
                ffn_out, aux_loss, ffn_stats = self.ffn(x, valid_token_mask=valid_token_mask)
            else:
                ffn_out, aux_loss, ffn_stats = self.ffn(x)
            x = x + self.post_ffn_norm(ffn_out)
        else:
            assert self.norm1 is not None and self.norm2 is not None
            mixed, next_state = self.mixer(self.norm1(x), state=state, return_state=return_state)
            x = x + mixed
            ffn_in = self.norm2(x)
            if valid_token_mask is not None:
                ffn_out, aux_loss, ffn_stats = self.ffn(ffn_in, valid_token_mask=valid_token_mask)
            else:
                ffn_out, aux_loss, ffn_stats = self.ffn(ffn_in)
            x = x + ffn_out

        if apply_pkm and self.pkm_memory is not None:
            x = x + self.pkm_memory(x)

        return x, next_state, aux_loss, ffn_stats

    def step(
        self,
        x_t: Tensor,
        state: LayerState = None,
    ) -> tuple[Tensor, LayerState, Tensor, FFNStats]:
        if self.norm_placement == "qk_reorder_ln":
            assert self.post_mixer_norm is not None and self.post_ffn_norm is not None
            mixed, next_state = self.mixer.step(x_t, state=state)
            x_t = x_t + self.post_mixer_norm(mixed)
            ffn_out, aux_loss, ffn_stats = self.ffn(x_t)
            x_t = x_t + self.post_ffn_norm(ffn_out)
        else:
            assert self.norm1 is not None and self.norm2 is not None
            mixed, next_state = self.mixer.step(self.norm1(x_t), state=state)
            x_t = x_t + mixed
            ffn_out, aux_loss, ffn_stats = self.ffn(self.norm2(x_t))
            x_t = x_t + ffn_out

        if self.pkm_memory is not None:
            x_t = x_t + self.pkm_memory(x_t)

        return x_t, next_state, aux_loss, ffn_stats


@dataclass
class LMOutput:
    """Structured output returned by `CPUNativeLM.forward`."""

    logits: Tensor
    loss: Tensor | None = None
    ce_loss: Tensor | None = None
    aux_loss: Tensor | None = None
    states: list[LayerState] | None = None
    telemetry: dict[str, Any] | None = None
    hidden_states: list[Tensor] | None = None


class CPUNativeLM(nn.Module):
    """MiniCore / TritLine CPU-Native Hybrid Language Model (v0.1, v0.2, v0.3)."""

    def __init__(self, cfg: MiniCoreConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_types = cfg.resolved_layer_types()

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(
            [
                HybridBlock(cfg, layer_idx=i, layer_type=lt)
                for i, lt in enumerate(self.layer_types)
            ]
        )
        self.norm_f = RMSNorm(cfg.d_model, eps=cfg.norm_eps)

        if cfg.hot_vocab_size > 0:
            self.lm_head: nn.Linear | TwoStageLMHead = TwoStageLMHead(
                d_model=cfg.d_model,
                vocab_size=cfg.vocab_size,
                hot_vocab_size=cfg.hot_vocab_size,
                conf_threshold=cfg.hot_conf_threshold,
            )
        else:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        if not self.cfg.tie_embeddings:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)

        resid_std = 0.02 / math.sqrt(2.0 * self.cfg.n_layers)
        for block in self.blocks:
            nn.init.normal_(block.mixer.o_proj.weight, mean=0.0, std=resid_std)
            if isinstance(block.ffn, SparseMicroBlockFFN):
                nn.init.normal_(block.ffn.w_down, mean=0.0, std=resid_std)
                if block.ffn.shared_down is not None:
                    nn.init.normal_(block.ffn.shared_down.weight, mean=0.0, std=resid_std)
            else:
                nn.init.normal_(block.ffn.w_down.weight, mean=0.0, std=resid_std)

    def set_bitlinear_alpha(self, alpha: float) -> None:
        """Set gradual QAT annealing factor (`0.0` = FP, `1.0` = full 1.58-bit/INT8 STE)."""
        a = float(alpha)
        if not (0.0 <= a <= 1.0):
            raise ValueError(f"bitlinear_alpha must be in [0.0, 1.0], got {alpha}.")
        self.cfg.bitlinear_alpha = a
        for mod in self.modules():
            if isinstance(mod, (BitLinear, SparseMicroBlockFFN, ProductKeyMemory)):
                mod.bitlinear_alpha = a

    def init_states(
        self,
        batch_size: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> list[LayerState]:
        dev = device if device is not None else self.tok_emb.weight.device
        dt = dtype if dtype is not None else self.tok_emb.weight.dtype
        return [block.init_state(batch_size, dev, dt) for block in self.blocks]

    def reset_pkm_coverage(self) -> None:
        for block in self.blocks:
            if block.pkm_memory is not None:
                block.pkm_memory.reset_coverage_stats()

    def _collect_pkm_stats(self) -> PKMStats | None:
        for block in self.blocks:
            if block.pkm_memory is not None and block.pkm_memory.last_stats is not None:
                return block.pkm_memory.last_stats
        return None

    def _aggregate_telemetry(self, stats_list: list[FFNStats]) -> dict[str, Any]:
        if not stats_list:
            return {}
        n = float(len(stats_list))
        starved_total = sum(s.starved_blocks for s in stats_list)
        tel: dict[str, Any] = {
            "aux_loss": sum(s.aux_loss for s in stats_list) / n,
            "structural_skip_ratio": sum(s.structural_skip_ratio for s in stats_list) / n,
            "structural_active_ratio": sum(s.structural_active_ratio for s in stats_list) / n,
            "intra_block_zero_ratio": sum(s.intra_block_zero_ratio for s in stats_list) / n,
            "effective_active_ffn_ratio": sum(s.effective_active_ffn_ratio for s in stats_list) / n,
            "router_entropy": sum(s.router_entropy for s in stats_list) / n,
            "router_entropy_norm": sum(s.router_entropy_norm for s in stats_list) / n,
            "min_block_hits": min(s.min_block_hits for s in stats_list),
            "max_block_hits": max(s.max_block_hits for s in stats_list),
            "dead_blocks_total": starved_total,
            "starved_blocks": starved_total,
            "starved_blocks_avg": starved_total / n,
            "router_bias_min": min(s.router_bias_min for s in stats_list),
            "router_bias_max": max(s.router_bias_max for s in stats_list),
            "bitlinear_alpha": self.cfg.bitlinear_alpha,
        }
        pkm_stats = self._collect_pkm_stats()
        if pkm_stats is not None:
            tel.update(
                {
                    "pkm_slot_coverage_pct": pkm_stats.pkm_slot_coverage_pct,
                    "pkm_unique_slots_seen": pkm_stats.pkm_unique_slots_seen,
                    "pkm_batch_unique_slots": pkm_stats.pkm_batch_unique_slots,
                    "pkm_entropy": pkm_stats.pkm_entropy,
                    "pkm_entropy_norm": pkm_stats.pkm_entropy_norm,
                    "pkm_gate": pkm_stats.pkm_gate,
                }
            )
        else:
            tel.update(
                {
                    "pkm_slot_coverage_pct": 0.0,
                    "pkm_unique_slots_seen": 0,
                    "pkm_batch_unique_slots": 0,
                    "pkm_entropy": 0.0,
                    "pkm_entropy_norm": 0.0,
                    "pkm_gate": 0.0,
                }
            )
        return tel

    @torch.no_grad()
    def ternary_weight_distribution(self) -> dict[str, float]:
        neg = 0
        zero = 0
        pos = 0
        total = 0

        for module in self.modules():
            if isinstance(module, BitLinear) and module.use_bitlinear:
                q, _ = ternary_quantize(module.weight.detach().float(), scale_dims=None, eps=module.eps)
                neg += int((q < 0).sum().item())
                zero += int((q == 0).sum().item())
                pos += int((q > 0).sum().item())
                total += q.numel()
            elif isinstance(module, SparseMicroBlockFFN) and module.use_bitlinear:
                for param in (module.w_up, module.w_down):
                    q, _ = ternary_quantize(param.detach().float(), scale_dims=(1, 2), eps=module.eps)
                    neg += int((q < 0).sum().item())
                    zero += int((q == 0).sum().item())
                    pos += int((q > 0).sum().item())
                    total += q.numel()

        if total == 0:
            return {"neg1": 0.0, "zero": 0.0, "pos1": 0.0, "total_trits": 0}
        return {
            "neg1": neg / total,
            "zero": zero / total,
            "pos1": pos / total,
            "total_trits": total,
        }

    def forward(
        self,
        input_ids: Tensor,
        targets: Tensor | None = None,
        states: list[LayerState] | None = None,
        return_states: bool = False,
        return_hidden_states: bool = False,
        valid_token_mask: Tensor | None = None,
    ) -> LMOutput:
        x = self.tok_emb(input_ids)
        vtm: Tensor | None = (
            valid_token_mask.to(device=x.device, dtype=torch.bool)
            if valid_token_mask is not None
            else None
        )
        next_states: list[LayerState] | None = [] if return_states else None
        hidden_states: list[Tensor] | None = [] if return_hidden_states else None
        aux_losses: list[Tensor] = []
        stats_list: list[FFNStats] = []

        use_ckpt = (
            self.training
            and self.cfg.gradient_checkpointing
            and states is None
            and not return_states
        )

        for idx, block in enumerate(self.blocks):
            layer_state = states[idx] if states is not None else None
            if use_ckpt:
                # Defer router_bias mutation until after this block's backward completes so
                # forward and checkpoint recompute see bit-identical router_bias & bucket shapes.
                # Run pkm_memory outside grad_checkpoint so FFN atomic index_add_ 1-ULP variance
                # can never alter PKM unique_slot count between forward and recompute.
                def _run_block(
                    inp: Tensor,
                    blk: HybridBlock = block,
                    mask_ref: Tensor | None = vtm,
                ) -> tuple[Tensor, Tensor]:
                    ffn_mod = blk.ffn
                    has_auto = hasattr(ffn_mod, "auto_update_router_bias")
                    prev_auto = getattr(ffn_mod, "auto_update_router_bias", False)
                    if has_auto:
                        ffn_mod.auto_update_router_bias = False
                    try:
                        out_h, _, al, _ = blk(
                            inp,
                            state=None,
                            return_state=False,
                            apply_pkm=False,
                            valid_token_mask=mask_ref,
                        )
                        return out_h, al
                    finally:
                        if has_auto:
                            ffn_mod.auto_update_router_bias = prev_auto

                x_in_ckpt = x
                x, aux_loss = grad_checkpoint(_run_block, x_in_ckpt, use_reentrant=False)
                if block.pkm_memory is not None:
                    x = x + block.pkm_memory(x)
                new_state = None
                stats = block.ffn.last_stats
                assert stats is not None
                if (
                    getattr(block.ffn, "load_balance_mode", None) == "bias"
                    and getattr(block.ffn, "auto_update_router_bias", False)
                    and stats.block_hits is not None
                    and x_in_ckpt.requires_grad
                ):
                    hits_ref = stats.block_hits
                    ffn_ref = block.ffn

                    def _post_bwd_bias_hook(
                        _grad: Tensor, _ffn: Any = ffn_ref, _hits: Tensor = hits_ref
                    ) -> None:
                        _ffn.update_router_bias(_hits)

                    x_in_ckpt.register_hook(_post_bwd_bias_hook)
            else:
                x, new_state, aux_loss, stats = block(
                    x,
                    state=layer_state,
                    return_state=return_states,
                    valid_token_mask=vtm,
                )
            aux_losses.append(aux_loss)
            stats_list.append(stats)
            if next_states is not None:
                next_states.append(new_state)
            if hidden_states is not None:
                hidden_states.append(x)

        x = self.norm_f(x)
        logits = self.lm_head(x)

        mean_aux_loss = torch.stack(aux_losses).mean()
        ce_loss: Tensor | None = None
        total_loss: Tensor | None = None
        if targets is not None:
            ce_loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )
            aux_weight = self.cfg.aux_loss_coef if self.cfg.load_balance_mode == "aux" else 0.0
            total_loss = ce_loss + aux_weight * mean_aux_loss

        return LMOutput(
            logits=logits,
            loss=total_loss,
            ce_loss=ce_loss,
            aux_loss=mean_aux_loss,
            states=next_states,
            telemetry=self._aggregate_telemetry(stats_list),
            hidden_states=hidden_states,
        )

    def step(
        self,
        token_ids: Tensor,
        states: list[LayerState] | None = None,
    ) -> tuple[Tensor, list[LayerState], dict[str, Any]]:
        if token_ids.dim() == 1:
            token_ids = token_ids.unsqueeze(1)
        if token_ids.size(1) != 1:
            raise ValueError(f"CPUNativeLM.step() expects seq_len=1, got {token_ids.size(1)}.")

        bsz = token_ids.size(0)
        x = self.tok_emb(token_ids)
        if states is None:
            states = self.init_states(bsz, device=x.device, dtype=x.dtype)

        next_states: list[LayerState] = []
        stats_list: list[FFNStats] = []
        for idx, block in enumerate(self.blocks):
            x, new_state, _, stats = block.step(x, state=states[idx])
            next_states.append(new_state)
            stats_list.append(stats)

        x = self.norm_f(x)
        logits = self.lm_head(x)
        return logits, next_states, self._aggregate_telemetry(stats_list)

    @torch.no_grad()
    def generate(
        self,
        input_ids: Tensor,
        max_new_tokens: int,
        temperature: float = 0.0,
        top_k: int | None = None,
        eos_token_id: int | None = None,
    ) -> Tensor:
        self.eval()
        out = self.forward(input_ids, return_states=True)
        states = out.states
        next_logits = out.logits[:, -1, :]

        generated: list[Tensor] = [input_ids]
        for _ in range(max_new_tokens):
            if temperature <= 0.0:
                next_tok = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                scaled = next_logits / temperature
                if top_k is not None and top_k > 0:
                    vals, _ = torch.topk(scaled, min(top_k, scaled.size(-1)))
                    scaled = scaled.masked_fill(scaled < vals[:, -1:], float("-inf"))
                probs = F.softmax(scaled.float(), dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)

            generated.append(next_tok)
            if eos_token_id is not None and bool((next_tok == eos_token_id).all()):
                break

            step_logits, states, _ = self.step(next_tok, states=states)
            next_logits = step_logits[:, -1, :]

        return torch.cat(generated, dim=1)
