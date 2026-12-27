"""Two-Stage Hierarchical LM Head (Hot 4K early-exit + Cold remainder).

- Training: computes exact full logits `[B, T, vocab_size]` with zero approximation.
- Inference (`forward_infer`): computes only the frequency-ordered Hot slice `[0..hot_vocab_size-1]`,
  skipping the large Cold matrix completely whenever `max(softmax(hot_logits)) >= conf_threshold`.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


@dataclass
class TwoStageLMOutput:
    """Inference output returned by `TwoStageLMHead.forward_infer()`."""

    logits: Tensor
    token_ids: Tensor
    early_exit: bool
    hot_conf: Tensor
    cold_computed: bool


class TwoStageLMHead(nn.Module):
    """Frequency-ordered 2-Stage LM Head with weight-tying compatibility (`self.weight`)."""

    def __init__(
        self,
        d_model: int,
        vocab_size: int,
        hot_vocab_size: int = 4096,
        conf_threshold: float = 0.85,
    ) -> None:
        super().__init__()
        if not (0 < hot_vocab_size <= vocab_size):
            raise ValueError(
                f"hot_vocab_size ({hot_vocab_size}) must be in (0, vocab_size={vocab_size}]."
            )
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.hot_vocab_size = hot_vocab_size
        self.cold_vocab_size = vocab_size - hot_vocab_size
        self.conf_threshold = float(conf_threshold)

        # Single contiguous [vocab_size, d_model] weight parameter for seamless tying with tok_emb
        self.weight = nn.Parameter(torch.empty(vocab_size, d_model))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

        # Inference telemetry counters
        self.hot_calls = 0
        self.cold_calls = 0
        self.early_exit_hits = 0

    def reset_stats(self) -> None:
        self.hot_calls = 0
        self.cold_calls = 0
        self.early_exit_hits = 0

    @property
    def early_exit_rate(self) -> float:
        return self.early_exit_hits / max(self.hot_calls, 1)

    def forward(self, x: Tensor) -> Tensor:
        """Exact full-vocabulary projection for training & standard evaluation."""
        return F.linear(x, self.weight)

    @torch.no_grad()
    def forward_infer(
        self,
        x: Tensor,
        conf_threshold: float | None = None,
    ) -> TwoStageLMOutput:
        """Two-stage inference projection: skip Cold matrix when Hot confidence >= threshold."""
        thresh = self.conf_threshold if conf_threshold is None else float(conf_threshold)
        self.hot_calls += 1

        w_hot = self.weight[: self.hot_vocab_size]
        hot_logits = F.linear(x, w_hot)
        hot_probs = F.softmax(hot_logits.float(), dim=-1)
        hot_conf = hot_probs.amax(dim=-1)

        if self.cold_vocab_size == 0 or bool((hot_conf >= thresh).all()):
            self.early_exit_hits += 1
            return TwoStageLMOutput(
                logits=hot_logits,
                token_ids=hot_logits.argmax(dim=-1),
                early_exit=True,
                hot_conf=hot_conf,
                cold_computed=False,
            )

        self.cold_calls += 1
        w_cold = self.weight[self.hot_vocab_size :]
        cold_logits = F.linear(x, w_cold)
        full_logits = torch.cat([hot_logits, cold_logits], dim=-1)
        return TwoStageLMOutput(
            logits=full_logits,
            token_ids=full_logits.argmax(dim=-1),
            early_exit=False,
            hot_conf=hot_conf,
            cold_computed=True,
        )
