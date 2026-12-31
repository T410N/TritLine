"""Pure-PyTorch BitNet b1.58 quantization primitives, gradual QAT annealing, BitLinear, and RMSNorm."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (no bias, FP32 variance)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        x_f32 = x.float()
        inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f32 * inv_rms * self.weight.float()).to(x.dtype)


def ternary_quantize(
    w: Tensor,
    scale_dims: tuple[int, ...] | None = None,
    eps: float = 1e-5,
) -> tuple[Tensor, Tensor]:
    """AbsMean ternary quantization to {-1, 0, +1} with FP32 scale precision."""
    w_f32 = w.float()
    if scale_dims is None:
        scale = w_f32.abs().mean().clamp(min=eps)
    else:
        scale = w_f32.abs().mean(dim=scale_dims, keepdim=True).clamp(min=eps)
    q = torch.clamp(torch.round(w_f32 / scale), -1.0, 1.0)
    return q, scale


class _STEPassThrough(torch.autograd.Function):
    """Bit-exact Straight-Through Estimator without `(q - x) + x` ULP cancellation."""

    @staticmethod
    def forward(ctx, x: Tensor, x_q: Tensor) -> Tensor:
        return x_q

    @staticmethod
    def backward(ctx, grad_output: Tensor) -> tuple[Tensor, None]:
        return grad_output, None


def ternary_ste(
    w: Tensor,
    scale_dims: tuple[int, ...] | None = None,
    eps: float = 1e-5,
) -> tuple[Tensor, Tensor]:
    """AbsMean 1.58-bit ternary Straight-Through Estimator (STE) with FP32 scale."""
    q, scale = ternary_quantize(w.detach(), scale_dims=scale_dims, eps=eps)
    w_q = (q * scale).to(w.dtype)
    w_ste = _STEPassThrough.apply(w, w_q)
    return w_ste, scale


def int8_act_quant(x: Tensor, eps: float = 1e-5) -> tuple[Tensor, Tensor]:
    """Per-token symmetric INT8 activation quantization returning `(x_int, scale)` in FP32.

    `x_int` holds exact integer values in `[-127, 127]` (FP32) so matmuls against
    `{-1, 0, +1}` trits accumulate as exact integers (< 2^24) matching C++ INT32 LUTs.
    """
    x_det = x.detach().float()
    abs_max = x_det.abs().amax(dim=-1, keepdim=True).clamp(min=eps)
    scale = abs_max / 127.0
    x_int = torch.clamp(torch.round(x_det / scale), -127.0, 127.0)
    return x_int, scale


def int8_act_ste(x: Tensor, eps: float = 1e-5) -> Tensor:
    """Per-token symmetric INT8 activation quantization with bit-exact STE.

    Safe on all-zero rows (clamps abs_max to `eps`, returning exact 0.0 without NaN/Inf).
    """
    x_int, scale = int8_act_quant(x, eps=eps)
    x_q = (x_int * scale).to(x.dtype)
    return _STEPassThrough.apply(x, x_q)


class BitLinear(nn.Module):
    """BitNet b1.58 linear projection with FP ablation toggle & gradual QAT annealing (`bitlinear_alpha`)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        use_bitlinear: bool = True,
        eps: float = 1e-5,
        bitlinear_alpha: float = 1.0,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.use_bitlinear = use_bitlinear
        self.eps = eps
        self._bitlinear_alpha = float(bitlinear_alpha)
        self._alpha_mode = 0 if self._bitlinear_alpha <= 0.0 else (2 if self._bitlinear_alpha >= 1.0 else 1)
        self.register_buffer(
            "_alpha_buf", torch.tensor(self._bitlinear_alpha, dtype=torch.float32), persistent=False
        )

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.weight, mean=0.0, std=1.0 / math.sqrt(self.in_features))
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    @torch.no_grad()
    def get_ternary_weights(self) -> tuple[Tensor, Tensor]:
        """Extract exact INT8 {-1, 0, +1} trits and FP32 AbsMean scale."""
        q, scale = ternary_quantize(self.weight.detach().float(), scale_dims=None, eps=self.eps)
        return q.to(torch.int8), scale.reshape(1).to(torch.float32)

    @property
    def bitlinear_alpha(self) -> float:
        return self._bitlinear_alpha

    @bitlinear_alpha.setter
    def bitlinear_alpha(self, value: float) -> None:
        v = float(value)
        self._bitlinear_alpha = v
        self._alpha_mode = 0 if v <= 0.0 else (2 if v >= 1.0 else 1)
        if "_alpha_buf" in self._buffers and self._buffers["_alpha_buf"] is not None:
            self._buffers["_alpha_buf"].fill_(v)

    def forward(self, x: Tensor) -> Tensor:
        if not self.use_bitlinear or self._alpha_mode == 0:
            return F.linear(x, self.weight, self.bias)
        if (
            self._alpha_mode == 2
            and not torch.is_grad_enabled()
            and x.dtype == torch.float32
            and self.in_features <= 131072
        ):
            # Exact Track A INT32 LUT semantics: integer matmul first, single (scale_x * scale_w) post-scale
            x_int, scale_x = int8_act_quant(x, eps=self.eps)
            q_w, scale_w = ternary_quantize(self.weight.detach().float(), scale_dims=None, eps=self.eps)
            out = F.linear(x_int, q_w) * (scale_x * scale_w)
            if self.bias is not None:
                out = out + self.bias
            return out
        x_q = int8_act_ste(x, eps=self.eps)
        w_q, _ = ternary_ste(self.weight, scale_dims=None, eps=self.eps)
        if self._alpha_mode == 2:
            return F.linear(x_q, w_q, self.bias)
        # Use non-persistent scalar buffer when annealing (0 < alpha < 1) so torch.compile
        # compiles once for mode==1 and never recompiles across annealing steps.
        a_x = self._alpha_buf.to(dtype=x.dtype)
        a_w = self._alpha_buf.to(dtype=self.weight.dtype)
        x_eff = (1.0 - a_x) * x + a_x * x_q
        w_eff = (1.0 - a_w) * self.weight + a_w * w_q
        return F.linear(x_eff, w_eff, self.bias)
