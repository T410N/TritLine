#!/usr/bin/env python3
"""TritLine v0.3 Surgical Distillation, QAT Annealing & SFT Trainer (A100 80GB / RTX 3090 / CPU Dry-Run).

Supports both `--base-arch exaone4` (v0.3 EXAONE-4.0 1.2B) and `--base-arch qwen3`
(v0.3 Qwen3-1.7B B3 Apache 2.0 single line):

Stages:
- `a_align`: Stage A online BF16 teacher KL + layerwise MSE alignment (`bitlinear_alpha = 0.0`),
             with `--no-grad-ckpt` support for A100 80GB throughput.
- `b_qat`:   Stage B gradual QAT annealing (`bitlinear_alpha: 0.0 -> 1.0`) + CE + PKM,
             `--compile mixers_only`, BF16 training with FP32 1D scales/norms, `--resume`.
- `sft`:     Stage C full 1.58-bit (`bitlinear_alpha = 1.0`) SFT on `extract_qwen4_fast.py` JSONL
             with exact assistant-only token masking, `--seq-len 2560`, and automatic final `.trit` export.

Zero Regression:
- Preserves `--dry-run-mini` and `run_dry_run_mini()` signature used by `tests/test_v03_prep.py`.
"""

from __future__ import annotations

import argparse
import json
import math
import signal
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from minicore.config import MiniCoreConfig, format_budget_report, load_yaml_config
from minicore.export import (
    export_ternary_checkpoint,
    export_trit_runtime_bundle,
    verify_export_bit_exactness,
)
from minicore.model import CPUNativeLM
from minicore.surgery import (
    SyntheticExaone4Teacher,
    SyntheticQwen3Teacher,
    load_and_convert_exaone4,
    load_and_convert_qwen3,
)


def detect_device(requested: str = "auto") -> torch.device:
    req = requested.lower()
    if req != "auto":
        return torch.device(req)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


def freeze_pkm_parameters(model: CPUNativeLM) -> int:
    """Freeze all Tier 2 PKM parameters (`q_proj`, `keys1/2`, `log_temp`, `values`, `gate`)."""
    frozen = 0
    for block in model.blocks:
        if block.pkm_memory is not None:
            for param in block.pkm_memory.parameters():
                if param.requires_grad:
                    param.requires_grad_(False)
                frozen += 1
    return frozen


def build_surgery_optimizer(
    model: CPUNativeLM,
    lr: float,
    weight_decay: float,
    betas: tuple[float, float] = (0.9, 0.95),
    prefer_8bit: bool = True,
    pkm_lr_mult: float | None = None,
) -> tuple[torch.optim.Optimizer, str]:
    """Build AdamW (fused/8-bit on CUDA when requested) with strict PKM & 1D/Norm isolation."""
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    pkm_value_params: list[torch.nn.Parameter] = []
    seen: set[int] = set()

    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        lname = name.lower()
        if "pkm_memory.values." in lname:
            pkm_value_params.append(param)
        elif (
            param.ndim < 2
            or lname.endswith(".bias")
            or "norm" in lname
            or "sub_ln" in lname
            or "log_temp" in lname
            or lname.endswith(".gate")
        ):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    groups: list[dict[str, Any]] = [
        {"name": "decay", "params": decay_params, "weight_decay": weight_decay, "lr": lr, "lr_scale": 1.0},
        {"name": "no_decay", "params": no_decay_params, "weight_decay": 0.0, "lr": lr, "lr_scale": 1.0},
    ]
    if pkm_value_params:
        mult = float(model.cfg.pkm_lr_mult if pkm_lr_mult is None else pkm_lr_mult)
        groups.append(
            {
                "name": "pkm_values",
                "params": pkm_value_params,
                "weight_decay": 0.0,
                "lr": lr * mult,
                "lr_scale": mult,
            }
        )

    device_type = next(model.parameters()).device.type
    if prefer_8bit and device_type == "cuda":
        try:
            import bitsandbytes as bnb  # type: ignore

            return bnb.optim.AdamW8bit(groups, lr=lr, betas=betas), "bnb.AdamW8bit"
        except Exception:
            pass
    if device_type == "cuda":
        try:
            return torch.optim.AdamW(groups, lr=lr, betas=betas, fused=True), "torch.AdamW(fused)"
        except Exception:
            pass
    return torch.optim.AdamW(groups, lr=lr, betas=betas), "torch.AdamW"


def _strip_compiled_prefix(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Normalize `_orig_mod.` keys from `torch.compile` so checkpoints remain portable."""
    cleaned: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        cleaned[k.replace("._orig_mod.", ".").removeprefix("_orig_mod.")] = v
    return cleaned


def ensure_fp32_scales_and_norms(model: CPUNativeLM) -> int:
    """Guarantee all 1D parameters, norms, biases, and PKM scalar gates stay FP32 during BF16 training."""
    fixed = 0
    with torch.no_grad():
        for name, param in model.named_parameters():
            lname = name.lower()
            is_1d_or_norm = (
                param.ndim < 2
                or "norm" in lname
                or "sub_ln" in lname
                or "log_temp" in lname
                or lname.endswith(".gate")
                or lname.endswith(".bias")
            )
            if is_1d_or_norm and param.dtype != torch.float32:
                param.data = param.data.float()
                fixed += 1
        for name, buf in model.named_buffers():
            if buf is not None and buf.is_floating_point() and buf.dtype != torch.float32:
                buf.data = buf.data.float()
                fixed += 1
    return fixed


def apply_selective_compile(model: CPUNativeLM, mode: str) -> str:
    """Apply `--compile none | mixers_only | full` cleanly without breaking dynamic FFN/PKM."""
    if mode == "none":
        return "none"
    if not hasattr(torch, "compile"):
        print("[train_surgery] Warning: torch.compile unavailable; continuing uncompiled.", flush=True)
        return "none"
    if mode == "mixers_only":
        for block in model.blocks:
            block.mixer = torch.compile(block.mixer)  # type: ignore[assignment]
        return "mixers_only"
    if mode == "full":
        model.compile()
        return "full"
    raise ValueError(f"Unsupported --compile mode: {mode!r}")


def cosine_lr_with_warmup(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if warmup_steps > 0 and step <= warmup_steps:
        return max_lr * (float(step) / float(max(warmup_steps, 1)))
    if step >= total_steps:
        return min_lr
    progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (max_lr - min_lr) * cosine


def set_optimizer_lr(optimizer: torch.optim.Optimizer, base_lr: float) -> None:
    for group in optimizer.param_groups:
        scale = float(group.get("lr_scale", 1.0))
        group["lr"] = base_lr * scale


# ---------------------------------------------------------------------------
# Stage C SFT JSONL Loader (extract_qwen4_fast.py format + assistant-only masking)
# ---------------------------------------------------------------------------

def encode_chatml_sft_example(
    messages: list[dict[str, str]],
    tok: Any,
    seq_len: int,
    pad_id: int,
) -> tuple[list[int], list[int]]:
    """Format Qwen3 ChatML multi-turn messages and mask all non-assistant tokens with -100.

    Loss is active strictly on assistant content + `<|im_end|>` tokens; system/user turns,
    `<|im_start|>assistant\\n` headers, and trailing pad tokens are masked with `-100`.
    Returns `(input_ids[seq_len], target_ids[seq_len])` properly 1-token shifted for Causal LM.
    """
    full_ids: list[int] = []
    full_labels: list[int] = []

    im_start = "<|im_start|>"
    im_end = "<|im_end|>"

    for msg in messages:
        role = str(msg.get("role", "")).strip()
        content = str(msg.get("content", ""))
        if not role:
            continue
        header_txt = f"{im_start}{role}\n"
        header_ids = [int(i) for i in tok.encode(header_txt, add_special_tokens=False).ids]
        body_ids = [int(i) for i in tok.encode(content, add_special_tokens=False).ids]
        end_ids = [int(i) for i in tok.encode(f"{im_end}\n", add_special_tokens=False).ids]
        # Keep `<|im_end|>` active for assistant EOS learning, mask trailing newline after `<|im_end|>`
        im_end_only = [int(i) for i in tok.encode(im_end, add_special_tokens=False).ids]
        nl_ids = [int(i) for i in tok.encode("\n", add_special_tokens=False).ids]

        full_ids.extend(header_ids)
        full_labels.extend([-100] * len(header_ids))

        if role == "assistant":
            full_ids.extend(body_ids)
            full_labels.extend(body_ids)
            full_ids.extend(im_end_only)
            full_labels.extend(im_end_only)
            full_ids.extend(nl_ids)
            full_labels.extend([-100] * len(nl_ids))
        else:
            full_ids.extend(body_ids)
            full_labels.extend([-100] * len(body_ids))
            full_ids.extend(end_ids)
            full_labels.extend([-100] * len(end_ids))

    # Truncate to seq_len + 1 so 1-token shifted (x, y) has exact length `seq_len`
    max_total = seq_len + 1
    if len(full_ids) > max_total:
        full_ids = full_ids[:max_total]
        full_labels = full_labels[:max_total]

    x_ids = full_ids[:-1]
    y_ids = full_labels[1:]

    if len(x_ids) < seq_len:
        pad_n = seq_len - len(x_ids)
        x_ids = x_ids + [pad_id] * pad_n
        y_ids = y_ids + [-100] * pad_n

    return x_ids, y_ids


def load_sft_jsonl_dataset(
    jsonl_path: Path,
    tokenizer_path: Path,
    seq_len: int,
    vocab_size: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Load `extract_qwen4_fast.py` JSONL into `(X[N, seq_len], Y[N, seq_len])` with assistant masking."""
    from tokenizers import Tokenizer

    if not jsonl_path.exists():
        raise FileNotFoundError(f"SFT JSONL not found: {jsonl_path}")
    if not tokenizer_path.exists():
        raise FileNotFoundError(f"SFT tokenizer not found: {tokenizer_path}")

    tok = Tokenizer.from_file(str(tokenizer_path))
    pad_id = 0
    for cand in ("<|endoftext|>", "[PAD]", "<|pad|>"):
        tid = tok.token_to_id(cand)
        if tid is not None:
            pad_id = int(tid)
            break

    xs: list[list[int]] = []
    ys: list[list[int]] = []
    total_active_tokens = 0
    skipped = 0

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue
            msgs = rec.get("messages")
            if not isinstance(msgs, list) or not msgs:
                skipped += 1
                continue
            x_row, y_row = encode_chatml_sft_example(msgs, tok, seq_len=seq_len, pad_id=pad_id)
            active_cnt = sum(1 for t in y_row if t != -100)
            if active_cnt == 0:
                skipped += 1
                continue
            if max(x_row) >= vocab_size:
                raise ValueError(f"SFT token ID {max(x_row)} >= model vocab_size {vocab_size}")
            xs.append(x_row)
            ys.append(y_row)
            total_active_tokens += active_cnt

    if not xs:
        raise RuntimeError(f"No valid SFT examples loaded from {jsonl_path}")

    x_arr = np.asarray(xs, dtype=np.int64)
    y_arr = np.asarray(ys, dtype=np.int64)
    info = {
        "path": str(jsonl_path),
        "num_examples": len(xs),
        "skipped": skipped,
        "seq_len": seq_len,
        "pad_id": pad_id,
        "total_assistant_loss_tokens": total_active_tokens,
        "avg_assistant_tokens_per_example": round(total_active_tokens / len(xs), 1),
    }
    return x_arr, y_arr, info


# ---------------------------------------------------------------------------
# Online HF Teacher Helpers for Stage A (`a_align`) and Stage B/C Soft-Logit KL
# ---------------------------------------------------------------------------

def _load_online_teacher(
    teacher_model_ref: str,
    vocab_map_path: Path | None,
    device: torch.device,
    use_bf16: bool,
) -> tuple[nn.Module, torch.Tensor | None]:
    """Load frozen BF16 HF teacher (`Qwen/Qwen3-1.7B` or EXAONE) + optional vocab slice index."""
    from transformers import AutoModelForCausalLM

    dtype = torch.bfloat16 if (use_bf16 and device.type in {"cuda", "xpu", "cpu"}) else torch.float32
    teacher = AutoModelForCausalLM.from_pretrained(
        teacher_model_ref,
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher.to(device)

    vocab_idx: torch.Tensor | None = None
    if vocab_map_path is not None and vocab_map_path.exists():
        with open(vocab_map_path, "r", encoding="utf-8") as f:
            vmap = json.load(f)
        if "new_to_old" in vmap:
            vocab_idx = torch.tensor(vmap["new_to_old"], dtype=torch.long, device=device)
    return teacher, vocab_idx


def _prepare_sliced_teacher_lm_head(
    teacher_model: nn.Module,
    teacher_vocab_idx: torch.Tensor | None,
    vocab_size: int,
) -> tuple[torch.Tensor, torch.Tensor | None] | None:
    """Pre-slice frozen teacher `lm_head` to student vocab so 151K logits are never allocated."""
    base = getattr(teacher_model, "model", None)
    lm_head = getattr(teacher_model, "lm_head", None)
    cfg_obj = getattr(teacher_model, "config", None)
    if (
        base is None
        or not isinstance(lm_head, nn.Linear)
        or type(base).forward is nn.Module.forward
        or getattr(cfg_obj, "final_logit_softcapping", None) is not None
        or getattr(cfg_obj, "logit_scale", None) not in (None, 1.0)
    ):
        return None
    w = lm_head.weight.detach()
    b = lm_head.bias.detach() if lm_head.bias is not None else None
    if teacher_vocab_idx is not None:
        idx = teacher_vocab_idx.to(device=w.device, dtype=torch.long)
        w_s = w.index_select(0, idx).contiguous()
        b_s = b.index_select(0, idx).contiguous() if b is not None else None
    elif w.size(0) > vocab_size:
        w_s = w[:vocab_size].contiguous()
        b_s = b[:vocab_size].contiguous() if b is not None else None
    else:
        w_s = w
        b_s = b
    return w_s, b_s


def compute_online_teacher_kl(
    student_logits: torch.Tensor,
    input_ids: torch.Tensor,
    teacher_model: nn.Module,
    vocab_size: int,
    teacher_vocab_idx: torch.Tensor | None = None,
    labels: torch.Tensor | None = None,
    mask_ignored: bool = False,
    need_hiddens: bool = False,
    use_bf16: bool = True,
    sliced_lm_head: tuple[torch.Tensor, torch.Tensor | None] | None = None,
) -> tuple[torch.Tensor, list[torch.Tensor] | None]:
    """Compute memory-efficient Soft-Logit KL(p_teacher || p_student) with 48K vocab slicing.

    - Executes teacher forward under `torch.no_grad()` + BF16 autocast (when enabled).
    - Uses pre-sliced `lm_head` weights when supported to avoid allocating full 151K logits;
      otherwise immediately slices & frees the full logit tensor before KL computation.
    - When `mask_ignored=True` and `labels is not None` (Stage C SFT), computes KL strictly on
      `labels != -100` (assistant response positions), guaranteeing zero KL grad elsewhere.
    """
    device = student_logits.device
    active_mask_flat: torch.Tensor | None = None
    if mask_ignored and labels is not None:
        active_mask_flat = (labels != -100).reshape(-1)
        if not bool(active_mask_flat.any().item()):
            zero_kl = student_logits.float().sum() * 0.0
            return zero_kl, ([] if need_hiddens else None)

    autocast_enabled = bool(use_bf16 and device.type in {"cuda", "xpu", "cpu"})
    with torch.no_grad():
        t_in = teacher_vocab_idx[input_ids] if teacher_vocab_idx is not None else input_ids
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=autocast_enabled):
            if sliced_lm_head is not None:
                w_sliced, b_sliced = sliced_lm_head
                base_out = teacher_model.model(
                    input_ids=t_in,
                    output_hidden_states=need_hiddens,
                    use_cache=False,
                )
                h_last = base_out.last_hidden_state
                t_hiddens = list(base_out.hidden_states[1:]) if need_hiddens else None
                del base_out
                h_2d = h_last.reshape(-1, h_last.size(-1))
                del h_last
                if active_mask_flat is not None:
                    h_2d = h_2d[active_mask_flat]
                t_logits_2d = F.linear(
                    h_2d,
                    w_sliced.to(dtype=h_2d.dtype),
                    b_sliced.to(dtype=h_2d.dtype) if b_sliced is not None else None,
                )
                del h_2d
            else:
                if (
                    hasattr(teacher_model, "forward_with_hiddens")
                    and type(teacher_model).forward is nn.Module.forward
                ):
                    full_logits, h_all = teacher_model.forward_with_hiddens(t_in)
                    t_hiddens = h_all if need_hiddens else None
                    del h_all
                else:
                    t_out = teacher_model(
                        input_ids=t_in,
                        output_hidden_states=need_hiddens,
                        use_cache=False,
                    )
                    full_logits = t_out.logits if hasattr(t_out, "logits") else t_out
                    t_hiddens = (
                        list(t_out.hidden_states[1:])
                        if (need_hiddens and hasattr(t_out, "hidden_states") and t_out.hidden_states is not None)
                        else None
                    )
                    del t_out
                full_2d = full_logits.reshape(-1, full_logits.size(-1))
                del full_logits
                if active_mask_flat is not None:
                    full_2d = full_2d[active_mask_flat]
                if teacher_vocab_idx is not None:
                    t_logits_2d = full_2d.index_select(-1, teacher_vocab_idx)
                elif full_2d.size(-1) > vocab_size:
                    t_logits_2d = full_2d[:, :vocab_size]
                else:
                    t_logits_2d = full_2d
                del full_2d
        t_probs_2d = F.softmax(t_logits_2d.float(), dim=-1)
        del t_logits_2d

    s_2d = student_logits.reshape(-1, vocab_size)
    if active_mask_flat is not None:
        s_2d = s_2d[active_mask_flat]
    kl_loss = F.kl_div(
        F.log_softmax(s_2d.float(), dim=-1),
        t_probs_2d,
        reduction="batchmean",
    )
    del t_probs_2d
    return kl_loss, t_hiddens


# ---------------------------------------------------------------------------
# CPU Dry-Run Mini (Preserves EXAONE-4.0 + Supports Qwen3)
# ---------------------------------------------------------------------------

def run_dry_run_mini(
    config_path: Path,
    out_dir: Path,
    stage_a_steps: int = 5,
    stage_b_steps: int = 5,
    seed: int = 42,
    base_arch: str = "exaone4",
) -> dict[str, Any]:
    """End-to-end CPU dry-run: synthetic teacher -> surgery -> Stage A -> Stage B QAT -> .trit export."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = MiniCoreConfig.from_yaml(config_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(format_budget_report(cfg))

    src_vocab = cfg.vocab_size + 128
    new_to_old = list(range(cfg.vocab_size))
    vocab_map = {"new_to_old": new_to_old, "hot_vocab_size": cfg.hot_vocab_size}

    if base_arch == "qwen3":
        teacher: nn.Module = SyntheticQwen3Teacher(
            vocab_size=src_vocab,
            d_model=cfg.d_model,
            n_layers=cfg.n_layers,
            n_heads=cfg.resolved_gqa_n_heads,
            n_kv_heads=cfg.n_kv_heads,
            d_ff=cfg.d_ff,
            rope_theta=cfg.rope_theta,
            eps=cfg.norm_eps,
            tie_word_embeddings=True,
        ).eval()
        student, surgery_report = load_and_convert_qwen3(
            teacher.state_dict(), cfg, vocab_map=vocab_map, seed=seed, untie_lm_head=True
        )
    else:
        src_d_ff = cfg.d_model * 3
        teacher = SyntheticExaone4Teacher(
            vocab_size=src_vocab,
            d_model=cfg.d_model,
            n_layers=cfg.n_layers,
            n_heads=cfg.n_heads,
            n_kv_heads=cfg.n_kv_heads,
            d_ff=src_d_ff,
            rope_theta=cfg.rope_theta,
            eps=cfg.norm_eps,
        ).eval()
        student, surgery_report = load_and_convert_exaone4(
            teacher.state_dict(), cfg, vocab_map=vocab_map, seed=seed
        )
    print(f"[surgery] Converted synthetic {base_arch} -> {cfg.model_name}: {surgery_report}")

    rng = np.random.default_rng(seed)
    motif = rng.integers(5, min(64, cfg.vocab_size - 5), size=(2, 33))
    x_in = torch.tensor(motif[:, :-1], dtype=torch.long)
    y_tgt = torch.tensor(motif[:, 1:], dtype=torch.long)

    pkm_mod = student.blocks[cfg.resolved_pkm_layer_idx].pkm_memory
    assert pkm_mod is not None
    with torch.no_grad():
        pkm_step0 = pkm_mod(torch.randn(1, 4, cfg.d_model))
        assert float(pkm_step0.abs().max().item()) == 0.0, "PKM zero_values Step 0 must be 0.0"

    # Stage A: Layerwise MSE + KL Alignment (bitlinear_alpha = 0.0 -> FP)
    student.train()
    student.set_bitlinear_alpha(0.0)
    stage_a_lr = 5e-4 if base_arch == "qwen3" else 2e-3
    opt_a, opt_name = build_surgery_optimizer(student, lr=stage_a_lr, weight_decay=0.05)
    print(f"[stage_a_align] optimizer={opt_name} bitlinear_alpha=0.0 steps={stage_a_steps}")

    with torch.no_grad():
        t_logits, t_hiddens = teacher.forward_with_hiddens(x_in)  # type: ignore[operator]
        t_logits_sliced = t_logits[:, :, : cfg.vocab_size]
        t_probs = F.softmax(t_logits_sliced.float(), dim=-1)

    stage_a_losses: list[float] = []
    for step in range(1, stage_a_steps + 1):
        opt_a.zero_grad(set_to_none=True)
        out = student(x_in, targets=y_tgt, return_hidden_states=True)
        assert out.hidden_states is not None and out.ce_loss is not None
        mse_loss = torch.stack(
            [F.mse_loss(sh, th) for sh, th in zip(out.hidden_states, t_hiddens)]
        ).mean()
        kl_loss = F.kl_div(
            F.log_softmax(out.logits.float(), dim=-1), t_probs, reduction="batchmean"
        )
        loss = mse_loss + 0.1 * kl_loss + 0.1 * out.ce_loss
        loss.backward()
        if step == 1:
            pkm_grad_norm = float(pkm_mod.values.weight.grad.abs().sum().item())
            assert pkm_grad_norm > 0.0, "PKM zero_values must receive non-zero grad on Step 1!"
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt_a.step()
        stage_a_losses.append(float(loss.item()))
        print(
            f"  [Stage A] step {step}/{stage_a_steps} | total={loss.item():.4f} "
            f"| mse={mse_loss.item():.4f} | kl={kl_loss.item():.4f} | alpha={student.cfg.bitlinear_alpha:.2f}"
        )

    # Stage B: Gradual QAT Annealing (bitlinear_alpha: 0.0 -> 1.0)
    opt_b, _ = build_surgery_optimizer(student, lr=1.5e-3, weight_decay=0.05)
    print(f"[stage_b_qat] Gradual QAT annealing 0.0 -> 1.0 over {stage_b_steps} steps")
    stage_b_losses: list[float] = []
    alphas = [
        float(s) / float(max(stage_b_steps - 1, 1)) if stage_b_steps > 1 else 1.0
        for s in range(stage_b_steps)
    ]
    for step, alpha in enumerate(alphas, start=1):
        student.set_bitlinear_alpha(alpha)
        opt_b.zero_grad(set_to_none=True)
        out = student(x_in, targets=y_tgt)
        assert out.loss is not None and out.ce_loss is not None
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt_b.step()
        stage_b_losses.append(float(out.ce_loss.item()))
        print(
            f"  [Stage B] step {step}/{stage_b_steps} | alpha={alpha:.2f} | ce={out.ce_loss.item():.4f} "
            f"| pkm_cov={out.telemetry['pkm_slot_coverage_pct']:.1f}% | starved={out.telemetry['starved_blocks']}"
        )

    # Export `.trit` bundle & verify bit-exactness at alpha=1.0
    student.eval()
    student.set_bitlinear_alpha(1.0)
    trit_path = out_dir / f"{cfg.model_name.replace('-', '_')}.trit"
    trit_info = export_trit_runtime_bundle(
        student, trit_path, include_int8_lm_head=True, include_int4_hot_lm_head=True
    )
    payload = export_ternary_checkpoint(student, output_path=out_dir / "exported_ternary.pt")
    ver = verify_export_bit_exactness(student, payload, input_ids=x_in, atol=1e-5)
    print(
        f"[export] .trit={trit_info['path']} ({trit_info['num_tensors']} tensors) | "
        f"bit_exact passed={ver.passed} max_weight_diff={ver.max_weight_abs_diff:.3e} "
        f"max_logit_diff={ver.max_logit_abs_diff:.3e}"
    )
    if not ver.passed:
        raise RuntimeError(f"Dry-run export bit-exactness FAILED: {ver}")

    summary = {
        "base_arch": base_arch,
        "surgery": surgery_report,
        "optimizer": opt_name,
        "stage_a_losses": stage_a_losses,
        "stage_b_ce_losses": stage_b_losses,
        "export_trit": trit_info,
        "export_verification": ver.to_dict(),
    }
    with open(out_dir / "dry_run_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


# ---------------------------------------------------------------------------
# Production A100 80GB / RTX 3090 Trainer (`a_align`, `b_qat`, `sft`)
# ---------------------------------------------------------------------------

def _save_checkpoint(
    path: Path,
    model: CPUNativeLM,
    optimizer: torch.optim.Optimizer,
    step: int,
    stage: str,
    base_arch: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "config": model.cfg.to_dict(),
            "base_arch": base_arch,
            "stage": stage,
            "step": step,
            "bitlinear_alpha": float(model.cfg.bitlinear_alpha),
            "model_state_dict": _strip_compiled_prefix(model.state_dict()),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        tmp_path,
    )
    tmp_path.replace(path)


def run_production_stage(args: argparse.Namespace) -> int:
    """Production A100 80GB / RTX 3090 entry point for `--stage a_align | b_qat | sft`."""
    t_start = time.perf_counter()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = detect_device(args.device)
    cfg = MiniCoreConfig.from_yaml(args.config)
    raw = load_yaml_config(args.config)
    train_cfg = raw.get("train", {})

    if args.no_grad_ckpt:
        cfg.gradient_checkpointing = False
    elif args.grad_checkpoint:
        cfg.gradient_checkpointing = True

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # 1. Initialize model: resume > init_checkpoint > direct surgery from source_checkpoint > fresh
    surgery_report: dict[str, Any] | None = None
    resume_ckpt: dict[str, Any] | None = None
    if args.resume is not None and args.resume.exists():
        resume_ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model = CPUNativeLM(cfg)
        model.load_state_dict(_strip_compiled_prefix(resume_ckpt["model_state_dict"]), strict=True)
        print(f"[resume] Loaded model weights from {args.resume} (step={resume_ckpt.get('step', 0)})", flush=True)
    elif args.init_checkpoint is not None and args.init_checkpoint.exists():
        ckpt = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        model = CPUNativeLM(cfg)
        sd = ckpt.get("model_state_dict", ckpt)
        model.load_state_dict(_strip_compiled_prefix(sd), strict=True)
        print(f"[init] Loaded checkpoint from {args.init_checkpoint}", flush=True)
    elif args.source_checkpoint is not None:
        if args.base_arch == "qwen3":
            model, surgery_report = load_and_convert_qwen3(
                args.source_checkpoint, cfg, vocab_map=args.vocab_map, seed=args.seed, untie_lm_head=True
            )
        else:
            model, surgery_report = load_and_convert_exaone4(
                args.source_checkpoint, cfg, vocab_map=args.vocab_map, seed=args.seed
            )
        print(f"[surgery:{args.base_arch}] {surgery_report}", flush=True)
    else:
        model = CPUNativeLM(cfg)

    ensure_fp32_scales_and_norms(model)
    model = model.to(device)

    # 2. Configure initial bitlinear_alpha
    if args.stage == "a_align":
        model.set_bitlinear_alpha(0.0)
    elif args.stage == "sft":
        model.set_bitlinear_alpha(1.0)
    elif resume_ckpt is not None and "bitlinear_alpha" in resume_ckpt:
        model.set_bitlinear_alpha(float(resume_ckpt["bitlinear_alpha"]))

    # 3. Selective torch.compile (`mixers_only` avoids dynamic sparse FFN/PKM graph breaks!)
    compiled_mode = apply_selective_compile(model, args.compile)

    freeze_pkm = bool(getattr(args, "freeze_pkm", False))
    if freeze_pkm:
        frozen_pkm_cnt = freeze_pkm_parameters(model)
        print(f"[pkm] Froze {frozen_pkm_cnt} PKM parameter tensors (--freeze-pkm).", flush=True)

    lr = args.lr if args.lr is not None else float(train_cfg.get("lr", 3e-4))
    min_lr = args.min_lr if args.min_lr is not None else float(train_cfg.get("min_lr", lr * 0.1))
    warmup_steps = args.warmup_steps if args.warmup_steps is not None else int(train_cfg.get("warmup_steps", 0))
    sft_wd = float(getattr(args, "sft_weight_decay", 0.0))
    wd = sft_wd if args.stage == "sft" else float(train_cfg.get("weight_decay", 0.05))
    cli_pkm_lr_mult = getattr(args, "pkm_lr_mult", None)
    effective_pkm_lr_mult = (
        float(cli_pkm_lr_mult)
        if cli_pkm_lr_mult is not None
        else (1.0 if args.stage == "sft" else float(cfg.pkm_lr_mult))
    )
    beta1 = float(train_cfg.get("beta1", 0.9))
    beta2 = float(train_cfg.get("beta2", 0.95))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    grad_accum = args.grad_accum if args.grad_accum is not None else int(train_cfg.get("grad_accum_steps", 1))
    max_steps = args.max_steps
    default_seq = 2560 if args.stage == "sft" else int(train_cfg.get("seq_len", 1024))
    seq_len = args.seq_len if args.seq_len is not None else default_seq
    bsz = args.batch_size if args.batch_size is not None else int(train_cfg.get("batch_size", 2))

    opt, opt_name = build_surgery_optimizer(
        model,
        lr=lr,
        weight_decay=wd,
        betas=(beta1, beta2),
        prefer_8bit=args.use_8bit_adam,
        pkm_lr_mult=effective_pkm_lr_mult,
    )
    start_step = 0
    if resume_ckpt is not None and "optimizer_state_dict" in resume_ckpt:
        opt.load_state_dict(resume_ckpt["optimizer_state_dict"])
        start_step = int(resume_ckpt.get("step", 0))
        print(f"[resume] Restored optimizer state; continuing from step {start_step + 1}..{max_steps}", flush=True)

    use_bf16 = (args.dtype == "bf16") and (device.type in {"cuda", "xpu", "cpu"})
    teacher_kl_weight = float(getattr(args, "teacher_kl_weight", 0.0))
    if teacher_kl_weight < 0.0:
        raise ValueError(f"--teacher-kl-weight must be >= 0.0, got {teacher_kl_weight}.")
    if args.stage in {"b_qat", "sft"} and teacher_kl_weight > 0.0 and not args.teacher_model:
        raise ValueError(
            f"Stage '{args.stage}' with --teacher-kl-weight={teacher_kl_weight} > 0 requires --teacher-model."
        )

    print(format_budget_report(cfg))
    pkm_mode_str = "frozen" if freeze_pkm else f"{effective_pkm_lr_mult:g}x"
    print(
        f"[train_surgery] base_arch={args.base_arch} stage={args.stage} device={device} dtype={args.dtype} "
        f"compile={compiled_mode} optimizer={opt_name} wd={wd} pkm={pkm_mode_str} "
        f"teacher_kl_w={teacher_kl_weight} steps={start_step + 1}..{max_steps} "
        f"bsz={bsz}x{grad_accum} seq_len={seq_len} grad_ckpt={cfg.gradient_checkpointing}",
        flush=True,
    )

    # 4. Data loading (Stage C SFT JSONL vs Stage A/B uint16 memmap)
    sft_x: np.ndarray | None = None
    sft_y: np.ndarray | None = None
    sft_val_x: np.ndarray | None = None
    sft_val_y: np.ndarray | None = None
    sft_pad_id: int | None = None
    memmap_data: np.memmap | None = None
    val_memmap: np.memmap | None = None
    if args.stage == "sft" and args.sft_jsonl is not None:
        if args.tokenizer is None:
            raise ValueError("Stage C SFT with --sft-jsonl requires --tokenizer path.")
        all_x, all_y, sft_info = load_sft_jsonl_dataset(
            args.sft_jsonl, args.tokenizer, seq_len=seq_len, vocab_size=cfg.vocab_size
        )
        sft_pad_id = int(sft_info["pad_id"])
        val_ratio = float(getattr(args, "sft_val_ratio", 0.0))
        if val_ratio > 0.0 and len(all_x) >= 10:
            split_rng = np.random.default_rng(args.seed)
            perm = split_rng.permutation(len(all_x))
            n_val = max(1, int(round(len(all_x) * val_ratio)))
            val_idx = perm[:n_val]
            tr_idx = perm[n_val:]
            sft_x, sft_y = all_x[tr_idx], all_y[tr_idx]
            sft_val_x, sft_val_y = all_x[val_idx], all_y[val_idx]
            sft_info["train_examples"] = int(len(sft_x))
            sft_info["val_examples"] = int(len(sft_val_x))
        else:
            sft_x, sft_y = all_x, all_y
        print(f"[sft_data] {sft_info}", flush=True)
    else:
        if args.data_dir is None or not (args.data_dir / "train.bin").exists():
            raise FileNotFoundError(
                f"Stage '{args.stage}' requires --data-dir with train.bin (or --sft-jsonl for Stage C, or --dry-run-mini)."
            )
        memmap_data = np.memmap(args.data_dir / "train.bin", dtype=np.uint16, mode="r")
        if (args.data_dir / "val.bin").exists():
            val_memmap = np.memmap(args.data_dir / "val.bin", dtype=np.uint16, mode="r")

    # 5. Optional frozen BF16 online teacher for Stage A (`a_align`) and Stage B/C Soft-Logit KL
    teacher_model: nn.Module | None = None
    teacher_vocab_idx: torch.Tensor | None = None
    teacher_sliced_lm_head: tuple[torch.Tensor, torch.Tensor | None] | None = None
    use_stage_a_teacher = (args.stage == "a_align" and bool(args.teacher_model))
    use_stage_bc_teacher = (
        args.stage in {"b_qat", "sft"} and teacher_kl_weight > 0.0 and bool(args.teacher_model)
    )
    teacher_use_bf16 = use_bf16 or use_stage_bc_teacher
    if use_stage_a_teacher or use_stage_bc_teacher:
        print(
            f"[{args.stage}] Loading online {'BF16' if teacher_use_bf16 else 'FP32'} teacher: {args.teacher_model}",
            flush=True,
        )
        teacher_model, teacher_vocab_idx = _load_online_teacher(
            args.teacher_model, args.vocab_map, device=device, use_bf16=teacher_use_bf16
        )
        teacher_sliced_lm_head = _prepare_sliced_teacher_lm_head(
            teacher_model, teacher_vocab_idx, vocab_size=cfg.vocab_size
        )

    rng = np.random.default_rng(args.seed + start_step)
    model.train()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    telemetry_path = args.out_dir / f"telemetry_{args.stage}.jsonl"
    stop_flag_path = ROOT / "STOP_FOR_SPOT"
    spot_stop_requested = False

    def _on_spot_sigterm(signum: int, _frame: Any) -> None:
        nonlocal spot_stop_requested
        spot_stop_requested = True
        print(f"[train_surgery] Signal {signum} received; will save checkpoint after current step.", flush=True)

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, _on_spot_sigterm)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    tokens_per_step = bsz * grad_accum * seq_len
    t_window_start = time.perf_counter()
    steps_in_window = 0

    def _sample_microbatch() -> tuple[torch.Tensor, torch.Tensor]:
        if sft_x is not None and sft_y is not None:
            idx = rng.integers(0, len(sft_x), size=bsz)
            return (
                torch.from_numpy(sft_x[idx]).to(device, non_blocking=True),
                torch.from_numpy(sft_y[idx]).to(device, non_blocking=True),
            )
        assert memmap_data is not None
        starts = rng.integers(0, len(memmap_data) - seq_len - 1, size=bsz)
        x_np = np.stack([memmap_data[s : s + seq_len].astype(np.int64) for s in starts])
        y_np = np.stack([memmap_data[s + 1 : s + 1 + seq_len].astype(np.int64) for s in starts])
        return (
            torch.from_numpy(x_np).to(device, non_blocking=True),
            torch.from_numpy(y_np).to(device, non_blocking=True),
        )

    @torch.no_grad()
    def _run_validation() -> float | None:
        if sft_val_x is None and val_memmap is None:
            return None
        was_training = model.training
        model.eval()
        total_nll = 0.0
        total_toks = 0
        eval_ctx = (
            torch.autocast(device_type=device.type, dtype=torch.bfloat16)
            if use_bf16
            else torch.autocast(device_type=device.type, enabled=False)
        )
        if sft_val_x is not None and sft_val_y is not None:
            for i in range(0, len(sft_val_x), bsz):
                xb = torch.from_numpy(sft_val_x[i : i + bsz]).to(device, non_blocking=True)
                yb = torch.from_numpy(sft_val_y[i : i + bsz]).to(device, non_blocking=True)
                with eval_ctx:
                    out_v = model(xb, targets=yb)
                n_act = int((yb != -100).sum().item())
                if n_act > 0 and out_v.ce_loss is not None:
                    total_nll += float(out_v.ce_loss.item()) * n_act
                    total_toks += n_act
        elif val_memmap is not None and len(val_memmap) > seq_len + 1:
            eval_rng = np.random.default_rng(args.seed + 9999)
            n_batches = 8
            for _ in range(n_batches):
                starts = eval_rng.integers(0, len(val_memmap) - seq_len - 1, size=bsz)
                x_np = np.stack([val_memmap[s : s + seq_len].astype(np.int64) for s in starts])
                y_np = np.stack([val_memmap[s + 1 : s + 1 + seq_len].astype(np.int64) for s in starts])
                xb = torch.from_numpy(x_np).to(device, non_blocking=True)
                yb = torch.from_numpy(y_np).to(device, non_blocking=True)
                with eval_ctx:
                    out_v = model(xb, targets=yb)
                if out_v.ce_loss is not None:
                    n_act = int(yb.numel())
                    total_nll += float(out_v.ce_loss.item()) * n_act
                    total_toks += n_act
        if was_training:
            model.train()
        return (total_nll / float(total_toks)) if total_toks > 0 else None

    for step in range(start_step + 1, max_steps + 1):
        step_lr = cosine_lr_with_warmup(step, max_steps, warmup_steps, lr, min_lr)
        set_optimizer_lr(opt, step_lr)

        if args.stage == "b_qat":
            anneal_steps = max(1, int(round(max_steps * args.alpha_anneal_frac)))
            progress = min(1.0, float(step - 1) / float(max(anneal_steps - 1, 1))) if anneal_steps > 1 else 1.0
            alpha = args.alpha_start + (args.alpha_end - args.alpha_start) * progress
            model.set_bitlinear_alpha(alpha)

        opt.zero_grad(set_to_none=True)
        accum_loss = 0.0
        accum_ce = 0.0
        accum_kl = 0.0
        accum_mse = 0.0
        last_tel: dict[str, Any] = {}

        for _ in range(grad_accum):
            x, y = _sample_microbatch()
            valid_token_mask: torch.Tensor | None = None
            if sft_pad_id is not None:
                valid_token_mask = (x != sft_pad_id) | (y != -100)

            if use_bf16:
                ctx = torch.autocast(device_type=device.type, dtype=torch.bfloat16)
            else:
                ctx = torch.autocast(device_type=device.type, enabled=False)

            with ctx:
                need_hiddens = (args.stage == "a_align" and teacher_model is not None)
                out = model(
                    x,
                    targets=y,
                    return_hidden_states=need_hiddens,
                    valid_token_mask=valid_token_mask,
                )
                assert out.loss is not None and out.ce_loss is not None
                loss = out.loss
                kl_val = 0.0
                mse_val = 0.0

                if need_hiddens and teacher_model is not None and out.hidden_states is not None:
                    kl_loss, t_hiddens = compute_online_teacher_kl(
                        student_logits=out.logits,
                        input_ids=x,
                        teacher_model=teacher_model,
                        vocab_size=cfg.vocab_size,
                        teacher_vocab_idx=teacher_vocab_idx,
                        labels=None,
                        mask_ignored=False,
                        need_hiddens=True,
                        use_bf16=teacher_use_bf16,
                        sliced_lm_head=teacher_sliced_lm_head,
                    )
                    assert t_hiddens is not None
                    mse_loss = torch.stack(
                        [
                            F.mse_loss(sh.float(), th.float())
                            for sh, th in zip(out.hidden_states, t_hiddens)
                        ]
                    ).mean()
                    loss = args.mse_weight * mse_loss + args.kl_weight * kl_loss + args.ce_weight * out.ce_loss
                    kl_val = float(kl_loss.detach().item())
                    mse_val = float(mse_loss.detach().item())
                    del t_hiddens
                elif use_stage_bc_teacher and teacher_model is not None:
                    kl_loss, _ = compute_online_teacher_kl(
                        student_logits=out.logits,
                        input_ids=x,
                        teacher_model=teacher_model,
                        vocab_size=cfg.vocab_size,
                        teacher_vocab_idx=teacher_vocab_idx,
                        labels=y,
                        mask_ignored=(args.stage == "sft"),
                        need_hiddens=False,
                        use_bf16=teacher_use_bf16,
                        sliced_lm_head=teacher_sliced_lm_head,
                    )
                    loss = out.loss + teacher_kl_weight * kl_loss
                    kl_val = float(kl_loss.detach().item())

            (loss / float(grad_accum)).backward()
            accum_loss += float(loss.detach().item()) / float(grad_accum)
            accum_ce += float(out.ce_loss.detach().item()) / float(grad_accum)
            accum_kl += kl_val / float(grad_accum)
            accum_mse += mse_val / float(grad_accum)
            last_tel = out.telemetry or {}

        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
        steps_in_window += 1

        if not math.isfinite(accum_loss) or not math.isfinite(accum_ce):
            signal.signal(signal.SIGTERM, prev_sigterm)
            raise RuntimeError(
                f"[{args.stage}] Non-finite loss detected at step {step}: loss={accum_loss}, ce={accum_ce}"
            )

        if step == start_step + 1 or step % max(1, args.log_interval) == 0 or step == max_steps:
            now = time.perf_counter()
            elapsed = max(now - t_start, 1e-6)
            win_sec = max(now - t_window_start, 1e-6)
            tok_s = (steps_in_window * tokens_per_step) / win_sec
            vram_gib = (
                float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
                if device.type == "cuda"
                else 0.0
            )
            t_window_start = now
            steps_in_window = 0
            msg = (
                f"[{args.stage}] step {step:5d}/{max_steps} | lr={step_lr:.2e} "
                f"| alpha={model.cfg.bitlinear_alpha:.3f} | loss={accum_loss:.4f} | ce={accum_ce:.4f}"
            )
            if teacher_model is not None:
                if args.stage == "a_align":
                    msg += f" | kl={accum_kl:.4f} | mse={accum_mse:.4f}"
                else:
                    msg += f" | kl={accum_kl:.4f}"
            msg += (
                f" | pkm_cov={last_tel.get('pkm_slot_coverage_pct', 0.0):.2f}% "
                f"| starved={last_tel.get('starved_blocks', 0)} "
                f"| tok/s={tok_s:,.0f} | vram={vram_gib:.2f}GiB | {elapsed:.1f}s"
            )
            print(msg, flush=True)
            with open(telemetry_path, "a", encoding="utf-8") as tf:
                tf.write(
                    json.dumps(
                        {
                            "step": step,
                            "stage": args.stage,
                            "lr": step_lr,
                            "alpha": model.cfg.bitlinear_alpha,
                            "loss": accum_loss,
                            "ce": accum_ce,
                            "kl": accum_kl,
                            "mse": accum_mse,
                            "pkm_cov": last_tel.get("pkm_slot_coverage_pct", 0.0),
                            "starved_blocks": last_tel.get("starved_blocks", 0),
                            "tok_s": round(tok_s, 1),
                            "peak_vram_gib": round(vram_gib, 3),
                            "elapsed_sec": round(elapsed, 2),
                        }
                    )
                    + "\n"
                )

        eval_every = int(getattr(args, "eval_every", 0))
        if eval_every > 0 and (step % eval_every == 0 or step == max_steps):
            val_ce = _run_validation()
            if val_ce is not None:
                val_ppl = math.exp(min(val_ce, 20.0))
                print(
                    f"[eval:{args.stage}] step {step:5d}/{max_steps} | val_ce={val_ce:.4f} | val_ppl={val_ppl:.2f}",
                    flush=True,
                )
                with open(telemetry_path, "a", encoding="utf-8") as tf:
                    tf.write(
                        json.dumps(
                            {
                                "event": "eval",
                                "step": step,
                                "stage": args.stage,
                                "alpha": model.cfg.bitlinear_alpha,
                                "val_ce": round(val_ce, 6),
                                "val_ppl": round(val_ppl, 4),
                            }
                        )
                        + "\n"
                    )

        if spot_stop_requested or stop_flag_path.exists():
            emerg_path = args.out_dir / f"ckpt_{args.stage}_spot_emergency.pt"
            _save_checkpoint(emerg_path, model, opt, step, args.stage, args.base_arch)
            print(f"[train_surgery] SPOT EMERGENCY checkpoint saved at step {step}: {emerg_path}", flush=True)
            signal.signal(signal.SIGTERM, prev_sigterm)
            return 0

        if args.save_every > 0 and step % args.save_every == 0 and step < max_steps:
            _save_checkpoint(
                args.out_dir / f"ckpt_{args.stage}_latest.pt",
                model, opt, step, args.stage, args.base_arch,
            )

    signal.signal(signal.SIGTERM, prev_sigterm)
    if not getattr(args, "skip_final_save", False):
        final_ckpt_path = args.out_dir / f"ckpt_{args.stage}.pt"
        _save_checkpoint(final_ckpt_path, model, opt, max_steps, args.stage, args.base_arch)
        print(f"[train_surgery] Saved checkpoint: {final_ckpt_path}", flush=True)

    # Optional automatic final `.trit` Export (ideal at end of Stage B / Stage C SFT!)
    if args.export_trit is not None or args.auto_export_trit:
        trit_out = (
            args.export_trit
            if args.export_trit is not None
            else (args.out_dir / f"{cfg.model_name.replace('-', '_')}_{args.stage}.trit")
        )
        export_model = CPUNativeLM(cfg)
        export_model.load_state_dict(_strip_compiled_prefix(model.state_dict()), strict=True)
        export_model.eval()
        export_model.set_bitlinear_alpha(1.0)
        trit_info = export_trit_runtime_bundle(
            export_model,
            trit_out,
            include_int8_lm_head=True,
            include_int4_hot_lm_head=(cfg.hot_vocab_size > 0),
        )
        print(f"[export_trit] Exported final .trit bundle: {trit_info}", flush=True)

    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="TritLine v0.3 Surgical Distillation, QAT Annealing & SFT Trainer.")
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "tritline_v03_mini_dryrun.yaml")
    p.add_argument("--base-arch", type=str, default="exaone4", choices=["exaone4", "qwen3"])
    p.add_argument("--stage", type=str, default="b_qat", choices=["a_align", "b_qat", "sft"])
    p.add_argument("--dry-run-mini", action="store_true", help="Run full CPU end-to-end mini surgical verification.")
    p.add_argument("--source-checkpoint", type=Path, default=None, help="HF safetensors file/dir for initial surgery.")
    p.add_argument("--vocab-map", type=Path, default=None, help="48K vocab_map.json for surgery & teacher logit slicing.")
    p.add_argument(
        "--teacher-model",
        type=str,
        default=None,
        help="HF repo ID or local path for online BF16 teacher (Stage A KL+MSE, Stage B/C Soft-Logit KL).",
    )
    p.add_argument("--init-checkpoint", type=Path, default=None)
    p.add_argument("--resume", type=Path, default=None, help="Resume model + optimizer + step from checkpoint.")
    p.add_argument("--data-dir", type=Path, default=None, help="Directory containing uint16 train.bin/val.bin.")
    p.add_argument("--sft-jsonl", type=Path, default=None, help="Stage C SFT JSONL from extract_qwen4_fast.py.")
    p.add_argument("--tokenizer", type=Path, default=None, help="pruned_tokenizer.json for Stage C SFT loader.")
    p.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "v03_dryrun_mini")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "xpu", "cpu"])
    p.add_argument("--dtype", type=str, default="fp32", choices=["fp32", "bf16"])
    p.add_argument("--compile", type=str, default="none", choices=["none", "mixers_only", "full"])
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--no-grad-ckpt", action="store_true", help="Explicitly disable gradient checkpointing (A100 80GB).")
    p.add_argument("--use-8bit-adam", action="store_true", help="Prefer bitsandbytes 8-bit AdamW (default off on A100).")
    p.add_argument("--max-steps", type=int, default=10)
    p.add_argument("--stage-a-steps", type=int, default=5)
    p.add_argument("--stage-b-steps", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--min-lr", type=float, default=None)
    p.add_argument("--warmup-steps", type=int, default=None)
    p.add_argument("--alpha-start", type=float, default=0.0)
    p.add_argument("--alpha-end", type=float, default=1.0)
    p.add_argument("--alpha-anneal-frac", type=float, default=1.0)
    p.add_argument("--kl-weight", type=float, default=0.5)
    p.add_argument(
        "--teacher-kl-weight",
        type=float,
        default=0.0,
        help="Optional online BF16 teacher Soft-Logit KL weight for Stage B/C (default 0.0 = disabled).",
    )
    p.add_argument("--mse-weight", type=float, default=1.0)
    p.add_argument("--ce-weight", type=float, default=0.2)
    p.add_argument(
        "--sft-weight-decay",
        type=float,
        default=0.0,
        help="Weight decay for Stage C SFT 2D weights (default 0.0 to avoid 1.58-bit master weight sign flips).",
    )
    p.add_argument(
        "--freeze-pkm",
        action="store_true",
        help="Freeze all Tier 2 PKM parameters (values, keys, q_proj, log_temp, gate).",
    )
    p.add_argument(
        "--pkm-lr-mult",
        type=float,
        default=None,
        help="Override PKM values LR multiplier (defaults to 1.0 in Stage C SFT, config pkm_lr_mult in Stage A/B).",
    )
    p.add_argument("--save-every", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=0, help="Evaluate held-out val_ce every N steps (and at max_steps).")
    p.add_argument("--sft-val-ratio", type=float, default=0.0, help="Optional held-out fraction of SFT JSONL for val_ce tracking.")
    p.add_argument("--skip-final-save", action="store_true", help="Skip final checkpoint save (for throughput probes).")
    p.add_argument("--log-interval", type=int, default=1)
    p.add_argument("--export-trit", type=Path, default=None, help="Explicit output path to auto-export final .trit.")
    p.add_argument("--auto-export-trit", action="store_true", help="Auto-export final .trit into --out-dir after training.")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dry_run_mini:
        run_dry_run_mini(
            config_path=args.config,
            out_dir=args.out_dir,
            stage_a_steps=args.stage_a_steps,
            stage_b_steps=args.stage_b_steps,
            seed=args.seed,
            base_arch=args.base_arch,
        )
        return 0
    return run_production_stage(args)


if __name__ == "__main__":
    sys.exit(main())
