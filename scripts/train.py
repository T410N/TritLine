#!/usr/bin/env python3
"""Training loop for MiniCore-v0.1 and MiniCore-v0.2 (CPU / CUDA / Intel XPU).

Features:
- Auto device detection (cuda -> xpu -> cpu) with `--device` override.
- BitNet QAT schedule: high initial LR (1.5e-3 default), linear warmup, cosine decay,
  gradient clipping, and AdamW separating:
    1. `decay`: matrix weights (weight_decay > 0, lr = base_lr)
    2. `no_decay`: norms/biases/1D scalars (weight_decay = 0.0, lr = base_lr)
    3. `pkm_values`: Tier 2 PKM value table (weight_decay = 0.0, lr = base_lr * pkm_lr_mult)
- Console + JSONL telemetry every log step (CE Loss, PPL, Aux Loss, Effective Active FFN %,
  Router Entropy, Starved Blocks, Router Bias min/max, PKM Coverage %, Ternary {-1, 0, +1} %, tok/s).
- Optional end-of-run Track A 3-Tier export & bit-exactness verification (< 1e-5).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from minicore.config import MiniCoreConfig, format_budget_report, load_yaml_config
from minicore.export import export_ternary_checkpoint, verify_export_bit_exactness
from minicore.ffn import SparseMicroBlockFFN
from minicore.model import CPUNativeLM


def detect_device(requested: str = "auto") -> torch.device:
    """Auto-detect accelerator in order: cuda -> xpu -> cpu (or honor explicit override)."""
    req = requested.lower()
    if req != "auto":
        return torch.device(req)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


def build_optimizer(
    model: CPUNativeLM,
    lr: float,
    weight_decay: float,
    betas: tuple[float, float],
    pkm_lr_mult: float | None = None,
) -> torch.optim.AdamW:
    """Create AdamW with strict separation for `decay`, `no_decay`, and `pkm_values`.

    Critical v0.2 rule: `pkm_memory.values.weight` MUST receive `weight_decay = 0.0`
    and `lr = base_lr * pkm_lr_mult` so unselected sparse slots never decay to zero.
    """
    eff_pkm_mult = model.cfg.pkm_lr_mult if pkm_lr_mult is None else pkm_lr_mult
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    pkm_value_params: list[torch.nn.Parameter] = []
    seen: set[int] = set()

    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        lname = name.lower()
        if "pkm_memory.values." in lname or lname.endswith("pkm.values.weight"):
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

    param_groups: list[dict[str, Any]] = [
        {
            "name": "decay",
            "params": decay_params,
            "weight_decay": weight_decay,
            "lr": lr,
            "lr_scale": 1.0,
        },
        {
            "name": "no_decay",
            "params": no_decay_params,
            "weight_decay": 0.0,
            "lr": lr,
            "lr_scale": 1.0,
        },
    ]
    if pkm_value_params:
        param_groups.append(
            {
                "name": "pkm_values",
                "params": pkm_value_params,
                "weight_decay": 0.0,
                "lr": lr * eff_pkm_mult,
                "lr_scale": eff_pkm_mult,
            }
        )
    return torch.optim.AdamW(param_groups, lr=lr, betas=betas)


def format_optimizer_groups(optimizer: torch.optim.Optimizer) -> str:
    lines = ["[optimizer] AdamW parameter groups:"]
    for pg in optimizer.param_groups:
        n_params = sum(p.numel() for p in pg["params"])
        lines.append(
            f"  - {pg.get('name', 'unnamed'):<12} | params={n_params:>11,} "
            f"| lr={pg['lr']:.2e} (scale={pg.get('lr_scale', 1.0):.1f}x) "
            f"| weight_decay={pg['weight_decay']:.4f}"
        )
    return "\n".join(lines)


def get_cosine_lr(
    step: int,
    max_steps: int,
    warmup_steps: int,
    base_lr: float,
    min_lr: float,
) -> float:
    """Linear warmup followed by cosine decay to min_lr."""
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    if step >= max_steps:
        return min_lr
    decay_steps = max(1, max_steps - warmup_steps)
    progress = float(step - warmup_steps) / float(decay_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))
    return min_lr + (base_lr - min_lr) * cosine


class MemmapTokenDataset:
    """Zero-copy uint16 memmap token sampler for language modeling."""

    def __init__(self, path: Path) -> None:
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.length = len(self.data)

    def sample_batch(
        self,
        batch_size: int,
        seq_len: int,
        rng: np.random.Generator,
        device: torch.device,
    ) -> tuple[Tensor, Tensor]:
        max_start = self.length - seq_len - 1
        if max_start <= 0:
            raise ValueError(
                f"Dataset length ({self.length}) must exceed seq_len + 1 ({seq_len + 1})."
            )
        starts = rng.integers(0, max_start, size=batch_size)
        x_np = np.stack([self.data[s : s + seq_len].astype(np.int64) for s in starts])
        y_np = np.stack([self.data[s + 1 : s + 1 + seq_len].astype(np.int64) for s in starts])
        return (
            torch.from_numpy(x_np).to(device, non_blocking=True),
            torch.from_numpy(y_np).to(device, non_blocking=True),
        )


@torch.no_grad()
def evaluate(
    model: CPUNativeLM,
    val_ds: MemmapTokenDataset,
    batch_size: int,
    seq_len: int,
    eval_batches: int,
    device: torch.device,
    seed: int = 12345,
) -> dict[str, float]:
    model.eval()
    rng = np.random.default_rng(seed)
    ce_losses: list[float] = []
    aux_losses: list[float] = []
    for _ in range(eval_batches):
        x, y = val_ds.sample_batch(batch_size, seq_len, rng, device)
        out = model(x, targets=y)
        assert out.ce_loss is not None and out.aux_loss is not None
        ce_losses.append(float(out.ce_loss.item()))
        aux_losses.append(float(out.aux_loss.item()))
    model.train()
    mean_ce = sum(ce_losses) / max(len(ce_losses), 1)
    mean_aux = sum(aux_losses) / max(len(aux_losses), 1)
    return {
        "val_ce_loss": mean_ce,
        "val_ppl": math.exp(min(mean_ce, 20.0)),
        "val_aux_loss": mean_aux,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train MiniCore-v0.1 or MiniCore-v0.2 config.")
    p.add_argument("--config", type=Path, required=True, help="Path to YAML config file.")
    p.add_argument("--data-dir", type=Path, required=True, help="Directory containing train.bin / val.bin.")
    p.add_argument("--out-dir", type=Path, default=Path("runs/minicore"), help="Output directory.")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "xpu", "cpu"])
    p.add_argument("--dtype", type=str, default="fp32", choices=["fp32", "bf16"])

    # Optional CLI overrides over YAML `train:` / `model:` sections
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--grad-accum-steps", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--min-lr", type=float, default=None)
    p.add_argument("--warmup-steps", type=int, default=None)
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--grad-clip", type=float, default=None)
    p.add_argument("--router-bias-gamma", type=float, default=None)
    p.add_argument("--pkm-lr-mult", type=float, default=None)
    p.add_argument("--log-interval", type=int, default=None)
    p.add_argument("--eval-interval", type=int, default=None)
    p.add_argument("--eval-batches", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument(
        "--export-verify",
        action="store_true",
        help="Export packed Track A checkpoint and run bit-exactness verification (< 1e-5).",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    raw_cfg = load_yaml_config(args.config)
    model_cfg = MiniCoreConfig.from_yaml(args.config)
    if args.router_bias_gamma is not None:
        model_cfg.router_bias_gamma = args.router_bias_gamma
    if args.pkm_lr_mult is not None:
        model_cfg.pkm_lr_mult = args.pkm_lr_mult

    train_cfg: dict[str, Any] = dict(raw_cfg.get("train", {}))

    seed = args.seed if args.seed is not None else int(train_cfg.get("seed", 42))
    seq_len = args.seq_len if args.seq_len is not None else int(train_cfg.get("seq_len", 512))
    batch_size = args.batch_size if args.batch_size is not None else int(train_cfg.get("batch_size", 8))
    grad_accum = (
        args.grad_accum_steps
        if args.grad_accum_steps is not None
        else int(train_cfg.get("grad_accum_steps", 1))
    )
    max_steps = args.max_steps if args.max_steps is not None else int(train_cfg.get("max_steps", 1000))
    base_lr = args.lr if args.lr is not None else float(train_cfg.get("lr", 1.5e-3))
    min_lr = args.min_lr if args.min_lr is not None else float(train_cfg.get("min_lr", base_lr * 0.1))
    warmup_steps = (
        args.warmup_steps
        if args.warmup_steps is not None
        else int(train_cfg.get("warmup_steps", min(200, max(1, max_steps // 10))))
    )
    weight_decay = (
        args.weight_decay if args.weight_decay is not None else float(train_cfg.get("weight_decay", 0.1))
    )
    beta1 = float(train_cfg.get("beta1", 0.9))
    beta2 = float(train_cfg.get("beta2", 0.95))
    grad_clip = args.grad_clip if args.grad_clip is not None else float(train_cfg.get("grad_clip", 1.0))
    log_interval = (
        args.log_interval if args.log_interval is not None else int(train_cfg.get("log_interval", 10))
    )
    eval_interval = (
        args.eval_interval if args.eval_interval is not None else int(train_cfg.get("eval_interval", 250))
    )
    eval_batches = (
        args.eval_batches if args.eval_batches is not None else int(train_cfg.get("eval_batches", 10))
    )

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    device = detect_device(args.device)
    amp_dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    use_autocast = (args.dtype == "bf16") and (device.type in {"cuda", "xpu", "cpu"})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    telemetry_path = args.out_dir / "telemetry.jsonl"

    print(format_budget_report(model_cfg))
    print(
        f"[train] device={device} dtype={args.dtype} steps={max_steps} "
        f"bsz={batch_size}x{grad_accum} seq_len={seq_len} lr={base_lr:.2e} "
        f"warmup={warmup_steps} lb={model_cfg.load_balance_mode}"
        + (f"(gamma={model_cfg.router_bias_gamma})" if model_cfg.load_balance_mode == "bias" else "")
    )

    train_ds = MemmapTokenDataset(args.data_dir / "train.bin")
    val_ds = MemmapTokenDataset(args.data_dir / "val.bin")

    model = CPUNativeLM(model_cfg).to(device)
    optimizer = build_optimizer(
        model, lr=base_lr, weight_decay=weight_decay, betas=(beta1, beta2)
    )
    print(format_optimizer_groups(optimizer))

    # For grad_accum > 1 in Loss-Free Bias mode, aggregate hits across micro-batches before updating bias
    sparse_ffns = [
        b.ffn for b in model.blocks if isinstance(b.ffn, SparseMicroBlockFFN)
    ]
    if grad_accum > 1 and model_cfg.load_balance_mode == "bias":
        for ffn in sparse_ffns:
            ffn.auto_update_router_bias = False

    tokens_per_step = batch_size * grad_accum * seq_len
    model.train()

    with open(telemetry_path, "w", encoding="utf-8") as log_file:
        for step in range(1, max_steps + 1):
            t0 = time.perf_counter()
            lr = get_cosine_lr(step - 1, max_steps, warmup_steps, base_lr, min_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr * float(pg.get("lr_scale", 1.0))

            optimizer.zero_grad(set_to_none=True)

            ce_accum = 0.0
            aux_accum = 0.0
            total_accum = 0.0
            last_tel: dict[str, Any] = {}
            accum_hits: list[Tensor] | None = (
                [torch.zeros(model_cfg.n_blocks, dtype=torch.long) for _ in sparse_ffns]
                if (grad_accum > 1 and model_cfg.load_balance_mode == "bias")
                else None
            )

            for _ in range(grad_accum):
                x, y = train_ds.sample_batch(batch_size, seq_len, rng, device)
                if use_autocast:
                    with torch.autocast(device_type=device.type, dtype=amp_dtype):
                        out = model(x, targets=y)
                else:
                    out = model(x, targets=y)

                assert out.loss is not None and out.ce_loss is not None and out.aux_loss is not None
                loss = out.loss / float(grad_accum)
                loss.backward()

                ce_accum += float(out.ce_loss.item()) / float(grad_accum)
                aux_accum += float(out.aux_loss.item()) / float(grad_accum)
                total_accum += float(out.loss.item()) / float(grad_accum)
                last_tel = out.telemetry or {}

                if accum_hits is not None:
                    for i, ffn in enumerate(sparse_ffns):
                        if ffn.last_stats is not None and ffn.last_stats.block_hits is not None:
                            accum_hits[i] += ffn.last_stats.block_hits

            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip).item())
            optimizer.step()

            if accum_hits is not None:
                for ffn, hits in zip(sparse_ffns, accum_hits):
                    ffn.update_router_bias(hits)
                if sparse_ffns:
                    last_tel["router_bias_min"] = min(
                        float(f.router_bias.min().item()) for f in sparse_ffns if f.router_bias is not None
                    )
                    last_tel["router_bias_max"] = max(
                        float(f.router_bias.max().item()) for f in sparse_ffns if f.router_bias is not None
                    )

            dt = time.perf_counter() - t0
            tok_per_sec = tokens_per_step / max(dt, 1e-9)

            should_log = (step == 1) or (step % log_interval == 0) or (step == max_steps)
            if should_log:
                trit_dist = model.ternary_weight_distribution()
                ppl = math.exp(min(ce_accum, 20.0))

                record: dict[str, Any] = {
                    "step": step,
                    "lr": lr,
                    "ce_loss": ce_accum,
                    "ppl": ppl,
                    "aux_loss": aux_accum,
                    "total_loss": total_accum,
                    "grad_norm": grad_norm,
                    "structural_skip_pct": last_tel.get("structural_skip_ratio", 0.0) * 100.0,
                    "intra_block_zero_pct": last_tel.get("intra_block_zero_ratio", 0.0) * 100.0,
                    "effective_active_ffn_pct": last_tel.get("effective_active_ffn_ratio", 0.0) * 100.0,
                    "router_entropy": last_tel.get("router_entropy", 0.0),
                    "router_entropy_norm": last_tel.get("router_entropy_norm", 0.0),
                    "min_block_hits": last_tel.get("min_block_hits", 0),
                    "max_block_hits": last_tel.get("max_block_hits", 0),
                    "dead_blocks_total": last_tel.get("dead_blocks_total", 0),
                    "starved_blocks": last_tel.get("starved_blocks", 0),
                    "starved_blocks_avg": last_tel.get("starved_blocks_avg", 0.0),
                    "router_bias_min": last_tel.get("router_bias_min", 0.0),
                    "router_bias_max": last_tel.get("router_bias_max", 0.0),
                    "pkm_slot_coverage_pct": last_tel.get("pkm_slot_coverage_pct", 0.0),
                    "pkm_entropy": last_tel.get("pkm_entropy", 0.0),
                    "pkm_gate": last_tel.get("pkm_gate", 0.0),
                    "trit_neg1_pct": trit_dist["neg1"] * 100.0,
                    "trit_zero_pct": trit_dist["zero"] * 100.0,
                    "trit_pos1_pct": trit_dist["pos1"] * 100.0,
                    "tok_per_sec": tok_per_sec,
                    "step_time_ms": dt * 1000.0,
                }

                if eval_interval > 0 and (step % eval_interval == 0 or step == max_steps):
                    val_metrics = evaluate(
                        model, val_ds, batch_size, seq_len, eval_batches, device, seed=seed + 1
                    )
                    record.update(val_metrics)

                log_file.write(json.dumps(record) + "\n")
                log_file.flush()

                bias_str = (
                    f" bias=[{record['router_bias_min']:+.2f},{record['router_bias_max']:+.2f}]"
                    if model_cfg.load_balance_mode == "bias"
                    else ""
                )
                pkm_str = (
                    f" | pkm_cov={record['pkm_slot_coverage_pct']:.2f}% (g={record['pkm_gate']:+.3f})"
                    if model_cfg.use_pkm
                    else ""
                )
                val_str = (
                    f" | val_ce={record['val_ce_loss']:.4f}" if "val_ce_loss" in record else ""
                )
                print(
                    f"step {step:4d}/{max_steps} | ce={ce_accum:.4f} (ppl={ppl:7.2f}) "
                    f"| aux={aux_accum:.3f} | eff_ffn={record['effective_active_ffn_pct']:5.2f}% "
                    f"| H={record['router_entropy']:.2f} ({record['router_entropy_norm']:.2f}) "
                    f"hits=[{record['min_block_hits']},{record['max_block_hits']}] "
                    f"starved={record['starved_blocks']}{bias_str}{pkm_str} "
                    f"| trits={record['trit_neg1_pct']:.1f}/{record['trit_zero_pct']:.1f}/{record['trit_pos1_pct']:.1f}% "
                    f"| {tok_per_sec:5.1f} tok/s{val_str}",
                    flush=True,
                )

    ckpt_path = args.out_dir / "checkpoint_final.pt"
    torch.save(
        {
            "config": model_cfg.to_dict(),
            "model_state_dict": model.state_dict(),
            "step": max_steps,
        },
        ckpt_path,
    )
    print(f"[train] Saved checkpoint to {ckpt_path}")

    if args.export_verify and model_cfg.use_bitlinear:
        export_path = args.out_dir / "exported_ternary.pt"
        payload = export_ternary_checkpoint(model, output_path=export_path)
        sample_x, _ = val_ds.sample_batch(min(2, batch_size), min(32, seq_len), rng, device)
        ver = verify_export_bit_exactness(model, payload, input_ids=sample_x, atol=1e-5)
        ver_path = args.out_dir / "export_verification.json"
        with open(ver_path, "w", encoding="utf-8") as f:
            json.dump(ver.to_dict(), f, indent=2)
        print(
            f"[export] Verified {export_path}: passed={ver.passed} "
            f"max_weight_diff={ver.max_weight_abs_diff:.3e} "
            f"max_logit_diff={ver.max_logit_abs_diff:.3e} "
            f"tiers={ver.tier_bytes}"
        )
        if not ver.passed:
            raise RuntimeError(f"Export bit-exactness verification FAILED: {ver}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
