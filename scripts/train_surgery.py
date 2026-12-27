#!/usr/bin/env python3
"""TritLine v0.3 Surgical Distillation & QAT Annealing Trainer (RTX 3090 + CPU Dry-Run).

Stages:
- `a_align`: Stage A Layerwise MSE + KL logit alignment with `bitlinear_alpha = 0.0` (FP)
- `b_qat`:   Stage B Gradual QAT Annealing (`bitlinear_alpha: 0.0 -> 1.0`) + CE + PKM
- `sft`:     Stage C Full 1.58-bit (`bitlinear_alpha = 1.0`) SFT / domain adaptation

Supports:
- RTX 3090: BF16 autocast, Gradient Checkpointing, automatic `bitsandbytes` 8-bit AdamW
  with graceful fallback to standard `torch.optim.AdamW`, strict `pkm_values` group (`WD=0.0, lr*pkm_lr_mult`).
- `--dry-run-mini`: Full CPU end-to-end verification (synthetic EXAONE-4.0 teacher -> surgery ->
  Stage A 5 steps -> Stage B QAT annealing 5 steps -> `.trit` export + bit-exactness verification).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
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
from minicore.surgery import SyntheticExaone4Teacher, load_and_convert_exaone4


def detect_device(requested: str = "auto") -> torch.device:
    req = requested.lower()
    if req != "auto":
        return torch.device(req)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


def build_surgery_optimizer(
    model: CPUNativeLM,
    lr: float,
    weight_decay: float,
    betas: tuple[float, float] = (0.9, 0.95),
    prefer_8bit: bool = True,
) -> tuple[torch.optim.Optimizer, str]:
    """Build 8-bit AdamW (if bitsandbytes + CUDA available) or standard AdamW with PKM isolation."""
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
        mult = model.cfg.pkm_lr_mult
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
    return torch.optim.AdamW(groups, lr=lr, betas=betas), "torch.AdamW"


def run_dry_run_mini(
    config_path: Path,
    out_dir: Path,
    stage_a_steps: int = 5,
    stage_b_steps: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """End-to-end CPU dry-run: synthetic EXAONE-4.0 -> surgery -> Stage A -> Stage B QAT -> .trit export."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = MiniCoreConfig.from_yaml(config_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(format_budget_report(cfg))

    # 1. Create synthetic EXAONE-4.0 teacher (larger source vocab to test vocab_map slicing!)
    src_vocab = cfg.vocab_size + 128
    src_d_ff = cfg.d_model * 3  # 384 (tests both spine extraction and sparse tiling!)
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

    # Deterministic vocab_map selecting `cfg.vocab_size` IDs from `src_vocab`
    new_to_old = list(range(cfg.vocab_size))
    vocab_map = {"new_to_old": new_to_old, "hot_vocab_size": cfg.hot_vocab_size}

    # 2. Organ-transplant surgery
    student, surgery_report = load_and_convert_exaone4(
        teacher.state_dict(), cfg, vocab_map=vocab_map, seed=seed
    )
    print(f"[surgery] Converted synthetic EXAONE-4.0 -> {cfg.model_name}: {surgery_report}")

    # Structured synthetic mini-batch for repeatable convergence check
    rng = np.random.default_rng(seed)
    motif = rng.integers(5, min(64, cfg.vocab_size - 5), size=(2, 33))
    x_in = torch.tensor(motif[:, :-1], dtype=torch.long)
    y_tgt = torch.tensor(motif[:, 1:], dtype=torch.long)

    # Verify Step 0 PKM zero_values residual is strictly 0.0
    pkm_mod = student.blocks[cfg.resolved_pkm_layer_idx].pkm_memory
    assert pkm_mod is not None
    with torch.no_grad():
        pkm_step0 = pkm_mod(torch.randn(1, 4, cfg.d_model))
        assert float(pkm_step0.abs().max().item()) == 0.0, "PKM zero_values Step 0 must be 0.0"

    # 3. Stage A: Layerwise MSE + KL Alignment (bitlinear_alpha = 0.0 -> FP)
    student.train()
    student.set_bitlinear_alpha(0.0)
    opt_a, opt_name = build_surgery_optimizer(student, lr=2e-3, weight_decay=0.05)
    print(f"[stage_a_align] optimizer={opt_name} bitlinear_alpha=0.0 steps={stage_a_steps}")

    with torch.no_grad():
        t_logits, t_hiddens = teacher.forward_with_hiddens(x_in)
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

    # 4. Stage B: Gradual QAT Annealing (bitlinear_alpha: 0.0 -> 1.0)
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

    # 5. Export `.trit` bundle & verify bit-exactness at alpha=1.0
    student.eval()
    student.set_bitlinear_alpha(1.0)
    trit_path = out_dir / f"{cfg.model_name.replace('-', '_')}.trit"
    trit_info = export_trit_runtime_bundle(student, trit_path, include_int8_lm_head=True)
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


def run_production_stage(args: argparse.Namespace) -> int:
    """Production RTX 3090 training entry point for `--stage a_align | b_qat | sft`."""
    device = detect_device(args.device)
    cfg = MiniCoreConfig.from_yaml(args.config)
    raw = load_yaml_config(args.config)
    train_cfg = raw.get("train", {})

    if args.grad_checkpoint:
        cfg.gradient_checkpointing = True

    model = CPUNativeLM(cfg).to(device)
    if args.init_checkpoint is not None and args.init_checkpoint.exists():
        ckpt = torch.load(args.init_checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=True)

    lr = args.lr if args.lr is not None else float(train_cfg.get("lr", 3e-4))
    wd = float(train_cfg.get("weight_decay", 0.05))
    max_steps = args.max_steps
    seq_len = args.seq_len if args.seq_len is not None else int(train_cfg.get("seq_len", 512))
    bsz = args.batch_size if args.batch_size is not None else int(train_cfg.get("batch_size", 2))

    if args.stage == "a_align":
        model.set_bitlinear_alpha(0.0)
    elif args.stage == "sft":
        model.set_bitlinear_alpha(1.0)

    opt, opt_name = build_surgery_optimizer(model, lr=lr, weight_decay=wd)
    print(format_budget_report(cfg))
    print(
        f"[train_surgery] stage={args.stage} device={device} dtype={args.dtype} "
        f"optimizer={opt_name} steps={max_steps} grad_ckpt={cfg.gradient_checkpointing}"
    )

    if args.data_dir is None or not (args.data_dir / "train.bin").exists():
        raise FileNotFoundError(
            f"Production stage '{args.stage}' requires --data-dir with train.bin (or use --dry-run-mini)."
        )

    data = np.memmap(args.data_dir / "train.bin", dtype=np.uint16, mode="r")
    rng = np.random.default_rng(args.seed)
    use_bf16 = (args.dtype == "bf16") and (device.type in {"cuda", "xpu", "cpu"})
    model.train()

    for step in range(1, max_steps + 1):
        if args.stage == "b_qat":
            alpha = float(step - 1) / float(max(max_steps - 1, 1)) if max_steps > 1 else 1.0
            model.set_bitlinear_alpha(alpha)

        starts = rng.integers(0, len(data) - seq_len - 1, size=bsz)
        x = torch.from_numpy(np.stack([data[s : s + seq_len].astype(np.int64) for s in starts])).to(device)
        y = torch.from_numpy(np.stack([data[s + 1 : s + 1 + seq_len].astype(np.int64) for s in starts])).to(device)

        opt.zero_grad(set_to_none=True)
        if use_bf16:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                out = model(x, targets=y)
        else:
            out = model(x, targets=y)
        assert out.loss is not None and out.ce_loss is not None
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step == 1 or step % max(1, args.log_interval) == 0 or step == max_steps:
            print(
                f"[{args.stage}] step {step:4d}/{max_steps} | alpha={model.cfg.bitlinear_alpha:.2f} "
                f"| ce={out.ce_loss.item():.4f} | pkm_cov={out.telemetry['pkm_slot_coverage_pct']:.2f}%",
                flush=True,
            )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"config": cfg.to_dict(), "model_state_dict": model.state_dict()}, args.out_dir / f"ckpt_{args.stage}.pt")
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="TritLine v0.3 Surgical Distillation & QAT Annealing Trainer.")
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "tritline_v03_mini_dryrun.yaml")
    p.add_argument("--stage", type=str, default="b_qat", choices=["a_align", "b_qat", "sft"])
    p.add_argument("--dry-run-mini", action="store_true", help="Run full CPU end-to-end mini surgical verification.")
    p.add_argument("--init-checkpoint", type=Path, default=None)
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "v03_dryrun_mini")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "xpu", "cpu"])
    p.add_argument("--dtype", type=str, default="fp32", choices=["fp32", "bf16"])
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--max-steps", type=int, default=10)
    p.add_argument("--stage-a-steps", type=int, default=5)
    p.add_argument("--stage-b-steps", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--log-interval", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.dry_run_mini:
        run_dry_run_mini(
            config_path=args.config,
            out_dir=args.out_dir,
            stage_a_steps=args.stage_a_steps,
            stage_b_steps=args.stage_b_steps,
            seed=args.seed,
        )
        return 0
    return run_production_stage(args)


if __name__ == "__main__":
    sys.exit(main())
