#!/usr/bin/env python3
"""Export MiniCore-v0.2 checkpoint to flat 128B-aligned `.trit` bundle + `golden_step.bin`.

Generates:
- `<out-dir>/<model_name>.trit`: Zero-dependency flat binary for the C++20 Track A runtime
  (including both tied FP32 `tok_emb.weight` and INT8 per-row `lm_head.int8`).
- `<out-dir>/golden_step.bin`: 8-token incremental `CPUNativeLM.step()` reference recording
  input token IDs, per-layer output hidden states `[seq_len, n_layers, d_model]`, and
  final FP32 logits `[seq_len, vocab_size]`.
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from minicore.config import MiniCoreConfig, format_budget_report
from minicore.export import export_trit_runtime_bundle
from minicore.model import CPUNativeLM

GOLDEN_MAGIC = b"GOLD0002"


@torch.no_grad()
def write_golden_step_fixture(
    model: CPUNativeLM,
    output_path: Path,
    seq_len: int = 8,
    seed: int = 1234,
) -> dict:
    """Run exact incremental `step()` over `seq_len` tokens and dump layer hidden states + logits."""
    model.eval()
    cfg = model.cfg
    rng = np.random.default_rng(seed)
    token_ids = rng.integers(10, min(cfg.vocab_size - 10, 4000), size=seq_len, dtype=np.int32)

    states = model.init_states(batch_size=1, device=torch.device("cpu"), dtype=torch.float32)
    layer_hiddens = np.zeros((seq_len, cfg.n_layers, cfg.d_model), dtype=np.float32)
    all_logits = np.zeros((seq_len, cfg.vocab_size), dtype=np.float32)

    for t in range(seq_len):
        tok_t = torch.tensor([[int(token_ids[t])]], dtype=torch.long)
        x = model.tok_emb(tok_t)
        next_states = []
        for l_idx, block in enumerate(model.blocks):
            x, new_st, _, _ = block.step(x, state=states[l_idx])
            next_states.append(new_st)
            layer_hiddens[t, l_idx, :] = x[0, 0].detach().float().cpu().numpy()
        states = next_states
        x_norm = model.norm_f(x)
        logits = model.lm_head(x_norm)
        all_logits[t, :] = logits[0, 0].detach().float().cpu().numpy()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        # Header: magic[8] + seq_len(u32) + n_layers(u32) + d_model(u32) + vocab_size(u32) = 24 bytes
        f.write(struct.pack("<8sIIII", GOLDEN_MAGIC, seq_len, cfg.n_layers, cfg.d_model, cfg.vocab_size))
        f.write(token_ids.tobytes())
        for t in range(seq_len):
            f.write(layer_hiddens[t].tobytes())
            f.write(all_logits[t].tobytes())

    argmax_ids = [int(np.argmax(all_logits[t])) for t in range(seq_len)]
    return {
        "path": str(output_path),
        "seq_len": seq_len,
        "token_ids": token_ids.tolist(),
        "argmax_ids": argmax_ids,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export MiniCore checkpoint to `.trit` + `golden_step.bin`.")
    p.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "minicore_v02_full_pkm.yaml",
        help="Path to MiniCore YAML config.",
    )
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "runs" / "factkb_v02_full_pkm" / "checkpoint_final.pt",
        help="Optional trained checkpoint (.pt). If absent, initializes deterministically from --seed.",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "runs" / "track_a",
        help="Output directory for .trit and golden_step.bin.",
    )
    p.add_argument("--seq-len", type=int, default=8, help="Number of golden decode steps.")
    p.add_argument("--seed", type=int, default=42, help="Deterministic seed if untrained.")
    p.add_argument(
        "--boost-pkm-gate",
        type=float,
        default=None,
        help="Optional override for PKM residual gate (useful if testing untrained init).",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)
    cfg = MiniCoreConfig.from_yaml(args.config)
    model = CPUNativeLM(cfg).to(dtype=torch.float32, device="cpu").eval()

    if args.checkpoint is not None and args.checkpoint.exists():
        print(f"[export_for_cpp] Loading trained checkpoint: {args.checkpoint}")
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=True)
    else:
        print(f"[export_for_cpp] No checkpoint found at {args.checkpoint}; using deterministic init (seed={args.seed}).")
        with torch.no_grad():
            for b in model.blocks:
                if getattr(b.ffn, "router_bias", None) is not None:
                    b.ffn.router_bias.copy_(torch.linspace(-0.25, 0.25, cfg.n_blocks))
                if b.pkm_memory is not None:
                    b.pkm_memory.gate.fill_(0.25)

    if args.boost_pkm_gate is not None:
        with torch.no_grad():
            for b in model.blocks:
                if b.pkm_memory is not None:
                    b.pkm_memory.gate.fill_(args.boost_pkm_gate)

    print(format_budget_report(cfg))
    trit_path = args.out_dir / f"{cfg.model_name.replace('-', '_')}.trit"
    golden_path = args.out_dir / "golden_step.bin"

    trit_info = export_trit_runtime_bundle(model, trit_path, include_int8_lm_head=True)
    print(
        f"[export_for_cpp] Exported .trit bundle: {trit_info['path']} "
        f"({trit_info['num_tensors']} tensors, {trit_info['total_bytes'] / (1024 * 1024):.2f} MiB)"
    )

    gold_info = write_golden_step_fixture(model, golden_path, seq_len=args.seq_len, seed=1234)
    print(
        f"[export_for_cpp] Wrote golden fixture: {gold_info['path']} "
        f"(seq_len={gold_info['seq_len']}, tokens={gold_info['token_ids']}, argmax={gold_info['argmax_ids']})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
