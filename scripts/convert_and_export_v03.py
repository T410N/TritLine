#!/usr/bin/env python3
"""M1 Conversion, `.trit` Export & Golden Fixture Generator for TritLine v0.3.

Supports:
- `--mode mini`: Converts synthetic EXAONE-4.0 (with llama3 RoPE scaling, non-unit norms,
  awakened PKM values, non-zero router_bias) -> `runs/v03_12b/tritline_v03_mini.trit`
  + 8-token `runs/v03_12b/golden_v03_mini.bin`.
- `--mode exaone12b`: Streams real `LGAI-EXAONE/EXAONE-4.0-1.2B/model.safetensors`
  tensor-by-tensor via `SafeTensorsReader` + `runs/v03_prep/pruned_exaone4_48k/vocab_map.json`
  -> `runs/v03_12b/tritline_v03_exaone12b.trit` + 4-token `runs/v03_12b/golden_v03_12b.bin`
  with strict intermediate cleanup (`del`, `gc.collect()`) and peak RSS (`VmHWM`) reporting.
"""

from __future__ import annotations

import argparse
import gc
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from minicore.config import MiniCoreConfig, format_budget_report
from minicore.export import export_trit_runtime_bundle
from minicore.model import CPUNativeLM
from minicore.surgery import SyntheticExaone4Teacher, load_and_convert_exaone4

GOLDEN_MAGIC = b"GOLD0002"


def read_proc_rss_mib() -> tuple[float, float]:
    """Return (current VmRSS MiB, peak VmHWM MiB) from Linux /proc/self/status."""
    rss_kb = 0.0
    hwm_kb = 0.0
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss_kb = float(line.split()[1])
                elif line.startswith("VmHWM:"):
                    hwm_kb = float(line.split()[1])
    except OSError:
        pass
    return rss_kb / 1024.0, hwm_kb / 1024.0


@torch.no_grad()
def write_golden_step_fixture(
    model: CPUNativeLM,
    output_path: Path,
    seq_len: int = 8,
    seed: int = 1234,
) -> dict:
    """Run exact incremental `step()` over `seq_len` tokens and dump layer hiddens + FP32 logits."""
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
        del tok_t, x, x_norm, logits

    del states
    gc.collect()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(struct.pack("<8sIIII", GOLDEN_MAGIC, seq_len, cfg.n_layers, cfg.d_model, cfg.vocab_size))
        f.write(token_ids.tobytes())
        for t in range(seq_len):
            f.write(layer_hiddens[t].tobytes())
            f.write(all_logits[t].tobytes())

    argmax_ids = [int(np.argmax(all_logits[t])) for t in range(seq_len)]
    del layer_hiddens, all_logits
    gc.collect()
    return {
        "path": str(output_path),
        "seq_len": seq_len,
        "token_ids": token_ids.tolist(),
        "argmax_ids": argmax_ids,
    }


def run_mini(out_dir: Path, seq_len: int, seed: int) -> dict:
    """Build v0.3 mini model with all v0.3 features active and export .trit + golden."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = MiniCoreConfig.from_yaml(ROOT / "configs" / "tritline_v03_mini_dryrun.yaml")
    # Exercise llama3 RoPE scaling in mini too so C++ rope.inv_freq loading is parity-tested!
    cfg.rope_theta = 1000000.0
    cfg.rope_scaling = {
        "rope_type": "llama3",
        "factor": 16.0,
        "high_freq_factor": 4.0,
        "low_freq_factor": 1.0,
        "original_max_position_embeddings": 8192,
    }
    cfg.bitlinear_alpha = 1.0

    teacher = SyntheticExaone4Teacher(
        vocab_size=cfg.vocab_size + 128,
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        n_kv_heads=cfg.n_kv_heads,
        d_ff=cfg.d_model * 3,
        rope_theta=cfg.rope_theta,
        eps=cfg.norm_eps,
        rope_scaling=cfg.rope_scaling,
    ).eval()
    with torch.no_grad():
        for lyr in teacher.model.layers:
            lyr.self_attn.q_norm.weight.uniform_(0.6, 1.4)
            lyr.self_attn.k_norm.weight.uniform_(0.6, 1.4)
            lyr.post_attention_layernorm.weight.uniform_(0.6, 1.4)
            lyr.post_feedforward_layernorm.weight.uniform_(0.6, 1.4)

    vocab_map = {"new_to_old": list(range(cfg.vocab_size)), "hot_vocab_size": cfg.hot_vocab_size}
    student, report = load_and_convert_exaone4(teacher.state_dict(), cfg, vocab_map=vocab_map, seed=seed)
    del teacher
    gc.collect()

    # Exercise non-zero router_bias and awakened (non-zero) PKM values + gate=1.0
    with torch.no_grad():
        for b in student.blocks:
            if getattr(b.ffn, "router_bias", None) is not None:
                b.ffn.router_bias.copy_(torch.linspace(-0.25, 0.25, cfg.n_blocks))
            if b.pkm_memory is not None:
                b.pkm_memory.values.weight.normal_(mean=0.0, std=0.05)
                b.pkm_memory.gate.fill_(1.0)

    student.eval()
    student.set_bitlinear_alpha(1.0)
    print(format_budget_report(cfg))

    trit_path = out_dir / "tritline_v03_mini.trit"
    golden_path = out_dir / "golden_v03_mini.bin"
    trit_info = export_trit_runtime_bundle(
        student, trit_path, include_int8_lm_head=True, include_int4_hot_lm_head=True
    )
    gold_info = write_golden_step_fixture(student, golden_path, seq_len=seq_len, seed=1234)
    rss, hwm = read_proc_rss_mib()
    summary = {
        "mode": "mini",
        "surgery": report,
        "trit": trit_info,
        "golden": gold_info,
        "rss_mib": round(rss, 2),
        "peak_rss_mib": round(hwm, 2),
    }
    print(json.dumps(summary, indent=2))
    return summary


def run_exaone12b(
    safetensors_path: Path,
    vocab_map_path: Path,
    out_dir: Path,
    seq_len: int,
    seed: int,
) -> dict:
    """Stream real EXAONE-4.0-1.2B -> TritLine v0.3 -> .trit + golden (< 18 GB peak RAM)."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)

    cfg = MiniCoreConfig.from_yaml(ROOT / "configs" / "tritline_v03_exaone12b.yaml")
    print(format_budget_report(cfg), flush=True)

    rss0, hwm0 = read_proc_rss_mib()
    print(f"[12B] Start RSS={rss0:.1f} MiB, Peak={hwm0:.1f} MiB", flush=True)

    if not safetensors_path.exists():
        raise FileNotFoundError(f"EXAONE-4.0-1.2B safetensors not found: {safetensors_path}")
    if not vocab_map_path.exists():
        raise FileNotFoundError(f"48K vocab_map.json not found: {vocab_map_path}")

    print(f"[12B] Streaming surgery from {safetensors_path} ...", flush=True)
    student, report = load_and_convert_exaone4(
        safetensors_path, cfg, vocab_map=vocab_map_path, seed=seed
    )
    gc.collect()
    rss1, hwm1 = read_proc_rss_mib()
    print(
        f"[12B] Surgery done in {time.perf_counter() - t0:.1f}s | "
        f"RSS={rss1:.1f} MiB, Peak={hwm1:.1f} MiB",
        flush=True,
    )

    student.eval()
    student.set_bitlinear_alpha(1.0)

    trit_path = out_dir / "tritline_v03_exaone12b.trit"
    golden_path = out_dir / "golden_v03_12b.bin"

    t_exp = time.perf_counter()
    print(f"[12B] Streaming export to {trit_path} ...", flush=True)
    trit_info = export_trit_runtime_bundle(
        student, trit_path, include_int8_lm_head=True, include_int4_hot_lm_head=True
    )
    gc.collect()
    rss2, hwm2 = read_proc_rss_mib()
    print(
        f"[12B] Export done in {time.perf_counter() - t_exp:.1f}s | "
        f"file={trit_info['total_bytes'] / (1024 * 1024):.2f} MiB ({trit_info['num_tensors']} tensors) | "
        f"RSS={rss2:.1f} MiB, Peak={hwm2:.1f} MiB",
        flush=True,
    )

    t_gold = time.perf_counter()
    print(f"[12B] Generating {seq_len}-token golden fixture {golden_path} ...", flush=True)
    gold_info = write_golden_step_fixture(student, golden_path, seq_len=seq_len, seed=1234)
    del student
    gc.collect()
    rss3, hwm3 = read_proc_rss_mib()
    print(
        f"[12B] Golden done in {time.perf_counter() - t_gold:.1f}s | "
        f"RSS={rss3:.1f} MiB, Peak={hwm3:.1f} MiB ({hwm3 / 1024.0:.2f} GiB)",
        flush=True,
    )

    summary = {
        "mode": "exaone12b",
        "source_safetensors": str(safetensors_path),
        "vocab_map": str(vocab_map_path),
        "surgery": report,
        "trit": trit_info,
        "golden": gold_info,
        "peak_rss_mib": round(hwm3, 2),
        "peak_rss_gib": round(hwm3 / 1024.0, 3),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    with open(out_dir / "exaone12b_m1_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description="TritLine v0.3 M1 surgery + .trit + golden generator.")
    p.add_argument("--mode", choices=["mini", "exaone12b"], required=True)
    p.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "v03_12b")
    p.add_argument(
        "--safetensors",
        type=Path,
        default=ROOT / "data" / "checkpoints" / "LGAI-EXAONE__EXAONE-4.0-1.2B" / "model.safetensors",
    )
    p.add_argument(
        "--vocab-map",
        type=Path,
        default=ROOT / "runs" / "v03_prep" / "pruned_exaone4_48k" / "vocab_map.json",
    )
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "mini":
        run_mini(args.out_dir, seq_len=args.seq_len or 8, seed=args.seed)
    else:
        run_exaone12b(
            args.safetensors,
            args.vocab_map,
            args.out_dir,
            seq_len=args.seq_len or 4,
            seed=args.seed,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
