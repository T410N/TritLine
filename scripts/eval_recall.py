#!/usr/bin/env python3
"""Synthetic Needle-in-a-Haystack / Passkey Recall evaluator (512~2048 context).

Compares 3:1 Hybrid (`MiniCore-v0.1`) vs Pure GLA (`12:0`) across context lengths
and needle insertion depths using the exact incremental O(1) decode path (`generate()`).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from minicore.config import MiniCoreConfig, compute_budget
from minicore.model import CPUNativeLM


def detect_device(requested: str = "auto") -> torch.device:
    req = requested.lower()
    if req != "auto":
        return torch.device(req)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


def _try_get_gpt2_encoding():
    try:
        import tiktoken

        return tiktoken.get_encoding("gpt2")
    except Exception:
        return None


def build_passkey_sample(
    context_len: int,
    depth: float,
    passkey_len: int,
    rng: np.random.Generator,
    vocab_size: int,
    use_tiktoken: bool = False,
) -> tuple[list[int], list[int]]:
    """Construct `(prompt_ids, target_passkey_ids)` with total prompt length == context_len."""
    if use_tiktoken:
        enc = _try_get_gpt2_encoding()
        if enc is not None:
            digits = "".join(str(int(rng.integers(0, 10))) for _ in range(passkey_len))
            passkey_ids = enc.encode_ordinary(digits)
            needle_ids = enc.encode_ordinary(f" The secret passkey is {digits}. Remember it.")
            query_ids = enc.encode_ordinary(" What is the secret passkey? The secret passkey is ")
            filler_unit = enc.encode_ordinary(
                " The meadow was quiet under the cool autumn sky as leaves drifted slowly across the stone path."
            )
            available = max(0, context_len - len(needle_ids) - len(query_ids))
            prefix_len = int(available * depth)
            suffix_len = available - prefix_len

            def _make_filler(n: int) -> list[int]:
                if n <= 0:
                    return []
                reps = (n // len(filler_unit)) + 2
                offset = int(rng.integers(0, len(filler_unit)))
                return (filler_unit * reps)[offset : offset + n]

            prompt = _make_filler(prefix_len) + needle_ids + _make_filler(suffix_len) + query_ids
            return prompt[-context_len:], passkey_ids

    # Deterministic offline passkey task (valid token IDs inside vocab)
    key_start = [10, 11]
    key_end = [12, 13]
    query_marker = [14, 15]
    passkey_ids = [int(x) for x in rng.integers(100, 110, size=passkey_len)]
    needle = key_start + passkey_ids + key_end

    available = max(0, context_len - len(needle) - len(query_marker))
    prefix_len = int(available * depth)
    suffix_len = available - prefix_len

    filler_hi = min(vocab_size - 10, 4000)
    prefix = [int(x) for x in rng.integers(200, filler_hi, size=prefix_len)]
    suffix = [int(x) for x in rng.integers(200, filler_hi, size=suffix_len)]
    prompt = prefix + needle + suffix + query_marker
    return prompt[-context_len:], passkey_ids


@torch.no_grad()
def evaluate_model_recall(
    model: CPUNativeLM,
    context_lengths: list[int],
    depths: list[float],
    samples_per_cell: int,
    passkey_len: int,
    device: torch.device,
    seed: int = 42,
    use_tiktoken: bool = False,
) -> dict[str, Any]:
    """Evaluate passkey exact-match, token-level recall, and NLL across contexts & depths."""
    model.eval()
    budget = compute_budget(model.cfg)
    results_by_ctx: dict[int, dict[str, float]] = {}

    for ctx_len in context_lengths:
        rng = np.random.default_rng(seed + ctx_len)
        exact_matches = 0
        token_matches = 0
        total_passkey_tokens = 0
        nll_sum = 0.0
        n_samples = 0
        decode_tokens_total = 0
        decode_time_total = 0.0

        for depth in depths:
            for _ in range(samples_per_cell):
                prompt_ids, target_ids = build_passkey_sample(
                    context_len=ctx_len,
                    depth=depth,
                    passkey_len=passkey_len,
                    rng=rng,
                    vocab_size=model.cfg.vocab_size,
                    use_tiktoken=use_tiktoken,
                )
                prompt_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)
                target_t = torch.tensor([target_ids], dtype=torch.long, device=device)

                # 1. Teacher-forced NLL of the passkey tokens given the full prompt
                full_seq = torch.cat([prompt_t, target_t], dim=1)
                logits = model(full_seq[:, :-1]).logits  # [1, ctx_len + K - 1, V]
                target_logits = logits[:, -len(target_ids) :, :]
                sample_nll = float(
                    F.cross_entropy(
                        target_logits.reshape(-1, target_logits.size(-1)),
                        target_t.reshape(-1),
                    ).item()
                )
                nll_sum += sample_nll

                # 2. Greedy incremental decode via O(1) prefill + step()
                t0 = time.perf_counter()
                gen_out = model.generate(
                    prompt_t,
                    max_new_tokens=len(target_ids),
                    temperature=0.0,
                )
                decode_time_total += time.perf_counter() - t0
                decode_tokens_total += len(target_ids)

                pred_ids = gen_out[0, -len(target_ids) :].tolist()
                if pred_ids == target_ids:
                    exact_matches += 1
                token_matches += sum(int(p == t) for p, t in zip(pred_ids, target_ids))
                total_passkey_tokens += len(target_ids)
                n_samples += 1

        results_by_ctx[ctx_len] = {
            "exact_match_pct": 100.0 * exact_matches / max(n_samples, 1),
            "token_recall_pct": 100.0 * token_matches / max(total_passkey_tokens, 1),
            "passkey_nll": nll_sum / max(n_samples, 1),
            "ms_per_gen_tok": 1000.0 * decode_time_total / max(decode_tokens_total, 1),
            "samples": n_samples,
        }

    return {
        "model_name": model.cfg.model_name,
        "layers": f"{budget.n_gla_layers} GLA + {budget.n_gqa_layers} GQA",
        "l3_state_mb": budget.l3_state_mb,
        "active_core_dram_mb": budget.active_core_dram_mb,
        "results": results_by_ctx,
    }


def load_model(cfg_path: Path, ckpt_path: Path | None, device: torch.device) -> CPUNativeLM:
    cfg = MiniCoreConfig.from_yaml(cfg_path)
    model = CPUNativeLM(cfg).to(device)
    if ckpt_path is not None:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        state_dict = ckpt.get("model_state_dict", ckpt)
        model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def format_comparison_table(reports: list[dict[str, Any]], context_lengths: list[int]) -> str:
    header = (
        f"{'Model':<24} | {'Pattern':<14} | {'L3 (MiB)':>8} | "
        + " | ".join(f"Ctx {c:>4} EM% (NLL)" for c in context_lengths)
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for rep in reports:
        cells = []
        for c in context_lengths:
            r = rep["results"][c]
            cells.append(f"{r['exact_match_pct']:6.1f}% ({r['passkey_nll']:5.2f})")
        lines.append(
            f"{rep['model_name']:<24} | {rep['layers']:<14} | {rep['l3_state_mb']:8.3f} | "
            + " | ".join(cells)
        )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate passkey/needle recall (512~2048 ctx) comparing 3:1 Hybrid vs Pure GLA."
    )
    p.add_argument(
        "--configs",
        type=Path,
        nargs="+",
        default=[Path("configs/minicore_v01.yaml"), Path("configs/minicore_v01_pure_gla.yaml")],
        help="One or more YAML config files to compare.",
    )
    p.add_argument(
        "--checkpoints",
        type=Path,
        nargs="*",
        default=None,
        help="Optional checkpoints matching --configs order (omit for random-init sanity check).",
    )
    p.add_argument("--context-lengths", type=int, nargs="+", default=[512, 1024, 2048])
    p.add_argument("--depths", type=float, nargs="+", default=[0.1, 0.5, 0.9])
    p.add_argument("--samples-per-cell", type=int, default=3)
    p.add_argument("--passkey-len", type=int, default=5)
    p.add_argument("--use-tiktoken", action="store_true", help="Use tiktoken gpt2 English passkey prompts.")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "xpu", "cpu"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-json", type=Path, default=None, help="Optional path to save JSON results.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    device = detect_device(args.device)

    ckpts: list[Path | None]
    if args.checkpoints:
        if len(args.checkpoints) != len(args.configs):
            raise ValueError("--checkpoints length must match --configs length.")
        ckpts = list(args.checkpoints)
    else:
        ckpts = [None] * len(args.configs)

    reports: list[dict[str, Any]] = []
    for cfg_path, ckpt_path in zip(args.configs, ckpts):
        print(f"[eval_recall] Loading {cfg_path} (ckpt={ckpt_path or 'untrained'}) on {device}...")
        model = load_model(cfg_path, ckpt_path, device)
        rep = evaluate_model_recall(
            model=model,
            context_lengths=args.context_lengths,
            depths=args.depths,
            samples_per_cell=args.samples_per_cell,
            passkey_len=args.passkey_len,
            device=device,
            seed=args.seed,
            use_tiktoken=args.use_tiktoken,
        )
        reports.append(rep)

    print("\n" + format_comparison_table(reports, args.context_lengths) + "\n")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(reports, f, indent=2)
        print(f"[eval_recall] Saved results to {args.out_json}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
