#!/usr/bin/env python3
"""Evaluate held-out Synthetic Entity-Fact KB queries across MiniCore revisions.

Measures:
- Exact-Match Accuracy (%) via greedy O(1) incremental `model.generate()`
- Token-Level Recall Accuracy (%)
- Mean Target Token Log-Probability (`-CE` on target tokens; higher is better)
- Target Perplexity (`exp(-mean_log_prob)`)
- Tier 0 / Tier 1 / Tier 2 hardware footprint alongside accuracy
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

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


def load_queries(path: Path, max_queries: int | None = None) -> list[dict[str, Any]]:
    queries: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            queries.append(json.loads(line))
            if max_queries is not None and len(queries) >= max_queries:
                break
    if not queries:
        raise ValueError(f"No queries found in {path}")
    return queries


def load_model(cfg_path: Path, ckpt_path: Path | None, device: torch.device) -> CPUNativeLM:
    cfg = MiniCoreConfig.from_yaml(cfg_path)
    model = CPUNativeLM(cfg).to(device)
    if ckpt_path is not None:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        state_dict = ckpt.get("model_state_dict", ckpt)
        model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


@torch.no_grad()
def evaluate_fact_kb(
    model: CPUNativeLM,
    queries: list[dict[str, Any]],
    device: torch.device,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Batched held-out Fact-KB evaluation grouping queries by (prompt_len, target_len)."""
    model.eval()
    budget = compute_budget(model.cfg)

    # Group queries by exact (prompt_len, target_len) so batches need zero padding
    buckets: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for q in queries:
        key = (len(q["prompt_ids"]), len(q["target_ids"]))
        buckets.setdefault(key, []).append(q)

    exact_matches = 0
    token_matches = 0
    total_target_tokens = 0
    log_prob_sum = 0.0

    for (_, k), group in buckets.items():
        for start in range(0, len(group), batch_size):
            batch = group[start : start + batch_size]
            prompt_t = torch.tensor([q["prompt_ids"] for q in batch], dtype=torch.long, device=device)
            target_t = torch.tensor([q["target_ids"] for q in batch], dtype=torch.long, device=device)

            # 1. Teacher-forced mean log-prob on target tokens
            full_seq = torch.cat([prompt_t, target_t], dim=1)
            logits = model(full_seq[:, :-1]).logits  # [B, P + K - 1, V]
            target_logits = logits[:, -k:, :]
            log_probs = F.log_softmax(target_logits.float(), dim=-1)
            gathered_lp = log_probs.gather(dim=-1, index=target_t.unsqueeze(-1)).squeeze(-1)
            log_prob_sum += float(gathered_lp.sum().item())

            # 2. Batched greedy incremental O(1) decode via `generate()`
            gen = model.generate(prompt_t, max_new_tokens=k, temperature=0.0)
            preds = gen[:, -k:].tolist()
            for pred_ids, q in zip(preds, batch):
                tgt_ids = q["target_ids"]
                if pred_ids == tgt_ids:
                    exact_matches += 1
                token_matches += sum(int(p == t) for p, t in zip(pred_ids, tgt_ids))
                total_target_tokens += k

    n_q = len(queries)
    mean_log_prob = log_prob_sum / max(total_target_tokens, 1)
    return {
        "model_name": model.cfg.model_name,
        "exact_match_pct": 100.0 * exact_matches / max(n_q, 1),
        "token_recall_pct": 100.0 * token_matches / max(total_target_tokens, 1),
        "mean_target_log_prob": mean_log_prob,
        "target_ppl": math.exp(min(-mean_log_prob, 20.0)),
        "num_queries": n_q,
        "l3_total_mb": budget.l3_total_mb,
        "tier1_dram_mb": budget.tier1_dram_mb,
        "tier2_pkm_read_kib": budget.tier2_pkm_read_kib,
    }


def format_table(results: list[dict[str, Any]]) -> str:
    header = (
        f"{'Model':<26} | {'L3 (MiB)':>8} | {'T1 DRAM':>8} | {'T2 PKM':>9} "
        f"| {'EM Acc %':>8} | {'Tok Acc %':>9} | {'Target LogP':>11} | {'Tgt PPL':>8}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for r in results:
        lines.append(
            f"{r['model_name']:<26} | {r['l3_total_mb']:8.3f} | {r['tier1_dram_mb']:8.3f} | "
            f"{r['tier2_pkm_read_kib']:6.1f}KiB | {r['exact_match_pct']:7.2f}% | "
            f"{r['token_recall_pct']:8.2f}% | {r['mean_target_log_prob']:11.4f} | {r['target_ppl']:8.2f}"
        )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate Fact-KB held-out recall across MiniCore models.")
    p.add_argument("--queries-jsonl", type=Path, required=True, help="Path to queries.jsonl.")
    p.add_argument("--configs", type=Path, nargs="+", required=True, help="YAML config paths.")
    p.add_argument("--checkpoints", type=Path, nargs="*", default=None, help="Matching checkpoint paths.")
    p.add_argument("--max-queries", type=int, default=None, help="Limit number of evaluated queries.")
    p.add_argument("--batch-size", type=int, default=32, help="Batch size per query-length bucket.")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "xpu", "cpu"])
    p.add_argument("--out-json", type=Path, default=None, help="Optional JSON output file.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    device = detect_device(args.device)
    queries = load_queries(args.queries_jsonl, max_queries=args.max_queries)

    if args.checkpoints:
        if len(args.checkpoints) != len(args.configs):
            raise ValueError("--checkpoints count must match --configs count.")
        ckpts: list[Path | None] = list(args.checkpoints)
    else:
        ckpts = [None] * len(args.configs)

    results: list[dict[str, Any]] = []
    for cfg_path, ckpt_path in zip(args.configs, ckpts):
        print(f"[eval_fact_kb] Evaluating {cfg_path} (ckpt={ckpt_path or 'untrained'}) on {len(queries)} queries...")
        model = load_model(cfg_path, ckpt_path, device)
        res = evaluate_fact_kb(model, queries, device, batch_size=args.batch_size)
        results.append(res)

    print("\n" + format_table(results) + "\n")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"[eval_fact_kb] Saved results to {args.out_json}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
