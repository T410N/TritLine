#!/usr/bin/env python3
"""Generate synthetic Entity-Attribute-Value Fact Knowledge Bank benchmark datasets.

Produces:
- `train.bin` / `val.bin`: uint16 memmap token streams mixing paraphrased synthetic
  hardware/chip spec facts with grammatical background filler text.
- `queries.jsonl`: held-out entity-attribute query prompts + multi-token targets
  for evaluating factual recall (`scripts/eval_fact_kb.py`).
- `facts.json` & `meta.json`: full deterministic catalog and split metadata.

Works 100% offline with deterministic GPT-2-range token IDs by default (or via
`tiktoken` `gpt2` when `--use-tiktoken` is specified and available).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


CODENAME_ROOTS = [
    "Kestrel", "Falcon", "Osprey", "Merlin", "Harrier", "Condor", "Vesper", "Orion",
    "Lyra", "Vega", "Cygnus", "Draco", "Altair", "Sirius", "Rigel", "Polaris",
    "Beryl", "Quartz", "Cobalt", "Nickel", "Iridium", "Zircon", "Topaz", "Onyx",
    "Zephyr", "Boreal", "Mistral", "Sirocco", "Monsoon", "Solstice", "Equinox", "Zenith",
]


def _try_get_gpt2_encoding():
    try:
        import tiktoken

        return tiktoken.get_encoding("gpt2")
    except Exception:
        return None


def _build_facts(num_facts: int, rng: np.random.Generator) -> list[dict[str, Any]]:
    """Deterministically generate `num_facts` synthetic chip/module spec records."""
    facts: list[dict[str, Any]] = []
    for idx in range(num_facts):
        clock_mhz = int(rng.integers(80, 480)) * 5  # 400..2395 MHz
        cache_mb = int(rng.choice([4, 6, 8, 12, 16, 18, 24, 32, 36, 48, 64, 96]))
        root_idx = int(rng.integers(0, len(CODENAME_ROOTS)))
        rev_num = int(rng.integers(1, 17))
        codename = f"{CODENAME_ROOTS[root_idx]}-{rev_num}"

        facts.append(
            {
                "fact_id": idx,
                "entity": f"SPEC_ID_{idx:04d}",
                "clock_mhz": clock_mhz,
                "clock_str": f"{clock_mhz}MHz",
                "cache_mb": cache_mb,
                "cache_str": f"{cache_mb}MB",
                "codename_root_idx": root_idx,
                "codename_rev": rev_num,
                "codename": codename,
            }
        )
    return facts


def _generate_offline_corpus(
    facts: list[dict[str, Any]],
    num_tokens: int,
    val_ratio: float,
    num_queries: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    """Deterministic offline token-ID encoding (strictly inside GPT-2 uint16 vocab)."""
    EOS = 50256
    # Reserved grammatical & template control tokens (10..99)
    T0_HEAD, T0_SEP, T0_EQ = 10, 11, 12
    T1_HEAD, T1_MID1, T1_MID2 = 20, 21, 22
    T2_HEAD, T2_MID = 30, 31
    Q_START, Q_OF, Q_ANS = 40, 41, 42

    ATTR_CLOCK = 50
    ATTR_CACHE = 51
    ATTR_CODENAME = 52
    UNIT_MHZ = 55
    UNIT_MB = 56

    def entity_tokens(fact_id: int) -> list[int]:
        # Distinct 2-token entity code: [100 + hi, 200 + lo] (supports up to 10,000+ entities)
        hi = fact_id // 100
        lo = fact_id % 100
        return [60, 100 + (hi % 100), 200 + lo]

    def value_tokens(fact: dict[str, Any], attr: str) -> list[int]:
        if attr == "clock":
            return [300 + (fact["clock_mhz"] // 5) % 400, UNIT_MHZ]
        if attr == "cache":
            return [800 + fact["cache_mb"], UNIT_MB]
        if attr == "codename":
            return [1000 + fact["codename_root_idx"], 1100 + fact["codename_rev"]]
        raise ValueError(attr)

    def attr_token(attr: str) -> int:
        return {"clock": ATTR_CLOCK, "cache": ATTR_CACHE, "codename": ATTR_CODENAME}[attr]

    # Build 48 reusable grammatical background motifs (4000..4999) to exercise Tier 0 Shared Spine
    filler_motifs: list[list[int]] = []
    for m in range(48):
        mlen = int(rng.integers(10, 18))
        base = 4000 + m * 20
        filler_motifs.append([base + (j % 16) for j in range(mlen)])

    def render_fact_template(fact: dict[str, Any], attr: str, tpl: int) -> list[int]:
        ent = entity_tokens(fact["fact_id"])
        val = value_tokens(fact, attr)
        at = attr_token(attr)
        if tpl == 0:
            # Spec sheet: SPEC_ID_xxxx | clock=... | cache=... | codename=...
            return (
                [T0_HEAD]
                + ent
                + [T0_SEP, ATTR_CLOCK, T0_EQ] + value_tokens(fact, "clock")
                + [T0_SEP, ATTR_CACHE, T0_EQ] + value_tokens(fact, "cache")
                + [T0_SEP, ATTR_CODENAME, T0_EQ] + value_tokens(fact, "codename")
                + [EOS]
            )
        if tpl == 1:
            # Narrative phrasing
            return [T1_HEAD] + ent + [T1_MID1, at, T1_MID2] + val + [EOS]
        if tpl == 2:
            # Reverse phrasing
            return [T2_HEAD, at, T2_MID] + ent + [T0_EQ] + val + [EOS]
        # Q&A phrasing (teaches exact query-answer syntax)
        return [Q_START, at, Q_OF] + ent + [Q_ANS] + val + [EOS]

    # Build held-out queries across entities & attributes (prioritizing codename + clock + cache)
    attrs = ["codename", "clock", "cache"]
    queries: list[dict[str, Any]] = []
    q_indices = rng.choice(len(facts), size=min(num_queries, len(facts)), replace=False)
    for qi, fid in enumerate(q_indices.tolist()):
        fact = facts[fid]
        attr = attrs[qi % len(attrs)]
        prompt_ids = [Q_START, attr_token(attr), Q_OF] + entity_tokens(fid) + [Q_ANS]
        target_ids = value_tokens(fact, attr)
        target_text = {
            "codename": fact["codename"],
            "clock": fact["clock_str"],
            "cache": fact["cache_str"],
        }[attr]
        queries.append(
            {
                "query_id": qi,
                "fact_id": fid,
                "entity": fact["entity"],
                "attribute": attr,
                "prompt_ids": prompt_ids,
                "target_ids": target_ids,
                "prompt_text": f"What is the {attr} of {fact['entity']}? Answer:",
                "target_text": target_text,
            }
        )

    # Stream mixed training corpus: paraphrased facts + grammatical filler
    def sample_stream(target_len: int, stream_rng: np.random.Generator) -> np.ndarray:
        buf: list[int] = []
        while len(buf) < target_len:
            # Mix ~65% fact records (all 4 paraphrased templates) and ~35% background grammar
            if stream_rng.random() < 0.65:
                fact = facts[int(stream_rng.integers(0, len(facts)))]
                attr = attrs[int(stream_rng.integers(0, len(attrs)))]
                tpl = int(stream_rng.integers(0, 4))
                buf.extend(render_fact_template(fact, attr, tpl))
            else:
                motif = list(filler_motifs[int(stream_rng.integers(0, len(filler_motifs)))])
                if len(motif) > 4:
                    motif[int(stream_rng.integers(0, len(motif)))] = int(stream_rng.integers(6000, 6200))
                buf.extend(motif)
                buf.append(EOS)
        return np.asarray(buf[:target_len], dtype=np.uint16)

    n_val = max(4096, int(num_tokens * val_ratio))
    n_train = num_tokens - n_val
    train_arr = sample_stream(n_train, np.random.default_rng(int(rng.integers(0, 1_000_000))))
    val_arr = sample_stream(n_val, np.random.default_rng(int(rng.integers(0, 1_000_000))))
    meta = {
        "tokenizer": "fact_kb_offline_gpt2_ids",
        "eos_token_id": EOS,
        "vocab_size": 50257,
    }
    return train_arr, val_arr, queries, meta


def _generate_tiktoken_corpus(
    facts: list[dict[str, Any]],
    num_tokens: int,
    val_ratio: float,
    num_queries: int,
    rng: np.random.Generator,
    enc: Any,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    """English text Fact-KB corpus tokenized with tiktoken gpt2."""
    eot = enc.eot_token
    attrs = ["codename", "clock", "cache"]
    filler_sentences = [
        "The compiler scheduled vector instructions across six high-performance cores to keep cache lines hot.",
        "During low-power idle periods the memory controller throttled frequency while preserving L3 residency.",
        "Each diagnostic pass recorded thermal margins, latency histograms, and per-tile throughput metrics.",
        "Engineers compared sequential streaming reads against sparse random lookups across main memory banks.",
    ]

    def attr_val_str(fact: dict[str, Any], attr: str) -> str:
        return {"codename": fact["codename"], "clock": fact["clock_str"], "cache": fact["cache_str"]}[attr]

    def render_text(fact: dict[str, Any], attr: str, tpl: int) -> str:
        val = attr_val_str(fact, attr)
        if tpl == 0:
            return (
                f"{fact['entity']} | clock={fact['clock_str']} | cache={fact['cache_str']} "
                f"| codename={fact['codename']}."
            )
        if tpl == 1:
            return f"Hardware module {fact['entity']} specifies a {attr} of {val} in the architecture manual."
        if tpl == 2:
            return f"Record entry: the {attr} assigned to {fact['entity']} is {val}."
        return f"What is the {attr} of {fact['entity']}? Answer: {val}"

    queries: list[dict[str, Any]] = []
    q_indices = rng.choice(len(facts), size=min(num_queries, len(facts)), replace=False)
    for qi, fid in enumerate(q_indices.tolist()):
        fact = facts[fid]
        attr = attrs[qi % len(attrs)]
        prompt_text = f"What is the {attr} of {fact['entity']}? Answer:"
        target_text = " " + attr_val_str(fact, attr)
        queries.append(
            {
                "query_id": qi,
                "fact_id": fid,
                "entity": fact["entity"],
                "attribute": attr,
                "prompt_ids": enc.encode_ordinary(prompt_text),
                "target_ids": enc.encode_ordinary(target_text),
                "prompt_text": prompt_text,
                "target_text": target_text.strip(),
            }
        )

    def sample_stream(target_len: int, stream_rng: np.random.Generator) -> np.ndarray:
        buf: list[int] = []
        while len(buf) < target_len:
            if stream_rng.random() < 0.65:
                fact = facts[int(stream_rng.integers(0, len(facts)))]
                attr = attrs[int(stream_rng.integers(0, len(attrs)))]
                tpl = int(stream_rng.integers(0, 4))
                buf.extend(enc.encode_ordinary(render_text(fact, attr, tpl)))
            else:
                sent = filler_sentences[int(stream_rng.integers(0, len(filler_sentences)))]
                buf.extend(enc.encode_ordinary(sent))
            buf.append(eot)
        return np.asarray(buf[:target_len], dtype=np.uint16)

    n_val = max(4096, int(num_tokens * val_ratio))
    n_train = num_tokens - n_val
    train_arr = sample_stream(n_train, np.random.default_rng(int(rng.integers(0, 1_000_000))))
    val_arr = sample_stream(n_val, np.random.default_rng(int(rng.integers(0, 1_000_000))))
    meta = {
        "tokenizer": "tiktoken:gpt2",
        "eos_token_id": int(eot),
        "vocab_size": int(enc.n_vocab),
    }
    return train_arr, val_arr, queries, meta


def _write_memmap(path: Path, data: np.ndarray) -> None:
    mm = np.memmap(path, dtype=np.uint16, mode="w+", shape=(len(data),))
    mm[:] = data
    mm.flush()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare synthetic Entity-Fact KB dataset for MiniCore-v0.2.")
    p.add_argument("--out-dir", type=Path, default=Path("data/fact_kb"), help="Output directory.")
    p.add_argument("--num-facts", type=int, default=300, help="Number of synthetic entity facts.")
    p.add_argument("--num-tokens", type=int, default=160_000, help="Total corpus tokens (train + val).")
    p.add_argument("--num-queries", type=int, default=100, help="Number of held-out queries in queries.jsonl.")
    p.add_argument("--val-ratio", type=float, default=0.1, help="Validation token ratio.")
    p.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    p.add_argument(
        "--use-tiktoken",
        action="store_true",
        help="Attempt tiktoken gpt2 encoding (falls back to offline deterministic IDs if unavailable).",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    facts = _build_facts(args.num_facts, rng)

    enc = _try_get_gpt2_encoding() if args.use_tiktoken else None
    if enc is not None:
        train_arr, val_arr, queries, meta = _generate_tiktoken_corpus(
            facts, args.num_tokens, args.val_ratio, args.num_queries, rng, enc
        )
    else:
        train_arr, val_arr, queries, meta = _generate_offline_corpus(
            facts, args.num_tokens, args.val_ratio, args.num_queries, rng
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.out_dir / "train.bin"
    val_path = args.out_dir / "val.bin"
    queries_path = args.out_dir / "queries.jsonl"
    facts_path = args.out_dir / "facts.json"
    meta_path = args.out_dir / "meta.json"

    _write_memmap(train_path, train_arr)
    _write_memmap(val_path, val_arr)

    with open(queries_path, "w", encoding="utf-8") as f:
        for q in queries:
            f.write(json.dumps(q) + "\n")

    with open(facts_path, "w", encoding="utf-8") as f:
        json.dump(facts, f, indent=2)

    meta.update(
        {
            "dtype": "uint16",
            "seed": args.seed,
            "num_facts": len(facts),
            "num_queries": len(queries),
            "train_tokens": int(len(train_arr)),
            "val_tokens": int(len(val_arr)),
        }
    )
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(
        f"[prepare_fact_kb] Generated {len(facts)} facts, {len(queries)} queries | "
        f"train={len(train_arr):,} tok, val={len(val_arr):,} tok -> {args.out_dir} ({meta['tokenizer']})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
