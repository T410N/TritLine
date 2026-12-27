#!/usr/bin/env python3
"""Prepare memory-mapped uint16 token datasets (.bin) for MiniCore-v0.1.

Supports:
- Online streaming tokenization of TinyStories / FineWeb-Edu via `datasets` + `tiktoken` (gpt2).
- Offline `--synthetic` mode producing structured, learnable token streams with zero network dependency.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def _try_get_gpt2_encoding():
    """Load tiktoken gpt2 encoding if available locally or online."""
    try:
        import tiktoken

        return tiktoken.get_encoding("gpt2")
    except Exception:
        return None


def _generate_synthetic_tokens(
    total_tokens: int,
    seed: int,
    vocab_size: int = 50257,
    use_tiktoken: bool = False,
) -> tuple[np.ndarray, dict]:
    """Generate a structured, learnable synthetic uint16 token stream.

    Combines repeating grammatical motif templates, copy/passkey spans, and
    controlled lexical variation so a short 20-step QAT smoke test produces
    meaningful cross-entropy reduction and healthy router utilization.
    """
    rng = np.random.default_rng(seed)

    if use_tiktoken:
        enc = _try_get_gpt2_encoding()
        if enc is not None:
            eot = enc.eot_token
            names = ["Alice", "Bob", "Carol", "David", "Eva", "Frank", "Grace", "Henry"]
            places = ["forest", "river", "mountain", "valley", "garden", "harbor", "library", "workshop"]
            objects = ["lantern", "compass", "notebook", "clock", "violin", "telescope", "key", "map"]
            verbs = ["found", "repaired", "carried", "studied", "shared", "guarded", "built", "sketched"]

            tokens: list[int] = []
            while len(tokens) < total_tokens:
                name = names[int(rng.integers(0, len(names)))]
                place = places[int(rng.integers(0, len(places)))]
                obj = objects[int(rng.integers(0, len(objects)))]
                verb = verbs[int(rng.integers(0, len(verbs)))]
                passkey = int(rng.integers(1000, 9999))
                text = (
                    f"Once upon a time, {name} walked to the {place} and {verb} a bright {obj}. "
                    f"The secret passkey was {passkey}. Later {name} recalled the passkey {passkey} "
                    f"and placed the {obj} safely beside the {place}."
                )
                tokens.extend(enc.encode_ordinary(text))
                tokens.append(eot)
            arr = np.asarray(tokens[:total_tokens], dtype=np.uint16)
            return arr, {
                "tokenizer": "tiktoken:gpt2",
                "eos_token_id": int(eot),
                "source": "synthetic_tiktoken",
                "vocab_size": vocab_size,
            }

    # 100% offline deterministic structured token generator (valid GPT-2 token ID range)
    eos_id = 50256
    # Build 64 reusable phrase motifs (length 8..16) plus 128 varied content tokens
    motif_pool: list[np.ndarray] = []
    for m_idx in range(64):
        motif_len = int(rng.integers(8, 17))
        base = 200 + (m_idx * 37) % 4000
        motif = (base + np.arange(motif_len, dtype=np.int64) * 3) % (vocab_size - 10) + 5
        motif_pool.append(motif.astype(np.uint16))

    chunks: list[np.ndarray] = []
    produced = 0
    while produced < total_tokens:
        # Compose a synthetic document of 6..12 motifs with embedded passkey repetition
        key_tokens = rng.integers(100, 199, size=4, dtype=np.uint16)
        doc_parts: list[np.ndarray] = [np.array([10, 11], dtype=np.uint16), key_tokens]
        n_motifs = int(rng.integers(6, 13))
        for _ in range(n_motifs):
            m = motif_pool[int(rng.integers(0, len(motif_pool)))].copy()
            # Small local lexical substitution so distribution isn't trivial
            if len(m) > 4:
                m[int(rng.integers(0, len(m)))] = np.uint16(rng.integers(5000, 5256))
            doc_parts.append(m)
        # Repeat passkey at end of document (encourages associative recall)
        doc_parts.append(np.array([12, 13], dtype=np.uint16))
        doc_parts.append(key_tokens)
        doc_parts.append(np.array([eos_id], dtype=np.uint16))
        doc = np.concatenate(doc_parts)
        chunks.append(doc)
        produced += len(doc)

    arr = np.concatenate(chunks)[:total_tokens].astype(np.uint16)
    return arr, {
        "tokenizer": "synthetic_offline_gpt2_ids",
        "eos_token_id": eos_id,
        "source": "synthetic_offline",
        "vocab_size": vocab_size,
    }


def _stream_hf_dataset(
    dataset_name: str,
    subset: str | None,
    split: str,
    text_column: str,
    max_tokens: int,
) -> tuple[np.ndarray, dict]:
    """Stream documents from HuggingFace datasets and tokenize with tiktoken (gpt2)."""
    import tiktoken
    from datasets import load_dataset

    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token

    ds_kwargs = {"split": split, "streaming": True}
    ds = load_dataset(dataset_name, subset, **ds_kwargs) if subset else load_dataset(dataset_name, **ds_kwargs)

    buf = np.empty(max_tokens, dtype=np.uint16)
    cursor = 0
    docs = 0

    for row in ds:
        text = row.get(text_column, "")
        if not text:
            continue
        ids = enc.encode_ordinary(text)
        ids.append(eot)
        take = min(len(ids), max_tokens - cursor)
        buf[cursor : cursor + take] = np.asarray(ids[:take], dtype=np.uint16)
        cursor += take
        docs += 1
        if cursor >= max_tokens:
            break

    return buf[:cursor], {
        "tokenizer": "tiktoken:gpt2",
        "eos_token_id": int(eot),
        "source": f"hf:{dataset_name}" + (f"/{subset}" if subset else ""),
        "documents_processed": docs,
        "vocab_size": enc.n_vocab,
    }


def _write_memmap(path: Path, data: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mm = np.memmap(path, dtype=np.uint16, mode="w+", shape=(len(data),))
    mm[:] = data
    mm.flush()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare uint16 memmap datasets for MiniCore-v0.1.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/synthetic"), help="Output directory")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate offline structured synthetic dataset (no network required).",
    )
    parser.add_argument(
        "--synthetic-tiktoken",
        action="store_true",
        help="If set with --synthetic, attempt tiktoken gpt2 encoding of synthetic stories.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="tinystories",
        help="Dataset preset ('tinystories', 'fineweb-edu') or HuggingFace repo ID.",
    )
    parser.add_argument("--subset", type=str, default=None, help="Optional HF dataset config/subset.")
    parser.add_argument("--split", type=str, default="train", help="HF dataset split.")
    parser.add_argument("--text-column", type=str, default="text", help="Text column name.")
    parser.add_argument("--num-tokens", type=int, default=200_000, help="Total tokens to write.")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation split fraction.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for synthetic mode.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not (0.0 < args.val_ratio < 0.5):
        raise ValueError(f"val_ratio must be in (0, 0.5), got {args.val_ratio}")

    if args.synthetic:
        tokens, meta = _generate_synthetic_tokens(
            total_tokens=args.num_tokens,
            seed=args.seed,
            use_tiktoken=args.synthetic_tiktoken,
        )
    else:
        preset_map = {
            "tinystories": ("roneneldan/TinyStories", None, "text"),
            "fineweb-edu": ("HuggingFaceFW/fineweb-edu", "sample-10BT", "text"),
        }
        if args.dataset.lower() in preset_map:
            ds_name, default_subset, default_col = preset_map[args.dataset.lower()]
            subset = args.subset if args.subset is not None else default_subset
            text_col = args.text_column or default_col
        else:
            ds_name, subset, text_col = args.dataset, args.subset, args.text_column

        tokens, meta = _stream_hf_dataset(
            dataset_name=ds_name,
            subset=subset,
            split=args.split,
            text_column=text_col,
            max_tokens=args.num_tokens,
        )

    n_total = len(tokens)
    n_val = max(2048, int(n_total * args.val_ratio))
    n_train = n_total - n_val
    if n_train <= 2048:
        raise ValueError(f"Not enough tokens ({n_total}) for train/val split.")

    train_tokens = tokens[:n_train]
    val_tokens = tokens[n_train:]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.out_dir / "train.bin"
    val_path = args.out_dir / "val.bin"
    _write_memmap(train_path, train_tokens)
    _write_memmap(val_path, val_tokens)

    meta.update(
        {
            "dtype": "uint16",
            "total_tokens": int(n_total),
            "train_tokens": int(n_train),
            "val_tokens": int(n_val),
            "train_file": str(train_path.name),
            "val_file": str(val_path.name),
        }
    )
    meta_path = args.out_dir / "meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"[prepare_data] Wrote {train_path} ({n_train:,} tokens) and {val_path} ({n_val:,} tokens)")
    print(f"[prepare_data] Metadata saved to {meta_path} (source={meta['source']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
