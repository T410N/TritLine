#!/usr/bin/env python3
"""Deterministic 48K (49,152, 64B-aligned) Lossless BBPE Vocab Pruner + Hot-4K Re-indexer.

Preserves BPE merge closure and 256 byte-level fallback symbols so ANY UTF-8 input
round-trips with 100% lossless accuracy (0 <UNK>), while prioritizing:
1. All special tokens + 256 byte-level fallback tokens
2. C/Verilog operators, punctuation, digits, and multi-space/tab indentation
3. English general + curated GRE / Latin-Greek academic vocabulary whitelist
4. Korean Hangul core syllables/morphemes & highest-frequency BPE backbone tokens

Outputs:
- `pruned_tokenizer.json`: Loadable HuggingFace `tokenizers.Tokenizer` with 49,152 IDs
- `vocab_map.json`: Exact `old_to_new` / `new_to_old` mapping + Hot-4K (`[0..4095]`) metadata
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

# Reuse benchmark passages & byte-level bijection from analyze_tokenizers.py
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from analyze_tokenizers import (
    BENCHMARK_DOMAINS,
    BYTE_TO_UNI,
    UNI_TO_BYTE,
    build_offline_mock_tokenizer,
    download_tokenizer_json,
    load_hf_tokenizer,
    measure_hf_tokenizer,
)

# Curated GRE / Transfer English academic roots, stems, and rare words
GRE_WHITELIST_STEMS = {
    "perspic", "obfusc", "recalcitr", "equanim", "albeit", "notwithstanding",
    "ubiquit", "ephemer", "enervat", "sycoph", "fastidi", "pernici", "amalgam",
    "corrobor", "magnanim", "parsimon", "iconoclast", "taciturn", "esoter", "mendac",
    "pragmat", "ambival", "anachron", "antipath", "apathy", "arbitrar", "assidu",
    "audaci", "auspici", "caprici", "caustic", "chican", "circumspect", "cogent",
    "commensur", "compend", "complac", "concili", "conflate", "conundr", "convol",
    "credul", "culpab", "dearth", "decorum", "deferen", "delineat", "demagog",
    "denigrat", "deride", "desiccat", "desultor", "diatribe", "dichotom", "diffid",
    "dilator", "disparat", "dissembl", "dogmat", "ebullien", "eclectic", "efficac",
    "egregi", "elegy", "elicit", "emulat", "encomium", "endemic", "engender",
    "enigmat", "equivoc", "erudit", "eulogy", "euphem", "exacerbat", "exculpat",
    "exigent", "exonerate", "extrapol", "faceti", "fallaci", "fatuous", "fervid",
    "flagrant", "foment", "forestall", "frugal", "futile", "gainsay", "garrul",
    "gregari", "guileless", "hackney", "harangue", "hegemon", "heretic", "heterogen",
    "homogen", "hyperbol", "idiosyncr", "immutable", "impair", "impassive", "impede",
    "impermeab", "imperturb", "impervi", "implacab", "implicit", "implode", "inadvert",
    "inchoate", "incongru", "inconseq", "incorpor", "indetermin", "indigen", "indigent",
    "indolent", "ineffab", "inert", "ingenuous", "inherent", "innocuous", "insensible",
    "insinuate", "insipid", "insularity", "intractab", "intransig", "inundate", "inured",
    "invective", "irascib", "irresolute", "itinerant", "laconic", "lassitude", "latent",
    "laud", "letharg", "levee", "levity", "log", "loquaci", "lucid", "luminous",
    "malinger", "malleab", "maverick", "metamorph", "meticul", "misanthr", "mitigate",
    "mollify", "morose", "mundane", "negate", "neophyte", "obdurate", "obsequi",
    "obviate", "occlude", "officious", "onerous", "opprobri", "oscillat", "ostentat",
    "paragon", "partisan", "patholog", "paucity", "pedantic", "pellucid", "penchant",
    "penury", "perennial", "perfidi", "perfunct", "permeable", "pervasive", "phlegmat",
    "piety", "placate", "plasticit", "platitude", "plethora", "plummet", "porous",
    "preamble", "precari", "precipit", "precursor", "presumpt", "prevaric", "pristine",
    "probity", "problem", "prodigal", "profound", "prohib", "prolifer", "propens",
    "propitiat", "propriet", "proscrib", "pungent", "qualified", "quibble", "quiesc",
    "rarefied", "recant", "recluse", "recondite", "refract", "refute", "relegate",
    "reproach", "reprobate", "repudiat", "rescind", "resolut", "reticent", "reverent",
    "sage", "salubri", "sanction", "satiate", "saturate", "savor", "secrete", "shard",
    "skeptic", "solicit", "soporif", "specious", "spectrum", "sporadic", "stigma",
    "stint", "stipulat", "stolid", "striated", "strut", "subpoena", "subside",
    "substanti", "supersede", "suppos", "tangenti", "tenuous", "tirade", "torpor",
    "tortuous", "tractable", "transgress", "truculent", "vacillat", "venerate",
    "veracious", "verbose", "viable", "viscous", "vituper", "volatile", "warranted",
    "wary", "welter", "whimsical", "zealot",
    # High-utility Latin/Greek prefixes & academic suffixes
    "circum", "contra", "counter", "extra", "hyper", "hypo", "infra", "inter", "intra",
    "macro", "micro", "multi", "omni", "ortho", "para", "peri", "poly", "proto",
    "pseudo", "quasi", "retro", "semi", "sub", "super", "supra", "trans", "ultra",
}

CODE_LITERALS = {
    "<=", ">=", "==", "!=", "->", "::", "<<", ">>", "&&", "||", "+=", "-=", "*=", "/=",
    "&=", "|=", "^=", "++", "--", "/*", "*/", "//", "0x", "'h", "'b", "'d", "'0", "'1",
    "@(", "always_ff", "always_comb", "posedge", "negedge", "module", "endmodule",
    "typedef", "struct", "static", "inline", "const", "volatile", "uint8_t", "uint16_t",
    "uint32_t", "uint64_t", "int8_t", "int16_t", "int32_t", "int64_t", "size_t",
    "logic", "parameter", "input", "output", "begin", "end", "if", "else", "for", "while",
    "return", "sizeof", "alignas", "reinterpret_cast", "static_cast", "#include", "#define",
}


def decode_bbpe_piece(piece: str) -> bytes | None:
    """Convert GPT-2 byte-level BPE symbol back to raw UTF-8 bytes."""
    raw = bytearray()
    for ch in piece:
        b = UNI_TO_BYTE.get(ch)
        if b is None:
            return None
        raw.append(b)
    return bytes(raw)


def classify_token_priority(
    piece: str,
    orig_id: int,
    special_pieces: set[str],
    base_byte_pieces: set[str],
    prioritize_hangul: bool = False,
) -> tuple[int, int]:
    """Return `(tier_rank, tiebreak_rank)` where SMALLER tuple = HIGHER retention priority.

    Tiers:
      0: Special tokens & 256 byte-level fallback alphabet (mandatory for 100% lossless)
      1: C/Verilog operators, punctuation, digits, multi-space/tab indentation
      2: Curated GRE / academic English stems & benchmark coverage
      3: Core Hangul Korean syllables/morphemes & clean ASCII English tokens (ordered by BPE frequency)
      4: Mixed/other valid UTF-8 tokens (ordered by original BPE rank)
      5: Rare non-Korean/non-English scripts & noisy tail tokens
    """
    if piece in special_pieces or piece in base_byte_pieces:
        return (0, orig_id)

    raw = decode_bbpe_piece(piece)
    if raw is None:
        return (4, orig_id)

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        # Partial UTF-8 byte sequence (needed as merge intermediate for multi-byte Hangul!)
        return (4, orig_id)

    stripped = text.strip()

    # Tier 1: Multi-space/tab indentation, C/Verilog operators, punctuation, digits
    if text in {"\n", "\r", "\t", "\r\n"} or re.fullmatch(r"[ \t]+", text):
        return (1, orig_id)
    if stripped in CODE_LITERALS or re.fullmatch(r"[0-9A-Fa-f_xX'\"<>=\-+:;,.()\[\]{}/*&|^~!@#%?\\]+", stripped):
        if len(stripped) <= 12:
            return (1, orig_id)

    # Tier 2: Curated GRE / academic English stems
    lower = stripped.lower()
    if lower.isascii() and lower.isalpha() and len(lower) >= 4:
        for stem in GRE_WHITELIST_STEMS:
            if lower.startswith(stem) or stem == lower:
                return (2, orig_id)

    # Tier 3 (or Tier 2 when prioritize_hangul=True for English/Chinese-heavy vocabs like Qwen3):
    # Clean Korean Hangul (AC00-D7A3, 1100-11FF, 3130-318F) or clean ASCII English/code words
    has_hangul = any(("\uac00" <= c <= "\ud7a3") or ("\u3130" <= c <= "\u318f") for c in text)
    if has_hangul:
        # Only pure Hangul + optional leading space/punctuation
        only_ko_ascii = all(
            ("\uac00" <= c <= "\ud7a3") or ("\u3130" <= c <= "\u318f") or (ord(c) < 128)
            for c in text
        )
        if only_ko_ascii:
            return (2 if prioritize_hangul else 3, orig_id)

    if text.isascii():
        return (3, orig_id)

    # Tier 5: Non-Korean non-ASCII scripts (CJK ideographs, Cyrillic, Arabic, etc.) pruned first
    return (5, orig_id)


def prune_bbpe_tokenizer(
    src_tok_json: Path,
    out_dir: Path,
    target_vocab: int = 49152,
    hot_vocab_size: int = 4096,
    prioritize_hangul: bool = False,
) -> dict[str, Any]:
    """Prune a BBPE HuggingFace `tokenizer.json` to `target_vocab` with 100% merge closure."""
    with open(src_tok_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    model_obj = data.get("model", {})
    if model_obj.get("type") not in {"BPE", None} or "vocab" not in model_obj:
        raise ValueError(f"Expected BBPE tokenizer.json with model.vocab, got {model_obj.get('type')}")

    orig_vocab: dict[str, int] = model_obj["vocab"]
    raw_merges: list[Any] = model_obj.get("merges", [])
    added_tokens: list[dict[str, Any]] = data.get("added_tokens", [])

    orig_vocab_size = max(
        len(orig_vocab),
        max((int(t["id"]) + 1 for t in added_tokens), default=0),
    )

    # Normalize merges to (a, b) tuples (HF tokenizers >=0.20 may store pairs as [a, b] or "a b")
    merges_pairs: list[tuple[str, str]] = []
    merges_as_lists = bool(raw_merges and isinstance(raw_merges[0], list))
    parent_map: dict[str, tuple[str, str]] = {}
    merge_rank: dict[str, int] = {}

    for rank, m in enumerate(raw_merges):
        if isinstance(m, list):
            a, b = str(m[0]), str(m[1])
        else:
            parts = str(m).split(" ")
            if len(parts) != 2:
                continue
            a, b = parts[0], parts[1]
        ab = a + b
        merges_pairs.append((a, b))
        if ab not in parent_map:
            parent_map[ab] = (a, b)
            merge_rank[ab] = rank

    # Identify mandatory special tokens & 256 base byte tokens
    special_pieces: set[str] = {t["content"] for t in added_tokens}
    base_byte_pieces: set[str] = {BYTE_TO_UNI[b] for b in range(256) if BYTE_TO_UNI[b] in orig_vocab}

    # Build unified catalog of all original tokens (piece -> orig_id)
    piece_to_orig_id: dict[str, int] = dict(orig_vocab)
    for t in added_tokens:
        piece_to_orig_id[t["content"]] = int(t["id"])

    # Score every token for retention priority
    scored: list[tuple[tuple[int, int], str, int]] = []
    for piece, oid in piece_to_orig_id.items():
        prio = classify_token_priority(
            piece, oid, special_pieces, base_byte_pieces, prioritize_hangul=prioritize_hangul
        )
        scored.append((prio, piece, oid))
    scored.sort(key=lambda item: item[0])

    effective_target = min(target_vocab, len(piece_to_orig_id))

    # Dependency-closed selection: whenever keeping `ab`, recursively include merge parents (a, b)
    retained_set: set[str] = set()
    tier_counts: dict[int, int] = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0}

    def collect_deps(piece: str, needed: list[str], visiting: set[str]) -> bool:
        if piece in retained_set or piece in visiting:
            return True
        if piece not in piece_to_orig_id:
            return False
        visiting.add(piece)
        if piece in parent_map and piece not in special_pieces and piece not in base_byte_pieces:
            a, b = parent_map[piece]
            if not collect_deps(a, needed, visiting):
                return False
            if not collect_deps(b, needed, visiting):
                return False
        needed.append(piece)
        return True

    # Pass 1: Add all Tier 0 mandatory tokens first (specials + 256 byte alphabet)
    for prio, piece, _ in scored:
        if prio[0] != 0:
            break
        if piece not in retained_set:
            retained_set.add(piece)
            tier_counts[0] += 1

    # Pass 2: Add prioritized tokens with exact BPE merge-parent closure up to effective_target
    for prio, piece, _ in scored:
        if len(retained_set) >= effective_target:
            break
        if piece in retained_set:
            continue
        needed: list[str] = []
        if not collect_deps(piece, needed, set()):
            continue
        if len(retained_set) + len(needed) <= effective_target:
            for dep in needed:
                if dep not in retained_set:
                    retained_set.add(dep)
                    dep_tier = classify_token_priority(
                        dep,
                        piece_to_orig_id[dep],
                        special_pieces,
                        base_byte_pieces,
                        prioritize_hangul=prioritize_hangul,
                    )[0]
                    tier_counts[dep_tier] = tier_counts.get(dep_tier, 0) + 1

    # Filter merges strictly to pairs where a, b, and a+b are ALL retained (keeps exact merge order!)
    kept_merges_raw: list[Any] = []
    for a, b in merges_pairs:
        if a in retained_set and b in retained_set and (a + b) in retained_set:
            kept_merges_raw.append([a, b] if merges_as_lists else f"{a} {b}")

    # Re-index retained tokens so [0 .. hot_vocab_size-1] are optimal Hot lm_head candidates:
    # Priority for Hot-4K: (1) special tokens + byte alphabet, (2) lowest BPE merge rank (= highest corpus freq)
    def hot_sort_key(piece: str) -> tuple[int, int]:
        oid = piece_to_orig_id[piece]
        if piece in special_pieces:
            return (0, oid)
        if piece in base_byte_pieces:
            return (1, oid)
        # BPE merge rank is strictly ordered by pretraining corpus frequency!
        if piece in merge_rank:
            return (2, merge_rank[piece])
        return (3, oid)

    ordered_retained = sorted(retained_set, key=hot_sort_key)
    assert len(ordered_retained) == effective_target

    new_piece_to_id: dict[str, int] = {p: idx for idx, p in enumerate(ordered_retained)}
    old_to_new: dict[str, int] = {}
    new_to_old: list[int] = []
    for new_id, piece in enumerate(ordered_retained):
        oid = piece_to_orig_id[piece]
        old_to_new[str(oid)] = new_id
        new_to_old.append(oid)

    # Rebuild pruned tokenizer.json cleanly.
    # Register every retained token (including added_tokens) inside model.vocab so Rust
    # HuggingFace `tokenizers` honors exact re-indexed IDs (e.g. Hot-4K pinned controls)
    # instead of silently appending added_tokens past len(model.vocab).
    pruned_data = json.loads(json.dumps(data))
    pruned_vocab: dict[str, int] = dict(new_piece_to_id)

    pruned_added: list[dict[str, Any]] = []
    for t in added_tokens:
        c = t["content"]
        if c in new_piece_to_id:
            t_copy = dict(t)
            t_copy["id"] = new_piece_to_id[c]
            pruned_added.append(t_copy)
            pruned_vocab[c] = new_piece_to_id[c]
    pruned_added.sort(key=lambda item: int(item["id"]))

    pruned_data["model"]["vocab"] = pruned_vocab
    pruned_data["model"]["merges"] = kept_merges_raw
    pruned_data["added_tokens"] = pruned_added

    out_dir.mkdir(parents=True, exist_ok=True)
    pruned_tok_path = out_dir / "pruned_tokenizer.json"
    with open(pruned_tok_path, "w", encoding="utf-8") as f:
        json.dump(pruned_data, f, ensure_ascii=False)

    # Verify 100% lossless round-trip on all 3 domains + edge-case unicode/emoji strings!
    pruned_tok = load_hf_tokenizer(pruned_tok_path)
    before_stats = measure_hf_tokenizer("original", src_tok_json)
    after_stats = measure_hf_tokenizer("pruned_48k", pruned_tok_path)

    extra_tests = {
        **BENCHMARK_DOMAINS,
        "edge_unicode_math": "∑_{i=0}^{N-1} α_i · x_i ≈ 3.14159 — 日本語テスト & 🚀🔥 CPU-Native 1.58-bit!",
    }

    roundtrip_results: dict[str, Any] = {}
    all_lossless = True
    total_tokens_all = 0
    total_hot_hits = 0

    for d_name, text in extra_tests.items():
        enc = pruned_tok.encode(text, add_special_tokens=False)
        decoded = pruned_tok.decode(enc.ids, skip_special_tokens=False)
        ok = decoded == text
        all_lossless = all_lossless and ok
        hot_hits = sum(1 for tid in enc.ids if tid < hot_vocab_size)
        if d_name in BENCHMARK_DOMAINS:
            total_tokens_all += len(enc.ids)
            total_hot_hits += hot_hits
        roundtrip_results[d_name] = {
            "lossless": ok,
            "tokens": len(enc.ids),
            "hot_4k_hit_rate_pct": 100.0 * hot_hits / max(len(enc.ids), 1),
        }

    vocab_map = {
        "source_tokenizer": str(src_tok_json),
        "orig_vocab_size": orig_vocab_size,
        "target_vocab_size": effective_target,
        "hot_vocab_size": min(hot_vocab_size, effective_target),
        "kept_merges": len(kept_merges_raw),
        "orig_merges": len(merges_pairs),
        "tier_counts": tier_counts,
        "all_lossless_roundtrip": all_lossless,
        "overall_hot_4k_hit_rate_pct": 100.0 * total_hot_hits / max(total_tokens_all, 1),
        "roundtrip_results": roundtrip_results,
        "before_fertility": before_stats["domains"],
        "after_fertility": after_stats["domains"],
        "new_to_old": new_to_old,
        "old_to_new": old_to_new,
    }
    vocab_map_path = out_dir / "vocab_map.json"
    with open(vocab_map_path, "w", encoding="utf-8") as f:
        json.dump(vocab_map, f, indent=2, ensure_ascii=False)

    if not all_lossless:
        raise RuntimeError(f"Lossless round-trip verification FAILED: {roundtrip_results}")

    return {
        "pruned_tokenizer_path": str(pruned_tok_path),
        "vocab_map_path": str(vocab_map_path),
        "orig_vocab_size": orig_vocab_size,
        "target_vocab_size": effective_target,
        "hot_vocab_size": min(hot_vocab_size, effective_target),
        "kept_merges": len(kept_merges_raw),
        "orig_merges": len(merges_pairs),
        "tier_counts": tier_counts,
        "all_lossless_roundtrip": all_lossless,
        "overall_hot_4k_hit_rate_pct": vocab_map["overall_hot_4k_hit_rate_pct"],
        "roundtrip_results": roundtrip_results,
        "before_fertility": before_stats["domains"],
        "after_fertility": after_stats["domains"],
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prune BBPE tokenizer to 49,152 (48K) lossless + Hot-4K.")
    p.add_argument(
        "--model",
        type=str,
        default="LGAI-EXAONE/EXAONE-4.0-1.2B",
        help="HF repo ID or local path to tokenizer.json.",
    )
    p.add_argument("--cache-dir", type=Path, default=Path("data/tokenizers"))
    p.add_argument("--out-dir", type=Path, default=Path("runs/v03_prep/pruned_48k"))
    p.add_argument("--target-vocab", type=int, default=49152)
    p.add_argument("--hot-vocab-size", type=int, default=4096)
    p.add_argument(
        "--prioritize-hangul",
        action="store_true",
        help="Promote pure Korean Hangul tokens to Tier 2 (essential for English/Chinese-heavy vocabs like Qwen3).",
    )
    p.add_argument("--offline-mock", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    src_path: Path | None = None
    if args.offline_mock:
        src_path = build_offline_mock_tokenizer(args.cache_dir / "offline_mock" / "tokenizer.json")
    else:
        cand = Path(args.model)
        if cand.exists() and cand.is_file():
            src_path = cand
        else:
            src_path = download_tokenizer_json(args.model, args.cache_dir)
        if src_path is None:
            print("[prune_vocab] Network/HF unavailable; falling back to --offline-mock BBPE tokenizer.")
            src_path = build_offline_mock_tokenizer(args.cache_dir / "offline_mock" / "tokenizer.json")

    res = prune_bbpe_tokenizer(
        src_tok_json=src_path,
        out_dir=args.out_dir,
        target_vocab=args.target_vocab,
        hot_vocab_size=args.hot_vocab_size,
        prioritize_hangul=args.prioritize_hangul,
    )
    print(
        f"[prune_vocab] Pruned {res['orig_vocab_size']:,} -> {res['target_vocab_size']:,} "
        f"(merges: {res['orig_merges']:,} -> {res['kept_merges']:,}, hot={res['hot_vocab_size']:,})"
    )
    print(f"[prune_vocab] Tier counts: {res['tier_counts']}")
    print(f"[prune_vocab] 100% Lossless Round-Trip: {res['all_lossless_roundtrip']}")
    for d_name, dr in res["roundtrip_results"].items():
        bf = res["before_fertility"].get(d_name)
        af = res["after_fertility"].get(d_name)
        if bf and af:
            print(
                f"  - {d_name:<20} | lossless={dr['lossless']} | "
                f"toks: {bf['tokens']:>3} -> {af['tokens']:>3} "
                f"(tok/c {bf['tokens_per_char']:.3f} -> {af['tokens_per_char']:.3f}) | "
                f"Hot-4K hit={dr['hot_4k_hit_rate_pct']:5.1f}%"
            )
        else:
            print(f"  - {d_name:<20} | lossless={dr['lossless']} | toks={dr['tokens']}")
    print(f"[prune_vocab] Saved to {res['pruned_tokenizer_path']} & {res['vocab_map_path']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
