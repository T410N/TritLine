#!/usr/bin/env python3
"""Export HuggingFace BBPE `tokenizer.json` to zero-dependency C++20 flat binary `vocab.bin` (`TVOC0001`).

Also supports:
- `--fixture <path>`: Export binary parity fixture (`TFIX0001`) across 4 target domains
  (Korean tech/chat, Transfer/GRE English, C/Verilog RTL, Unicode/Emoji/Math/Special edge cases)
  using the exact Python `tokenizers` reference for 100% bit-exact C++ verification.
- `--emit-unicode-header <path>`: Emit C++20 `unicode_tables.hpp` with exact sorted Unicode
  `\\p{L}`, `\\p{N}`, and `\\s` (`White_Space`) codepoint tables for zero-dependency pre-tokenization.

Binary Layout (`TVOC0001`, little-endian):
  1. VocabHeader (64 bytes):
       magic[8]           = "TVOC0001"
       version            = 1
       vocab_size         = V
       num_merges         = M
       num_added_tokens   = A
       bos_id             = int32 (-1 if absent)
       eos_id             = int32 (-1 if absent)
       pad_id             = int32 (-1 if absent)
       unk_id             = int32 (-1 if absent)
       eot_id             = int32 (-1 if absent)
       alt_eos_id         = int32 (-1 if absent)
       flags              = uint32 (bit0=use_regex, bit1=add_prefix_space)
       pieces_blob_bytes  = uint32
       reserved[2]        = 0
  2. byte_to_token_id[256]     : uint32[256] (1024 bytes)
  3. piece_offsets[V + 1]      : uint32[V + 1]
  4. token_flags[V]            : uint8[V] (bit0=ADDED, bit1=SPECIAL), padded to 4B
  5. pieces_blob               : uint8[pieces_blob_bytes], padded to 4B
  6. merges[M]                 : (uint32 left_id, uint32 right_id, uint32 merged_id)[M] in rank order
  7. added_token_ids[A]        : uint32[A]
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import unicodedata
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from analyze_tokenizers import BENCHMARK_DOMAINS, BYTE_TO_UNI, UNI_TO_BYTE, load_hf_tokenizer

TVOC_MAGIC = b"TVOC0001"
TFIX_MAGIC = b"TFIX0001"
TVOC_VERSION = 1

TOKEN_FLAG_ADDED = 1 << 0
TOKEN_FLAG_SPECIAL = 1 << 1

VOCAB_FLAG_USE_REGEX = 1 << 0
VOCAB_FLAG_ADD_PREFIX_SPACE = 1 << 1
VOCAB_FLAG_QWEN2_REGEX = 1 << 2


def _pad4(n: int) -> int:
    return (4 - (n % 4)) % 4


def _find_token_id(piece_to_id: dict[str, int], candidates: list[str]) -> int:
    for cand in candidates:
        if cand in piece_to_id:
            return int(piece_to_id[cand])
    return -1


def export_tokenizer_bin(src_tok_json: Path, out_bin: Path) -> dict[str, Any]:
    """Convert HuggingFace BBPE `tokenizer.json` to `TVOC0001` flat binary."""
    with open(src_tok_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    model = data.get("model", {})
    if model.get("type") not in {"BPE", None} or "vocab" not in model:
        raise ValueError(f"Expected BPE model in {src_tok_json}, got {model.get('type')}")

    vocab: dict[str, int] = model["vocab"]
    raw_merges: list[Any] = model.get("merges", [])
    added_tokens: list[dict[str, Any]] = data.get("added_tokens", [])

    # Build unified id -> (piece_str, is_added, is_special)
    added_by_id: dict[int, dict[str, Any]] = {int(t["id"]): t for t in added_tokens}
    piece_to_id: dict[str, int] = dict(vocab)
    for t in added_tokens:
        piece_to_id[t["content"]] = int(t["id"])

    max_id = max(piece_to_id.values())
    vocab_size = max_id + 1

    id_to_piece: list[str | None] = [None] * vocab_size
    for piece, tid in vocab.items():
        id_to_piece[int(tid)] = piece
    for tid, t in added_by_id.items():
        id_to_piece[tid] = t["content"]

    missing_ids = [i for i, p in enumerate(id_to_piece) if p is None]
    if missing_ids:
        raise ValueError(f"Non-contiguous token IDs in {src_tok_json}: missing {missing_ids[:10]}")

    # Byte-level fallback table: all 256 raw bytes 0x00..0xFF -> token ID
    byte_to_token_id: list[int] = []
    for b in range(256):
        ch = BYTE_TO_UNI[b]
        if ch not in vocab:
            raise ValueError(f"Missing byte-level token for byte 0x{b:02x} ({ch!r}) in {src_tok_json}")
        byte_to_token_id.append(int(vocab[ch]))

    # Encode raw bytes for every token ID + flags
    piece_offsets: list[int] = [0]
    pieces_blob = bytearray()
    token_flags = bytearray(vocab_size)
    added_token_ids: list[int] = []

    for tid in range(vocab_size):
        piece = id_to_piece[tid]
        assert piece is not None
        if tid in added_by_id:
            t = added_by_id[tid]
            flag = TOKEN_FLAG_ADDED
            if t.get("special", False):
                flag |= TOKEN_FLAG_SPECIAL
            token_flags[tid] = flag
            added_token_ids.append(tid)
            raw_bytes = piece.encode("utf-8")
        else:
            # Normal ByteLevel BPE token: convert GPT-2 Unicode alphabet bijectively to raw bytes
            raw = bytearray()
            for ch in piece:
                b_val = UNI_TO_BYTE.get(ch)
                if b_val is None:
                    raise ValueError(
                        f"Non-added token id={tid} ({piece!r}) contains char {ch!r} outside GPT-2 byte map"
                    )
                raw.append(b_val)
            raw_bytes = bytes(raw)
        pieces_blob.extend(raw_bytes)
        piece_offsets.append(len(pieces_blob))

    # Resolve BPE merges to (left_id, right_id, merged_id) in exact ascending rank order
    merges_triples: list[tuple[int, int, int]] = []
    for m in raw_merges:
        if isinstance(m, list):
            a, b = str(m[0]), str(m[1])
        else:
            parts = str(m).split(" ")
            if len(parts) != 2:
                continue
            a, b = parts[0], parts[1]
        ab = a + b
        if a in vocab and b in vocab and ab in vocab:
            merges_triples.append((int(vocab[a]), int(vocab[b]), int(vocab[ab])))

    # Detect standard special token IDs (EXAONE-4.0 & generic BBPE conventions)
    bos_id = _find_token_id(piece_to_id, ["[BOS]", "<|bos|>", "<s>", "<|begin_of_text|>"])
    eot_id = _find_token_id(piece_to_id, ["[|endofturn|]", "<|eot_id|>", "<|im_end|>"])
    alt_eos_id = _find_token_id(piece_to_id, ["[EOS]", "<|eos|>", "</s>", "<|endoftext|>"])
    # In EXAONE-4.0 config.json, eos_token_id = 361 ([|endofturn|]), with [EOS] = 2 as alt_eos_id
    eos_id = eot_id if eot_id >= 0 else alt_eos_id
    pad_id = _find_token_id(piece_to_id, ["[PAD]", "<|pad|>", "<pad>", "<|endoftext|>"])
    unk_id = _find_token_id(piece_to_id, ["[UNK]", "<|unk|>", "<unk>"])

    pre_tok = data.get("pre_tokenizer") or {}
    flags = 0
    if pre_tok.get("type") == "Sequence":
        sub_list = pre_tok.get("pretokenizers") or []
        has_qwen2_split = False
        byte_use_regex = False
        byte_add_prefix = False
        for sub in sub_list:
            stype = sub.get("type")
            if stype == "Split":
                pat = (sub.get("pattern") or {}).get("Regex", "")
                if "(?i:'s|'t|" in pat or "|\\p{N}|" in pat:
                    has_qwen2_split = True
            elif stype == "ByteLevel":
                byte_use_regex = bool(sub.get("use_regex", False))
                byte_add_prefix = bool(sub.get("add_prefix_space", False))
        if has_qwen2_split:
            flags |= VOCAB_FLAG_USE_REGEX | VOCAB_FLAG_QWEN2_REGEX
        elif byte_use_regex:
            flags |= VOCAB_FLAG_USE_REGEX
        if byte_add_prefix:
            flags |= VOCAB_FLAG_ADD_PREFIX_SPACE
    else:
        if pre_tok.get("use_regex", True):
            flags |= VOCAB_FLAG_USE_REGEX
        if pre_tok.get("add_prefix_space", False):
            flags |= VOCAB_FLAG_ADD_PREFIX_SPACE

    header = struct.pack(
        "<8sIIIIiiiiiiIIII",
        TVOC_MAGIC,
        TVOC_VERSION,
        vocab_size,
        len(merges_triples),
        len(added_token_ids),
        bos_id,
        eos_id,
        pad_id,
        unk_id,
        eot_id,
        alt_eos_id,
        flags,
        len(pieces_blob),
        0,
        0,
    )
    assert len(header) == 64, f"Expected 64B header, got {len(header)}"

    out_bin.parent.mkdir(parents=True, exist_ok=True)
    with open(out_bin, "wb") as f:
        f.write(header)
        f.write(struct.pack("<256I", *byte_to_token_id))
        f.write(struct.pack(f"<{vocab_size + 1}I", *piece_offsets))
        f.write(token_flags)
        f.write(b"\x00" * _pad4(len(token_flags)))
        f.write(pieces_blob)
        f.write(b"\x00" * _pad4(len(pieces_blob)))
        for lid, rid, mid in merges_triples:
            f.write(struct.pack("<III", lid, rid, mid))
        if added_token_ids:
            f.write(struct.pack(f"<{len(added_token_ids)}I", *added_token_ids))

    total_bytes = out_bin.stat().st_size
    return {
        "source": str(src_tok_json),
        "output": str(out_bin),
        "total_bytes": total_bytes,
        "total_kib": round(total_bytes / 1024.0, 2),
        "total_mib": round(total_bytes / (1024.0 * 1024.0), 4),
        "vocab_size": vocab_size,
        "num_merges": len(merges_triples),
        "num_added_tokens": len(added_token_ids),
        "pieces_blob_bytes": len(pieces_blob),
        "bos_id": bos_id,
        "eos_id": eos_id,
        "pad_id": pad_id,
        "unk_id": unk_id,
        "eot_id": eot_id,
        "alt_eos_id": alt_eos_id,
        "flags": flags,
    }


def build_parity_cases() -> list[tuple[str, str]]:
    """Build 4 primary domains + extra stress cases for Python vs C++ 100% parity verification."""
    return [
        (
            "korean_tech_chat",
            BENCHMARK_DOMAINS["korean_tech_chat"]
            + "\n\n[|user|] \"정말요?\" 2026년 12월 27일 기준 205.9 tok/s 달성! ㅋㅋㅋ 가나다라마바사 힣.\n"
            "[|assistant|]<think>L3 캐시 용량(24 MiB) 검증 완료.</think>네, 완벽하게 동작합니다![|endofturn|]",
        ),
        (
            "english_gre_reading",
            BENCHMARK_DOMAINS["english_gre_reading"]
            + " Indeed, don't assume it's trivial; they've argued we'll see why he'd say they're right, "
            "and I'm convinced DON'T / WON'T / 'S / 'RE contractions behave distinctly from lowercase 's 't 're 've 'm 'll 'd.",
        ),
        (
            "c_verilog_rtl",
            BENCHMARK_DOMAINS["c_verilog_rtl"]
            + "\n\t\t// Tabs & 34-space indent boundary test\n"
            + " " * 34
            + "uint64_t mask = (1ULL << 32) - 1; // 0xFFFF_FFFF\n"
            + "\t" * 10
            + "return (a <= b && c != 0) ? (x >> 2) : (y << 3);\n",
        ),
        (
            "edge_unicode_math",
            "∑_{i=0}^{N-1} α_i · x_i ≈ 3.14159 — 日本語テスト & 🚀🔥👨‍👩‍👧‍👦 CPU-Native 1.58-bit!\n"
            "∀x∈ℝ, ∃y>0: x²+y²≥2xy | ½ ¼ Ⅳ Ⅻ | café naïve résumé | ㄱㄴㄷㅏㅓㅗ 힣\n"
            "a\u00a0b\u2003c\u3000d   e  f g\r\n[PAD][BOS][EOS][UNK]<|c|><|c++|>PI:URL[unused0][extra_id_188]<tool_call></tool_call>",
        ),
    ]


def export_parity_fixture(src_tok_json: Path, out_fixture: Path) -> dict[str, Any]:
    """Generate `TFIX0001` binary parity fixture using Python HuggingFace `tokenizers`."""
    tok = load_hf_tokenizer(src_tok_json)
    cases = build_parity_cases()

    out_fixture.parent.mkdir(parents=True, exist_ok=True)
    case_summaries: list[dict[str, Any]] = []
    with open(out_fixture, "wb") as f:
        f.write(struct.pack("<8sII", TFIX_MAGIC, 1, len(cases)))
        for name, text in cases:
            enc = tok.encode(text, add_special_tokens=False)
            ids = [int(i) for i in enc.ids]
            dec_full = tok.decode(ids, skip_special_tokens=False)
            dec_skip = tok.decode(ids, skip_special_tokens=True)

            name_b = name.encode("utf-8")
            text_b = text.encode("utf-8")
            dec_full_b = dec_full.encode("utf-8")
            dec_skip_b = dec_skip.encode("utf-8")

            f.write(struct.pack("<IIIII", len(name_b), len(text_b), len(ids), len(dec_full_b), len(dec_skip_b)))
            f.write(name_b)
            f.write(text_b)
            if ids:
                f.write(struct.pack(f"<{len(ids)}i", *ids))
            f.write(dec_full_b)
            f.write(dec_skip_b)

            case_summaries.append(
                {
                    "name": name,
                    "input_bytes": len(text_b),
                    "num_tokens": len(ids),
                    "lossless_roundtrip": (dec_full == text),
                }
            )

    return {
        "fixture_path": str(out_fixture),
        "num_cases": len(cases),
        "cases": case_summaries,
    }


def emit_unicode_header(out_header: Path) -> dict[str, int]:
    """Emit zero-dependency C++20 `unicode_tables.hpp` for \\p{L}, \\p{N}, and \\s."""

    def _build_ranges(pred) -> list[tuple[int, int]]:
        ranges: list[tuple[int, int]] = []
        start: int | None = None
        for cp in range(0x80, 0x110000):
            if 0xD800 <= cp <= 0xDFFF:
                if start is not None:
                    ranges.append((start, cp - 1))
                    start = None
                continue
            if pred(chr(cp)):
                if start is None:
                    start = cp
            else:
                if start is not None:
                    ranges.append((start, cp - 1))
                    start = None
        if start is not None:
            ranges.append((start, 0x10FFFF))
        return ranges

    l_ranges = _build_ranges(lambda c: unicodedata.category(c).startswith("L"))
    n_ranges = _build_ranges(lambda c: unicodedata.category(c).startswith("N"))

    def _fmt_table(name: str, ranges: list[tuple[int, int]]) -> str:
        lines = [f"inline constexpr CpRange {name}[] = {{"]
        row: list[str] = []
        for lo, hi in ranges:
            row.append(f"{{0x{lo:04X}u, 0x{hi:04X}u}}")
            if len(row) == 4:
                lines.append("    " + ", ".join(row) + ",")
                row = []
        if row:
            lines.append("    " + ", ".join(row) + ",")
        lines.append("};")
        return "\n".join(lines)

    content = f"""#pragma once
// Auto-generated by scripts/export_tokenizer_bin.py (Unicode {unicodedata.unidata_version})
// Zero-dependency sorted Unicode General Category range tables for GPT-2/EXAONE-4.0 ByteLevel regex.

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace tritline::unicode {{

struct CpRange {{
    uint32_t lo;
    uint32_t hi;
}};

{_fmt_table("kLetterRangesNonAscii", l_ranges)}

{_fmt_table("kNumberRangesNonAscii", n_ranges)}

inline bool in_ranges(uint32_t cp, const CpRange* tbl, size_t n) {{
    size_t lo = 0, hi = n;
    while (lo < hi) {{
        size_t mid = lo + ((hi - lo) >> 1);
        if (cp < tbl[mid].lo) {{
            hi = mid;
        }} else if (cp > tbl[mid].hi) {{
            lo = mid + 1;
        }} else {{
            return true;
        }}
    }}
    return false;
}}

inline bool is_whitespace(uint32_t cp) {{
    if (cp < 0x80u) {{
        return cp == 0x20u || (cp >= 0x09u && cp <= 0x0Du);
    }}
    switch (cp) {{
        case 0x0085u:
        case 0x00A0u:
        case 0x1680u:
        case 0x2028u:
        case 0x2029u:
        case 0x202Fu:
        case 0x205Fu:
        case 0x3000u:
            return true;
        default:
            return cp >= 0x2000u && cp <= 0x200Au;
    }}
}}

inline bool is_letter(uint32_t cp) {{
    if (cp < 0x80u) {{
        return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
    }}
    return in_ranges(cp, kLetterRangesNonAscii, sizeof(kLetterRangesNonAscii) / sizeof(CpRange));
}}

inline bool is_number(uint32_t cp) {{
    if (cp < 0x80u) {{
        return cp >= '0' && cp <= '9';
    }}
    return in_ranges(cp, kNumberRangesNonAscii, sizeof(kNumberRangesNonAscii) / sizeof(CpRange));
}}

inline bool is_other(uint32_t cp) {{
    return !is_whitespace(cp) && !is_letter(cp) && !is_number(cp);
}}

}}  // namespace tritline::unicode
"""
    out_header.parent.mkdir(parents=True, exist_ok=True)
    with open(out_header, "w", encoding="utf-8") as f:
        f.write(content)
    return {"letter_ranges": len(l_ranges), "number_ranges": len(n_ranges)}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export BBPE tokenizer.json to C++20 flat binary TVOC0001.")
    p.add_argument(
        "--src",
        type=Path,
        default=ROOT / "runs" / "v03_prep" / "pruned_exaone4_48k" / "pruned_tokenizer.json",
        help="Input HuggingFace tokenizer.json.",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "runs" / "v03_prep" / "pruned_exaone4_48k" / "vocab.bin",
        help="Output TVOC0001 flat binary path.",
    )
    p.add_argument(
        "--fixture",
        type=Path,
        default=None,
        help="Optional path to emit TFIX0001 4-domain Python parity fixture.",
    )
    p.add_argument(
        "--emit-unicode-header",
        type=Path,
        default=None,
        help="Optional path to emit C++20 runtime/include/unicode_tables.hpp.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    summary: dict[str, Any] = {}
    if args.emit_unicode_header is not None:
        summary["unicode_header"] = emit_unicode_header(args.emit_unicode_header)
    summary["vocab_bin"] = export_tokenizer_bin(args.src, args.out)
    if args.fixture is not None:
        summary["parity_fixture"] = export_parity_fixture(args.src, args.fixture)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
