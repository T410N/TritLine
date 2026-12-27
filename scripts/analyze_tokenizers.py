#!/usr/bin/env python3
"""Tokenizer fertility analyzer comparing EXAONE 4.0 1.2B vs Qwen3-4B / Qwen2.5-3B.

Measures tokens/char, tokens/word, and byte-fallback count across 3 target domains:
1. Korean conversational & technical prose
2. Transfer/GRE-level English reading comprehension & rare vocabulary
3. C & Verilog RTL code snippets

Downloads ONLY `tokenizer.json` (no model weights) via huggingface_hub when online,
or runs cleanly offline via `--offline-mock` / local cached tokenizer JSON files.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

BENCHMARK_DOMAINS: dict[str, str] = {
    "korean_tech_chat": (
        "안녕하세요! 오늘 Intel Core Ultra 7 255H 노트북의 24MB L3 캐시 안에 "
        "Tier 0 공유 스파인과 GLA/GQA 상태를 상주시키는 아키텍처를 검증했습니다. "
        "비대칭 6P+8E 스레드풀에서 P-코어와 E-코어의 처리량 비율이 약 2.65배로 측정되었고, "
        "LP-E 코어를 L3 도메인에서 제외했을 때 디코딩 속도가 초당 1,400토큰 이상으로 향상되었습니다. "
        "내일은 RTX 3090 데스크톱에서 EXAONE 4.0 1.2B 모델의 어휘를 49,152개로 가지치기한 뒤 "
        "점진적 QAT 어닐링과 지식 증류를 진행할 예정입니다. 혹시 놓친 제약 조건이 있을까요?"
    ),
    "english_gre_reading": (
        "Although the committee's initial report appeared perspicacious, several recalcitrant "
        "reviewers argued that its dense technical jargon served primarily to obfuscate underlying "
        "methodological flaws. Notwithstanding these ubiquitous criticisms, the lead investigator "
        "maintained remarkable equanimity, acknowledging that ephemeral empirical gains must never "
        "enervate rigorous theoretical scrutiny. Albeit parsimonious in its assumptions, the revised "
        "framework managed to amalgamate disparate findings and corroborate prior hypotheses without "
        "appealing to sycophantic consensus or esoteric rhetoric. Even the most fastidious iconoclast "
        "conceded that this magnanimous synthesis avoided pernicious simplifications and mendacious "
        "extrapolations, leaving taciturn skeptics unexpectedly persuaded."
    ),
    "c_verilog_rtl": (
        "// AVX2 LUT inner loop & Verilog RTL pipeline stage\n"
        "typedef struct alignas(64) {\n"
        "    uint32_t valid_mask;\n"
        "    int16_t  acc_buf[16];\n"
        "    float    row_scale;\n"
        "} TileState;\n\n"
        "static inline void step_tile(TileState* st, const __m256i* lut_lo, const uint8_t* ptr) {\n"
        "    __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ptr));\n"
        "    if ((st->valid_mask & 0xDEADBEEFu) != 0u && st->row_scale >= 1.0e-5f) {\n"
        "        st->acc_buf[0] += static_cast<int16_t>(raw[0] & 0x0F);\n"
        "    }\n"
        "}\n\n"
        "module lut_mac_pipe #(\n"
        "    parameter int WIDTH = 16,\n"
        "    parameter logic [31:0] MAGIC = 32'hCAFE_BABE\n"
        ") (\n"
        "    input  logic clk, rst_n, valid_i,\n"
        "    input  logic [WIDTH-1:0] a_i, b_i,\n"
        "    output logic [WIDTH-1:0] sum_o\n"
        ");\n"
        "    always_ff @(posedge clk or negedge rst_n) begin\n"
        "        if (!rst_n)       sum_o <= '0;\n"
        "        else if (valid_i) sum_o <= (a_i ^ b_i) + 16'h0001;\n"
        "    end\n"
        "endmodule\n"
    ),
}


def _bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


BYTE_TO_UNI = _bytes_to_unicode()
UNI_TO_BYTE = {v: k for k, v in BYTE_TO_UNI.items()}


def _is_byte_fallback_piece(piece: str) -> bool:
    if re.fullmatch(r"<0x[0-9A-Fa-f]{2}>", piece):
        return True
    if len(piece) == 1 and piece in UNI_TO_BYTE:
        b = UNI_TO_BYTE[piece]
        # Non-ASCII single-byte BBPE pieces (0x80..0xFF) indicate UTF-8 byte-level fallback
        return b >= 0x80
    return False


def download_tokenizer_json(repo_id: str, cache_dir: Path) -> Path | None:
    """Download ONLY tokenizer.json (+ tokenizer_config.json if available) from HuggingFace."""
    slug = repo_id.replace("/", "__")
    target_dir = cache_dir / slug
    local_json = target_dir / "tokenizer.json"
    if local_json.exists():
        return local_json

    try:
        from huggingface_hub import hf_hub_download

        target_dir.mkdir(parents=True, exist_ok=True)
        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename="tokenizer.json",
            local_dir=str(target_dir),
        )
        try:
            hf_hub_download(
                repo_id=repo_id,
                filename="tokenizer_config.json",
                local_dir=str(target_dir),
            )
        except Exception:
            pass
        return Path(downloaded)
    except Exception as exc:
        print(f"[analyze_tokenizers] Could not download {repo_id}: {exc}", file=sys.stderr)
        return None


def load_hf_tokenizer(tok_json: Path):
    """Load HF tokenizer.json supporting both tokenizers 0.x and 1.x (`compile()`)."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tok_json))
    return tok.compile() if hasattr(tok, "compile") else tok


def measure_hf_tokenizer(name: str, tok_json: Path) -> dict[str, Any]:
    tok = load_hf_tokenizer(tok_json)
    vocab_size = tok.get_vocab_size()
    domains: dict[str, Any] = {}

    for d_name, text in BENCHMARK_DOMAINS.items():
        enc = tok.encode(text, add_special_tokens=False)
        ids = list(enc.ids)
        pieces = [tok.id_to_token(tid) or "" for tid in ids]
        n_toks = len(ids)
        n_chars = len(text)
        n_words = max(len(re.findall(r"\S+", text)), 1)
        bf_cnt = sum(1 for piece in pieces if _is_byte_fallback_piece(piece))
        decoded = tok.decode(ids, skip_special_tokens=False)
        domains[d_name] = {
            "tokens": n_toks,
            "chars": n_chars,
            "words": n_words,
            "tokens_per_char": n_toks / max(n_chars, 1),
            "tokens_per_word": n_toks / n_words,
            "byte_fallbacks": bf_cnt,
            "lossless_roundtrip": (decoded == text),
        }

    return {
        "name": name,
        "source": str(tok_json),
        "vocab_size": vocab_size,
        "domains": domains,
    }


def build_offline_mock_tokenizer(out_path: Path, vocab_size: int = 65536) -> Path:
    """Create a deterministic offline BBPE tokenizer.json (compatible with tokenizers 0.x & 1.x)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Base 256 byte-level alphabet + special tokens + synthetic BPE merges across 3 domains
    vocab: dict[str, int] = {}
    specials = ["<|endoftext|>", "<|pad|>", "<|bos|>", "<|eos|>", "<|user|>", "<|assistant|>"]
    for sp in specials:
        vocab[sp] = len(vocab)
    for b in range(256):
        ch = BYTE_TO_UNI[b]
        if ch not in vocab:
            vocab[ch] = len(vocab)

    merges: list[list[str]] = []
    # Seed merges from benchmark passages + synthetic English/Korean/code words so BBPE is realistic
    seed_words = (
        re.findall(r"\S+", " ".join(BENCHMARK_DOMAINS.values()))
        + [
            "always_ff", "posedge", "negedge", "module", "endmodule", "typedef", "struct",
            "perspicacious", "obfuscate", "recalcitrant", "equanimity", "albeit", "notwithstanding",
            "ubiquitous", "ephemeral", "enervate", "sycophant", "fastidious", "pernicious",
            "안녕하세요", "아키텍처", "트랜스포머", "양자화", "최적화", "하드웨어", "메모리", "캐시",
        ]
    )

    def _add_word_merges(word: str) -> None:
        raw = word.encode("utf-8")
        syms = [BYTE_TO_UNI[b] for b in raw]
        while len(syms) >= 2 and len(vocab) < vocab_size:
            a, b = syms[0], syms[1]
            ab = a + b
            if ab not in vocab:
                vocab[ab] = len(vocab)
                merges.append([a, b])
            syms = [ab] + syms[2:]

    for w in seed_words:
        _add_word_merges(w)
        _add_word_merges(" " + w)

    # Pad up to vocab_size with synthetic 2-char/3-char merges from base alphabet
    base_chars = [BYTE_TO_UNI[b] for b in range(33, 127)]
    extra_chars = [BYTE_TO_UNI[b] for b in range(128, 256)]
    for c1 in base_chars + extra_chars:
        if len(vocab) >= vocab_size:
            break
        for c2 in base_chars + extra_chars:
            if len(vocab) >= vocab_size:
                break
            pair = c1 + c2
            if pair not in vocab:
                vocab[pair] = len(vocab)
                merges.append([c1, c2])

    added_tokens = [
        {
            "id": vocab[sp],
            "content": sp,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
        for sp in specials
    ]

    tok_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": True,
            "use_regex": True,
        },
        "post_processor": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": True,
        },
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": True,
            "use_regex": True,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": merges,
        },
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(tok_json, f, ensure_ascii=False)
    return out_path


def format_report_table(results: list[dict[str, Any]]) -> str:
    lines = []
    header = (
        f"{'Tokenizer':<30} | {'Vocab':>7} | "
        f"{'KO tok/c (tok/w, bf)':<21} | {'GRE tok/c (tok/w, bf)':<21} | {'Code tok/c (tok/w, bf)':<22}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for r in results:
        d_ko = r["domains"]["korean_tech_chat"]
        d_en = r["domains"]["english_gre_reading"]
        d_cd = r["domains"]["c_verilog_rtl"]
        ko_s = f"{d_ko['tokens_per_char']:.3f} ({d_ko['tokens_per_word']:.2f}, bf={d_ko['byte_fallbacks']})"
        en_s = f"{d_en['tokens_per_char']:.3f} ({d_en['tokens_per_word']:.2f}, bf={d_en['byte_fallbacks']})"
        cd_s = f"{d_cd['tokens_per_char']:.3f} ({d_cd['tokens_per_word']:.2f}, bf={d_cd['byte_fallbacks']})"
        lines.append(f"{r['name']:<30} | {r['vocab_size']:>7,} | {ko_s:<21} | {en_s:<21} | {cd_s:<22}")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Analyze tokenizer fertility across Korean, GRE English, and C/Verilog.")
    p.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=["LGAI-EXAONE/EXAONE-4.0-1.2B", "Qwen/Qwen3-4B", "Qwen/Qwen2.5-3B"],
        help="HF repo IDs or local paths to tokenizer.json files.",
    )
    p.add_argument("--cache-dir", type=Path, default=Path("data/tokenizers"))
    p.add_argument("--offline-mock", action="store_true", help="Force offline synthetic BBPE tokenizer benchmark.")
    p.add_argument("--out-json", type=Path, default=Path("runs/v03_prep/tokenizer_fertility.json"))
    return p.parse_args()


def main() -> int:
    args = parse_args()
    results: list[dict[str, Any]] = []

    if args.offline_mock:
        mock_path = build_offline_mock_tokenizer(args.cache_dir / "offline_mock" / "tokenizer.json")
        results.append(measure_hf_tokenizer("offline-mock-bbpe-64k", mock_path))
    else:
        for spec in args.models:
            p = Path(spec)
            if p.exists() and p.is_file():
                results.append(measure_hf_tokenizer(p.parent.name, p))
                continue
            tok_json = download_tokenizer_json(spec, args.cache_dir)
            if tok_json is not None:
                results.append(measure_hf_tokenizer(spec, tok_json))

        if not results:
            print("[analyze_tokenizers] Network/HF unavailable; falling back to --offline-mock BBPE tokenizer.")
            mock_path = build_offline_mock_tokenizer(args.cache_dir / "offline_mock" / "tokenizer.json")
            results.append(measure_hf_tokenizer("offline-mock-bbpe-64k", mock_path))

    print("\n" + format_report_table(results) + "\n")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"[analyze_tokenizers] Saved report to {args.out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
