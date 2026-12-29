#!/usr/bin/env python3
"""Streaming Base Corpus Builder (`train.bin` / `val.bin` uint16 memmap, Peak RSS <= 2.5 GiB).

Tokenizes unauthenticated public HuggingFace datasets (Code/Systems ~38% + KO/EN Text ~62%)
using a 48K lossless tokenizer (e.g. `runs/qwen3_b3/pruned_qwen3_48k/pruned_tokenizer.json`)
and streams fixed 64K-token `uint16` chunks directly to disk so Peak RSS stays well below
2.5 GiB (typically < 350 MiB) even for 60,000,000+ tokens on A100.

Supports 255H CPU-only dry-run verification without downloading large datasets:
  python scripts/prepare_base_corpus.py \
      --tokenizer runs/qwen3_b3/pruned_qwen3_48k/pruned_tokenizer.json \
      --out-dir /tmp/base_corpus_dryrun \
      --dry-run-small --num-tokens 50000 --synthetic
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from array import array
from pathlib import Path
from typing import Any, Iterator

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# Unauthenticated public HF dataset candidates (zero HF_TOKEN / zero gated access required)
# Each entry: (repo_id, subset_or_None, split, candidate_text_columns)
DEFAULT_CODE_SOURCES: list[tuple[str, str | None, str, tuple[str, ...]]] = [
    ("nampdn-ai/tiny-codes", None, "train", ("response", "prompt")),
    ("bigcode/the-stack-smol", None, "train", ("content",)),
    ("iamtarun/python_code_instructions_18k_alpaca", None, "train", ("output", "instruction")),
    ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", "train", ("text",)),
]

DEFAULT_KO_SOURCES: list[tuple[str, str | None, str, tuple[str, ...]]] = [
    ("wikimedia/wikipedia", "20231101.ko", "train", ("text",)),
    ("HAERAE-HUB/KOREAN-WEBTEXT", None, "train", ("text",)),
    ("HuggingFaceFW/fineweb-2", "kor_Hang", "train", ("text",)),
    ("maywell/korean_textbooks", "claude_evol", "train", ("text",)),
]

DEFAULT_EN_SOURCES: list[tuple[str, str | None, str, tuple[str, ...]]] = [
    ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", ("text",)),
    ("wikimedia/wikipedia", "20231101.en", "train", ("text",)),
    ("HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup", "train", ("text",)),
    ("roneneldan/TinyStories", None, "train", ("text",)),
]


def read_proc_rss_mib() -> tuple[float, float]:
    """Return `(current_rss_mib, peak_hwm_mib)` from Linux `/proc/self/status`."""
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


def load_tokenizer(tok_path: Path):
    from tokenizers import Tokenizer

    if not tok_path.exists():
        raise FileNotFoundError(f"Tokenizer file not found: {tok_path}")
    tok = Tokenizer.from_file(str(tok_path))
    vocab_size = int(tok.get_vocab_size())
    if vocab_size > 65535:
        raise ValueError(
            f"uint16 memmap requires vocab_size <= 65535, got {vocab_size} from {tok_path}"
        )
    # Detect EOS token ID cleanly (Qwen3: <|endoftext|> / <|im_end|>; EXAONE: [|endofturn|] / [EOS])
    eos_id = None
    for cand in ("<|endoftext|>", "<|im_end|>", "[|endofturn|]", "[EOS]", "</s>"):
        tid = tok.token_to_id(cand)
        if tid is not None:
            eos_id = int(tid)
            break
    if eos_id is None:
        eos_id = 0
    return tok, vocab_size, eos_id


# ---------------------------------------------------------------------------
# Rich Offline Synthetic Multi-Domain Generators (38% Code + 62% KO/EN Text)
# ---------------------------------------------------------------------------

_SYNTH_CODE_TEMPLATES: tuple[str, ...] = (
    (
        "module sync_fifo_{idx} #(parameter int W = {w}, parameter int D = {d}) (\n"
        "  input  logic         clk,\n"
        "  input  logic         rst_n,\n"
        "  input  logic         wr_en,\n"
        "  input  logic         rd_en,\n"
        "  input  logic [W-1:0] din,\n"
        "  output logic [W-1:0] dout,\n"
        "  output logic         full,\n"
        "  output logic         empty\n"
        ");\n"
        "  localparam int AW = $clog2(D);\n"
        "  logic [W-1:0] mem [0:D-1];\n"
        "  logic [AW:0]  wptr, rptr;\n"
        "  assign empty = (wptr == rptr);\n"
        "  assign full  = (wptr[AW] != rptr[AW]) && (wptr[AW-1:0] == rptr[AW-1:0]);\n"
        "  always_ff @(posedge clk or negedge rst_n) begin\n"
        "    if (!rst_n) begin\n"
        "      wptr <= '0; rptr <= '0; dout <= '0;\n"
        "    end else begin\n"
        "      if (wr_en && !full) begin mem[wptr[AW-1:0]] <= din; wptr <= wptr + 1'b1; end\n"
        "      if (rd_en && !empty) begin dout <= mem[rptr[AW-1:0]]; rptr <= rptr + 1'b1; end\n"
        "    end\n"
        "  end\n"
        "endmodule\n"
    ),
    (
        "#include <stdint.h>\n#include <stddef.h>\n\n"
        "static inline float dot_int8_row_{idx}(const int8_t* w, const int8_t* x, size_t n, float scale) {{\n"
        "    int32_t acc = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {{\n"
        "        acc += (int32_t)w[i] * (int32_t)x[i];\n"
        "    }}\n"
        "    return (float)acc * scale;\n"
        "}}\n\n"
        "int ring_push_{idx}(uint32_t* buf, size_t cap, size_t* head, size_t tail, uint32_t val) {{\n"
        "    size_t next = (*head + 1u) & (cap - 1u);\n"
        "    if (next == tail) return -1;\n"
        "    buf[*head] = val;\n"
        "    *head = next;\n"
        "    return 0;\n"
        "}}\n"
    ),
    (
        "from dataclasses import dataclass\nimport math\n\n"
        "@dataclass(frozen=True)\n"
        "class TileBudget_{idx}:\n"
        "    n_gla: int = {n_gla}\n"
        "    n_gqa: int = {n_gqa}\n"
        "    d_model: int = {d_model}\n"
        "    window: int = {w}\n\n"
        "    def l3_mib(self) -> float:\n"
        "        gla_b = self.n_gla * 32 * 64 * 64 * 2\n"
        "        gqa_b = self.n_gqa * 2 * 8 * self.window * 128\n"
        "        return (gla_b + gqa_b) / (1024.0 * 1024.0)\n"
    ),
)

_SYNTH_KO_TEMPLATES: tuple[str, ...] = (
    (
        "컴퓨터 구조 설계에서 L3 캐시 용량({l3} MiB)은 온디바이스 추론 지연을 결정짓는 핵심 제약이다. "
        "레이어 {n_layers}개 중 선형 어텐션(GLA) {n_gla}층과 슬라이딩 윈도우 GQA {n_gqa}층을 6:1 비율로 "
        "결합하면 상태 메모리와 공유 척추 가중치를 모두 L3 안에 고정할 수 있다. "
        "결과적으로 토큰당 DRAM 스트리밍 트래픽이 선형적으로 통제되며 열쓰로틀 구간에서도 안정적인 응답 속도를 유지한다."
    ),
    (
        "시스템 디버깅 실무에서는 증상만 보고 추측하기보다 재현 가능한 최소 입력과 경계 조건부터 고정해야 한다. "
        "예컨대 배치 크기 {bsz}, 시퀀스 길이 {seq} 환경에서 발생하는 수치 오차는 보통 BF16 정규화 분산, "
        "INT16 누산 오버플로우, 혹은 비정렬 포인터 접근에서 비롯된다. "
        "원인을 단정하기 전에 스칼라 참조 커널과 벡터 커널의 정수 출력을 1:1 대조하면 몇 분 안에 정확한 위치를 특정할 수 있다."
    ),
    (
        "한국어와 영어, 그리고 Verilog·C·Python 코드를 함께 다루는 소형 언어 모델에서는 토크나이저 설계가 곧 성능이다. "
        "어휘 크기를 152K에서 49,152개로 줄이면서도 한글 핵심 음절과 256바이트 폴백을 100% 보존하면 "
        "무손실 왕복 복원을 지키면서 출력 헤드 대역폭을 68% 절감할 수 있다. "
        "여기에 Hot-4K 빈도 재보정을 더하면 한국어 토큰의 95% 이상이 L3 상주 INT4 빠른 경로로 조기 종료된다."
    ),
)

_SYNTH_EN_TEMPLATES: tuple[str, ...] = (
    (
        "Modern CPU-native language model runtimes optimize memory bandwidth rather than peak FLOPs. "
        "With {n_layers} hybrid layers combining {n_gla} recurrent Gated Linear Attention blocks and {n_gqa} "
        "sliding-window Grouped Query Attention layers, the active state stays strictly within a {l3} MiB L3 cache. "
        "Keeping 1D normalization scales in FP32 while training ternary weights under BF16 prevents numerical drift."
    ),
    (
        "Streaming dataset pipelines must bound peak resident memory regardless of corpus scale. "
        "Instead of accumulating sixty million Python integers in RAM, chunked uint16 binary buffers flush every "
        "65,536 tokens directly to memory-mapped files. Combining deterministic document hashing for train/val splits "
        "with explicit vocabulary range checks guarantees reproducible, corruption-free pretraining shards."
    ),
    (
        "Hardware-software co-design aligns quantization block sizes with SIMD register widths and cache line boundaries. "
        "In a 128-byte aligned flat container, ternary micro-blocks stream sequentially into AVX2 lookup tables "
        "without runtime decompression loops, while an untied two-stage output head avoids corrupting input embeddings."
    ),
)


def _synthetic_doc_stream(domain: str, seed: int) -> Iterator[str]:
    rng = np.random.default_rng(seed)
    i = 0
    while True:
        params = {
            "idx": i,
            "w": int(rng.choice([16, 32, 64, 128, 1024])),
            "d": int(rng.choice([8, 16, 32, 64])),
            "n_gla": int(rng.choice([24, 23, 18, 12])),
            "n_gqa": int(rng.choice([4, 7, 6, 3])),
            "n_layers": int(rng.choice([28, 30, 24])),
            "d_model": int(rng.choice([1024, 2048])),
            "l3": int(rng.choice([24, 18, 32])),
            "bsz": int(rng.choice([2, 4, 8])),
            "seq": int(rng.choice([512, 1024, 2048, 2560])),
        }
        if domain == "code":
            tmpl = _SYNTH_CODE_TEMPLATES[i % len(_SYNTH_CODE_TEMPLATES)]
        elif domain == "ko":
            tmpl = _SYNTH_KO_TEMPLATES[i % len(_SYNTH_KO_TEMPLATES)]
        else:
            tmpl = _SYNTH_EN_TEMPLATES[i % len(_SYNTH_EN_TEMPLATES)]
        yield tmpl.format(**params)
        i += 1


def _extract_text_from_row(row: dict[str, Any], cols: tuple[str, ...]) -> str:
    parts: list[str] = []
    for c in cols:
        val = row.get(c)
        if isinstance(val, str) and val.strip():
            parts.append(val.strip())
    if parts:
        return "\n".join(parts)
    for fallback_col in ("text", "content", "code", "response", "body"):
        val = row.get(fallback_col)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _open_hf_stream(
    sources: list[tuple[str, str | None, str, tuple[str, ...]]],
    domain_label: str,
    max_chars_per_doc: int = 32768,
) -> tuple[Iterator[str], str]:
    """Open first reachable unauthenticated HF streaming dataset from fallback priority list."""
    from datasets import load_dataset  # lazy import so --synthetic stays instant

    errors: list[str] = []
    for repo_id, subset, split, cols in sources:
        try:
            ds = (
                load_dataset(repo_id, subset, split=split, streaming=True)
                if subset
                else load_dataset(repo_id, split=split, streaming=True)
            )
            it = iter(ds)
            first_row = next(it)
            first_txt = _extract_text_from_row(first_row, cols)

            def _gen(first_text: str, iterator, text_cols: tuple[str, ...]) -> Iterator[str]:
                if len(first_text) >= 40:
                    yield first_text[:max_chars_per_doc]
                for row in iterator:
                    txt = _extract_text_from_row(row, text_cols)
                    if len(txt) >= 40:
                        yield txt[:max_chars_per_doc]

            label = f"hf:{repo_id}" + (f"/{subset}" if subset else "")
            return _gen(first_txt, it, cols), label
        except Exception as exc:
            errors.append(f"{repo_id}({subset}): {type(exc).__name__}: {exc}")
            continue
    raise RuntimeError(
        f"Failed to stream any unauthenticated HF dataset for '{domain_label}'. Errors:\n  "
        + "\n  ".join(errors)
    )


def _parse_custom_sources(spec: str) -> list[tuple[str, str | None, str, tuple[str, ...]]]:
    """Parse CLI override `repo[:subset][:split][:col]` comma-separated list."""
    out: list[tuple[str, str | None, str, tuple[str, ...]]] = []
    for entry in spec.split(","):
        entry = entry.strip()
        if not entry:
            continue
        parts = entry.split(":")
        repo = parts[0]
        subset = parts[1] if len(parts) > 1 and parts[1] else None
        split = parts[2] if len(parts) > 2 and parts[2] else "train"
        cols = tuple(parts[3].split("+")) if len(parts) > 3 and parts[3] else ("text", "content")
        out.append((repo, subset, split, cols))
    return out


class StreamingUint16Writer:
    """Bounded-RAM buffered `uint16` `.bin` writer (flushes every `chunk_tokens` tokens)."""

    def __init__(self, path: Path, chunk_tokens: int = 65536) -> None:
        self.path = path
        self.chunk_tokens = chunk_tokens
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "wb")
        self._buf = array("H")
        self.total_tokens = 0

    def append(self, ids: list[int]) -> None:
        self._buf.extend(ids)
        self.total_tokens += len(ids)
        if len(self._buf) >= self.chunk_tokens:
            self.flush()

    def flush(self) -> None:
        if not self._buf:
            return
        arr = np.asarray(self._buf, dtype="<u2")
        self._fh.write(arr.tobytes())
        self._buf = array("H")

    def close(self) -> None:
        self.flush()
        self._fh.flush()
        self._fh.close()


def build_base_corpus(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    tok, vocab_size, eos_id = load_tokenizer(args.tokenizer)

    target_total = int(args.num_tokens)
    if args.dry_run_small and args.num_tokens == 60_000_000:
        target_total = 50_000

    code_ratio = float(args.code_ratio)
    text_ratio = 1.0 - code_ratio
    ko_ratio = text_ratio * float(args.ko_share_of_text)
    en_ratio = text_ratio - ko_ratio

    domain_targets = {
        "code": int(round(target_total * code_ratio)),
        "ko": int(round(target_total * ko_ratio)),
        "en": target_total - int(round(target_total * code_ratio)) - int(round(target_total * ko_ratio)),
    }

    streams: dict[str, Iterator[str]] = {}
    source_labels: dict[str, str] = {}

    if args.synthetic:
        for idx, dom in enumerate(("code", "ko", "en")):
            streams[dom] = _synthetic_doc_stream(dom, seed=args.seed + idx * 101)
            source_labels[dom] = f"synthetic_{dom}"
    else:
        code_srcs = _parse_custom_sources(args.code_datasets) if args.code_datasets else DEFAULT_CODE_SOURCES
        ko_srcs = _parse_custom_sources(args.ko_datasets) if args.ko_datasets else DEFAULT_KO_SOURCES
        en_srcs = _parse_custom_sources(args.en_datasets) if args.en_datasets else DEFAULT_EN_SOURCES
        for dom, srcs in (("code", code_srcs), ("ko", ko_srcs), ("en", en_srcs)):
            streams[dom], source_labels[dom] = _open_hf_stream(srcs, dom)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_writer = StreamingUint16Writer(args.out_dir / "train.bin", chunk_tokens=args.chunk_tokens)
    val_writer = StreamingUint16Writer(args.out_dir / "val.bin", chunk_tokens=args.chunk_tokens)

    rng = np.random.default_rng(args.seed)
    domain_written = {"code": 0, "ko": 0, "en": 0}
    domain_docs = {"code": 0, "ko": 0, "en": 0}
    domains_order = ["code", "ko", "en"]
    probs = np.array([code_ratio, ko_ratio, en_ratio], dtype=np.float64)
    probs = probs / probs.sum()

    next_log = max(10_000, target_total // 10)
    try:
        while sum(domain_written.values()) < target_total:
            # Choose among unfinished domains weighted by remaining token deficit
            rem = np.array(
                [max(0, domain_targets[d] - domain_written[d]) for d in domains_order],
                dtype=np.float64,
            )
            if rem.sum() <= 0:
                break
            p_cur = rem / rem.sum()
            dom = domains_order[int(rng.choice(3, p=p_cur))]

            try:
                doc = next(streams[dom])
            except StopIteration:
                # Re-open synthetic or stop gracefully if stream exhausted
                if args.synthetic:
                    streams[dom] = _synthetic_doc_stream(dom, seed=args.seed + domain_docs[dom] + 7)
                    doc = next(streams[dom])
                else:
                    domain_targets[dom] = domain_written[dom]
                    continue

            enc_ids = [int(i) for i in tok.encode(doc, add_special_tokens=False).ids]
            if not enc_ids:
                continue
            enc_ids.append(eos_id)

            # Trim only if overshoot exceeds remaining global budget
            global_rem = target_total - sum(domain_written.values())
            if len(enc_ids) > global_rem:
                enc_ids = enc_ids[:global_rem]

            if max(enc_ids) >= vocab_size or min(enc_ids) < 0:
                raise ValueError(f"Token ID out of uint16/vocab bounds [0, {vocab_size - 1}]")

            total_so_far = train_writer.total_tokens + val_writer.total_tokens
            # Maintain accurate val_ratio even on small dry-runs via deficit-aware coin flip
            val_deficit = (total_so_far * args.val_ratio) - val_writer.total_tokens
            is_val = (total_so_far > 0) and (
                val_deficit >= len(enc_ids) * 0.5 or float(rng.random()) < args.val_ratio
            )
            if is_val:
                val_writer.append(enc_ids)
            else:
                train_writer.append(enc_ids)

            domain_written[dom] += len(enc_ids)
            domain_docs[dom] += 1

            total_now = train_writer.total_tokens + val_writer.total_tokens
            if total_now >= next_log or total_now >= target_total:
                rss, hwm = read_proc_rss_mib()
                elapsed = max(time.perf_counter() - t0, 1e-6)
                print(
                    f"[prepare_base_corpus] {total_now:,}/{target_total:,} tok "
                    f"(code={domain_written['code']:,}, ko={domain_written['ko']:,}, en={domain_written['en']:,}) "
                    f"| {total_now / elapsed:,.0f} tok/s | RSS={rss:.1f} MiB (Peak={hwm:.1f} MiB)",
                    flush=True,
                )
                next_log += max(10_000, target_total // 10)
    finally:
        train_writer.close()
        val_writer.close()

    # Ensure val.bin is non-empty on tiny runs
    if val_writer.total_tokens == 0 and train_writer.total_tokens > 0:
        raise RuntimeError("val.bin received 0 tokens; increase --val-ratio or --num-tokens.")

    rss, hwm = read_proc_rss_mib()
    total_written = train_writer.total_tokens + val_writer.total_tokens
    meta = {
        "tokenizer_path": str(args.tokenizer),
        "vocab_size": vocab_size,
        "dtype": "uint16",
        "eos_token_id": eos_id,
        "total_tokens": total_written,
        "train_tokens": train_writer.total_tokens,
        "val_tokens": val_writer.total_tokens,
        "val_ratio_actual": round(val_writer.total_tokens / max(total_written, 1), 5),
        "domain_tokens": domain_written,
        "domain_ratios_actual": {
            k: round(v / max(total_written, 1), 4) for k, v in domain_written.items()
        },
        "code_ratio_actual": round(domain_written["code"] / max(total_written, 1), 4),
        "text_ratio_actual": round((domain_written["ko"] + domain_written["en"]) / max(total_written, 1), 4),
        "domain_docs": domain_docs,
        "sources": source_labels,
        "synthetic": bool(args.synthetic),
        "seed": args.seed,
        "rss_mib": round(rss, 2),
        "peak_rss_mib": round(hwm, 2),
        "peak_rss_gib": round(hwm / 1024.0, 4),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    with open(args.out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return meta


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Streaming uint16 base corpus builder (Code ~38% + KO/EN ~62%, Peak RSS <= 2.5 GiB)."
    )
    p.add_argument(
        "--tokenizer",
        type=Path,
        default=ROOT / "runs" / "qwen3_b3" / "pruned_qwen3_48k" / "pruned_tokenizer.json",
        help="Path to 48K pruned_tokenizer.json.",
    )
    p.add_argument("--out-dir", type=Path, default=ROOT / "data" / "qwen3_base_60m")
    p.add_argument("--num-tokens", type=int, default=60_000_000, help="Total target tokens (default 60M).")
    p.add_argument("--val-ratio", type=float, default=0.02, help="Validation split fraction (default 0.02).")
    p.add_argument("--code-ratio", type=float, default=0.38, help="Code/Systems share (default 0.38).")
    p.add_argument("--ko-share-of-text", type=float, default=0.50, help="Korean share within 62% text (default 0.50).")
    p.add_argument("--chunk-tokens", type=int, default=65536, help="uint16 disk flush chunk size.")
    p.add_argument("--code-datasets", type=str, default="", help="Optional override `repo[:subset][:split][:col],...`.")
    p.add_argument("--ko-datasets", type=str, default="")
    p.add_argument("--en-datasets", type=str, default="")
    p.add_argument("--dry-run-small", action="store_true", help="Convenience flag for 255H small dry-run verification.")
    p.add_argument("--synthetic", action="store_true", help="Use offline multi-domain synthetic generator (zero network).")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    meta = build_base_corpus(args)
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
