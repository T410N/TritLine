#!/usr/bin/env python3
"""Full SFT Dataset Auditor & Stage C-KL Cleaner for TritLine v0.3 Qwen3-1.7B B3.

Audits `data/qwen4_fast_sft/sft_qwen4_fast.jsonl` using the 48K pruned Qwen3 tokenizer:
  1. Per-track counts, `require_thought=True/False` counts, system prompt distribution.
  2. Full ChatML sequence token length distribution (mean, p50, p90, p95, p99, max)
     and bucket ratios (`<= 1536`, `<= 2048`, `<= 3072`).
  3. Standalone `<thought>` token length distribution and unclosed `</thought>` count.
  4. Quality defect detection (splitting `<thought>` and final answer FIRST so unclosed
     code fences inside `<thought>` can never mask defects in the final answer):
     - CJK Unified Ideographs / Japanese Kana / Vietnamese diacritics outside fenced code blocks
     - 8-gram+ repetition loops
     - Empty / abnormally short / English-only drifted Korean answers (incl. `<tool_call>` leaks)
     - Truncated mid-code-block answers (unclosed trailing fenced code block)

Cleaning modes:
  - Default run writes BOTH candidate datasets:
      (a) `data/qwen4_fast_sft/sft_clean_full.jsonl`
          (defective records removed + 20% probability generic system prompt substitution)
      (b) `data/qwen4_fast_sft/sft_clean_compact2048.jsonl`
          (exact `<= 2048` token subset of (a))
  - `--write-clean-out <path>` writes a custom cleaned JSONL (optionally with `--max-seq-len`).
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_INPUT = ROOT / "data" / "qwen4_fast_sft" / "sft_qwen4_fast.jsonl"
DEFAULT_TOKENIZER = ROOT / "runs" / "qwen3_b3" / "pruned_qwen3_48k" / "pruned_tokenizer.json"
DEFAULT_REPORT_OUT = ROOT / "runs" / "qwen3_b3" / "sft_audit_report.json"
DEFAULT_CLEAN_FULL_OUT = ROOT / "data" / "qwen4_fast_sft" / "sft_clean_full.jsonl"
DEFAULT_CLEAN_COMPACT_OUT = ROOT / "data" / "qwen4_fast_sft" / "sft_clean_compact2048.jsonl"

GENERIC_SYSTEM_PROMPT = (
    "당신은 순수 한국어(한자·일본어·베트남어 금지)로 핵심만 정확하게 답하는 "
    "시니어 소프트웨어·하드웨어 동료 엔지니어입니다."
)

# Regexes for structural parsing & quality auditing
_LEAD_THOUGHT_RE = re.compile(r"^\s*<thought>([\s\S]*?)</thought>\s*", re.IGNORECASE)
_FENCED_CODE_RE = re.compile(r"```[\s\S]*?```", re.MULTILINE)
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_FENCE_LINE_RE = re.compile(r"^\s*```", re.MULTILINE)

# CJK Unified Ideographs (+ Ext A / Compat), Japanese Hiragana/Katakana, Vietnamese diacritics
_FOREIGN_SCRIPT_RE = re.compile(
    r"[\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF"
    r"\u3040-\u309F\u30A0-\u30FF\u31F0-\u31FF"
    r"\u1EA0-\u1EF9\u0102\u0103\u0110\u0111\u0128\u0129\u0168\u0169\u01A0\u01A1\u01AF\u01B0]"
)
_HANGUL_RE = re.compile(r"[\uAC00-\uD7A3]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_NGRAM_TOK_RE = re.compile(r"[A-Za-z0-9_가-힣]+(?:[./-][A-Za-z0-9_가-힣]+)*|[^\sA-Za-z0-9_가-힣]+")
_WORD_TOK_RE = re.compile(r"[A-Za-z0-9_가-힣]")
_TOOL_CALL_LEAK_RE = re.compile(r"<\s*tool_call\s*>|<\s*function\s*=", re.IGNORECASE)


def strip_fenced_code(text: str, drop_unclosed_tail: bool = False) -> str:
    """Remove fenced ```...``` blocks; optionally drop an unclosed trailing code fence."""
    cleaned = _FENCED_CODE_RE.sub(" ", text)
    if drop_unclosed_tail and "```" in cleaned:
        cleaned = cleaned.split("```", 1)[0]
    return cleaned


def split_leading_thought(text: str) -> tuple[bool, bool, str, str]:
    """Split a leading `<thought>...</thought>` block from the final answer.

    Returns `(has_thought, thought_closed, thought_inner, answer_text)`.
    Always operates on raw text BEFORE code-fence stripping so an unclosed ``` inside
    `<thought>` can never swallow `</thought>` or hide answer text.
    """
    m = _LEAD_THOUGHT_RE.match(text)
    if m:
        return True, True, m.group(1).strip(), text[m.end() :].strip()
    stripped = text.lstrip()
    if stripped.lower().startswith("<thought>"):
        return True, False, stripped[len("<thought>") :].strip(), ""
    return False, True, "", text.strip()


def find_foreign_leak(text: str) -> list[str]:
    """Detect CJK/Japanese/Vietnamese characters outside fenced code blocks."""
    has_th, _, thought_inner, answer_text = split_leading_thought(text)
    chars: list[str] = []
    if has_th and thought_inner:
        chars.extend(_FOREIGN_SCRIPT_RE.findall(strip_fenced_code(thought_inner)))
    if answer_text:
        chars.extend(_FOREIGN_SCRIPT_RE.findall(strip_fenced_code(answer_text)))
    return chars


def detect_ngram_repetition_loop(
    text: str,
    n: int = 8,
    min_repeats: int = 4,
    min_word_tokens: int = 4,
) -> tuple[bool, int, str]:
    """Detect degenerate n-gram+ repetition loops without false-positiving on tables/rules.

    Flags a loop when either:
    - Any n-gram with >= `min_word_tokens` alphanumeric/Hangul tokens appears >= `min_repeats` times, OR
    - An adjacent consecutive repeat of an n-gram (`toks[i:i+n] == toks[i+n:i+2n]`) with
      >= 2 word tokens occurs.
    """
    toks = _NGRAM_TOK_RE.findall(text.lower())
    if len(toks) < n:
        return False, 0, ""

    # 1. Adjacent consecutive n-gram repeat (catches tight degenerate loops immediately)
    if len(toks) >= 2 * n:
        for i in range(len(toks) - 2 * n + 1):
            window = toks[i : i + n]
            if "|" in window:
                continue
            if window == toks[i + n : i + 2 * n]:
                if sum(1 for t in window if _WORD_TOK_RE.search(t)) >= 2:
                    # Count consecutive occurrences of this exact n-gram
                    rep = 2
                    pos = i + 2 * n
                    while pos + n <= len(toks) and toks[pos : pos + n] == window:
                        rep += 1
                        pos += n
                    return True, rep, " ".join(window)

    # 2. High-frequency n-gram repetition across the text
    counts: Counter[tuple[str, ...]] = Counter()
    for i in range(len(toks) - n + 1):
        ng = tuple(toks[i : i + n])
        if "|" in ng:
            continue
        if sum(1 for t in ng if _WORD_TOK_RE.search(t)) < min_word_tokens:
            continue
        counts[ng] += 1

    if not counts:
        return False, 0, ""
    top_ng, top_cnt = counts.most_common(1)[0]
    return top_cnt >= min_repeats, top_cnt, " ".join(top_ng)


def is_truncated_code_answer(answer_text: str) -> bool:
    """Detect answers truncated mid-code-block (odd line-start ``` fences + abrupt non-Korean tail)."""
    fences = _FENCE_LINE_RE.findall(answer_text)
    if len(fences) % 2 == 0:
        return False
    tail = answer_text.rstrip()
    if not tail:
        return True
    # Genuine Korean prose mentioning ``` in explanation ends in normal Korean sentence ending
    if re.search(r"[가-힣][.!?)\"'\]]{0,3}$", tail):
        return False
    return True


def is_english_only_answer(answer_text: str) -> bool:
    """Detect Korean-prompted answers that drifted into English-only prose or tool-call leaks."""
    if not answer_text.strip():
        return False
    prose = strip_fenced_code(answer_text, drop_unclosed_tail=True)
    prose = _INLINE_CODE_RE.sub(" ", prose)
    if _TOOL_CALL_LEAK_RE.search(prose):
        return True
    hangul_cnt = len(_HANGUL_RE.findall(prose))
    latin_cnt = len(_LATIN_RE.findall(prose))
    if hangul_cnt < 5 and latin_cnt >= 30:
        return True
    total_alpha = hangul_cnt + latin_cnt
    if total_alpha >= 120 and (hangul_cnt / float(total_alpha)) < 0.10:
        return True
    return False


def chatml_token_length(messages: list[dict[str, Any]], tok: Tokenizer) -> int:
    """Compute exact ChatML token length matching `train_surgery.encode_chatml_sft_example`."""
    total = 0
    for msg in messages:
        role = str(msg.get("role", "")).strip()
        if not role:
            continue
        content = str(msg.get("content", ""))
        total += len(tok.encode(f"<|im_start|>{role}\n", add_special_tokens=False).ids)
        total += len(tok.encode(content, add_special_tokens=False).ids)
        total += len(tok.encode("<|im_end|>\n", add_special_tokens=False).ids)
    return total


def audit_record(
    rec: dict[str, Any],
    tok: Tokenizer | None = None,
) -> dict[str, Any]:
    """Audit a single SFT JSONL record and return structured lengths & defect tags."""
    messages = rec.get("messages") or []
    req_thought = bool(rec.get("require_thought", False))

    defects: set[str] = set()
    thought_token_lens: list[int] = []
    unclosed_thought_turns = 0
    foreign_chars: list[str] = []
    loop_sample = ""

    assistant_msgs = [m for m in messages if str(m.get("role", "")).strip() == "assistant"]
    if not assistant_msgs:
        defects.add("empty_answer")

    for msg in assistant_msgs:
        content = str(msg.get("content", ""))
        has_th, closed_th, th_inner, answer = split_leading_thought(content)

        if has_th:
            if tok is not None:
                thought_token_lens.append(len(tok.encode(th_inner, add_special_tokens=False).ids))
            else:
                thought_token_lens.append(len(th_inner.split()))
            if not closed_th:
                unclosed_thought_turns += 1
                defects.add("unclosed_thought")

        # 1. Foreign script leak outside fenced code blocks (thought & answer checked separately)
        f_chars = find_foreign_leak(content)
        if f_chars:
            foreign_chars.extend(f_chars)
            defects.add("foreign_leak")

        # 2. 8-gram+ repetition loop (checked on thought & answer prose outside fenced/inline code)
        for seg in (th_inner, answer):
            if not seg:
                continue
            seg_prose = _INLINE_CODE_RE.sub(" ", strip_fenced_code(seg, drop_unclosed_tail=True))
            is_loop, _, sample = detect_ngram_repetition_loop(seg_prose, n=8, min_repeats=4, min_word_tokens=5)
            if is_loop:
                defects.add("ngram8_loop")
                if not loop_sample:
                    loop_sample = sample
                break

        # 3. Empty / abnormally short / English-only / mid-code truncated answer
        ans_stripped = answer.strip()
        if not ans_stripped:
            defects.add("empty_answer")
        else:
            min_len = 40 if req_thought else 15
            if len(ans_stripped) < min_len:
                defects.add("too_short_answer")
            if is_english_only_answer(ans_stripped):
                defects.add("english_only_answer")
            if is_truncated_code_answer(ans_stripped):
                defects.add("truncated_code_block")

    seq_tokens = chatml_token_length(messages, tok) if tok is not None else 0
    sys_prompt = ""
    for m in messages:
        if str(m.get("role", "")).strip() == "system":
            sys_prompt = str(m.get("content", ""))
            break

    return {
        "sample_id": str(rec.get("sample_id", "")),
        "track": str(rec.get("track", "unknown")),
        "require_thought": req_thought,
        "system_prompt": sys_prompt,
        "seq_tokens": seq_tokens,
        "thought_token_lens": thought_token_lens,
        "unclosed_thought_turns": unclosed_thought_turns,
        "foreign_chars": foreign_chars,
        "loop_sample": loop_sample,
        "defects": sorted(defects),
        "is_clean": len(defects) == 0,
    }


def _length_stats(values: list[int]) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "mean": 0.0,
            "p50": 0.0,
            "p90": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "max": 0,
        }
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "mean": round(float(arr.mean()), 2),
        "p50": round(float(np.percentile(arr, 50)), 1),
        "p90": round(float(np.percentile(arr, 90)), 1),
        "p95": round(float(np.percentile(arr, 95)), 1),
        "p99": round(float(np.percentile(arr, 99)), 1),
        "max": int(arr.max()),
    }


def build_cleaned_records(
    records: list[dict[str, Any]],
    audits: list[dict[str, Any]],
    tok: Tokenizer,
    generic_sys_prob: float = 0.20,
    max_seq_len: int | None = None,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[int], int]:
    """Filter defective records, substitute generic system prompt with `generic_sys_prob`, and filter length."""
    rng = random.Random(seed)
    cleaned: list[dict[str, Any]] = []
    cleaned_lens: list[int] = []
    generic_replaced = 0

    for rec, aud in zip(records, audits):
        if not aud["is_clean"]:
            continue
        new_rec = copy.deepcopy(rec)
        replaced = False
        if generic_sys_prob > 0.0 and rng.random() < generic_sys_prob:
            for msg in new_rec.get("messages", []):
                if str(msg.get("role", "")).strip() == "system":
                    msg["content"] = GENERIC_SYSTEM_PROMPT
                    replaced = True
                    break
        tok_len = chatml_token_length(new_rec["messages"], tok) if replaced else int(aud["seq_tokens"])
        if max_seq_len is not None and tok_len > max_seq_len:
            continue
        if replaced:
            generic_replaced += 1
        cleaned.append(new_rec)
        cleaned_lens.append(tok_len)

    return cleaned, cleaned_lens, generic_replaced


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run_audit(
    input_path: Path,
    tokenizer_path: Path,
    report_out: Path | None = None,
    write_clean_out: Path | None = None,
    max_seq_len: int | None = None,
    clean_full_out: Path | None = DEFAULT_CLEAN_FULL_OUT,
    clean_compact_out: Path | None = DEFAULT_CLEAN_COMPACT_OUT,
    compact_max_tokens: int = 2048,
    generic_sys_prob: float = 0.20,
    seed: int = 42,
) -> dict[str, Any]:
    if not input_path.exists():
        raise FileNotFoundError(f"SFT JSONL not found: {input_path}")
    if not tokenizer_path.exists():
        raise FileNotFoundError(f"Tokenizer not found: {tokenizer_path}")

    tok = Tokenizer.from_file(str(tokenizer_path))

    records: list[dict[str, Any]] = []
    parse_errors = 0
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                parse_errors += 1

    audits = [audit_record(rec, tok=tok) for rec in records]

    # 1. Track, require_thought, and system prompt distributions
    track_counts = Counter(a["track"] for a in audits)
    req_thought_counts = Counter(str(a["require_thought"]) for a in audits)
    sys_prompt_counts = Counter(a["system_prompt"] for a in audits)

    # 2. Sequence token length distribution & bucket ratios
    seq_lens = [int(a["seq_tokens"]) for a in audits]
    n_total = max(len(seq_lens), 1)
    seq_arr = np.asarray(seq_lens, dtype=np.int64)
    bucket_ratios = {
        "le_1536": {"count": int((seq_arr <= 1536).sum()), "pct": round(100.0 * float((seq_arr <= 1536).mean()), 2)},
        "le_2048": {"count": int((seq_arr <= 2048).sum()), "pct": round(100.0 * float((seq_arr <= 2048).mean()), 2)},
        "le_3072": {"count": int((seq_arr <= 3072).sum()), "pct": round(100.0 * float((seq_arr <= 3072).mean()), 2)},
        "gt_3072": {"count": int((seq_arr > 3072).sum()), "pct": round(100.0 * float((seq_arr > 3072).mean()), 2)},
    }

    # 3. Standalone <thought> length distribution & unclosed count
    all_thought_lens = [tl for a in audits for tl in a["thought_token_lens"]]
    unclosed_records = sum(1 for a in audits if a["unclosed_thought_turns"] > 0)

    # 4. Quality defect aggregation
    defect_counts: Counter[str] = Counter()
    defect_sample_ids: dict[str, list[str]] = {}
    defective_record_ids: list[str] = []
    for a in audits:
        if not a["is_clean"]:
            defective_record_ids.append(a["sample_id"])
        for d in a["defects"]:
            defect_counts[d] += 1
            defect_sample_ids.setdefault(d, []).append(a["sample_id"])

    defect_summary = {
        "total_defective_records": len(defective_record_ids),
        "total_clean_records": len(audits) - len(defective_record_ids),
        "parse_errors": parse_errors,
        "by_type": {
            "unclosed_thought": int(defect_counts.get("unclosed_thought", 0)),
            "foreign_leak": int(defect_counts.get("foreign_leak", 0)),
            "ngram8_loop": int(defect_counts.get("ngram8_loop", 0)),
            "empty_answer": int(defect_counts.get("empty_answer", 0)),
            "too_short_answer": int(defect_counts.get("too_short_answer", 0)),
            "english_only_answer": int(defect_counts.get("english_only_answer", 0)),
            "truncated_code_block": int(defect_counts.get("truncated_code_block", 0)),
        },
        "sample_ids_by_type": {k: v[:20] for k, v in sorted(defect_sample_ids.items())},
    }

    cleaned_outputs: dict[str, Any] = {}
    if write_clean_out is not None:
        clean_recs, clean_lens, gen_cnt = build_cleaned_records(
            records,
            audits,
            tok=tok,
            generic_sys_prob=generic_sys_prob,
            max_seq_len=max_seq_len,
            seed=seed,
        )
        write_jsonl(write_clean_out, clean_recs)
        cleaned_outputs["custom"] = {
            "path": str(write_clean_out),
            "count": len(clean_recs),
            "generic_sys_replaced": gen_cnt,
            "generic_sys_pct": round(100.0 * gen_cnt / max(len(clean_recs), 1), 2),
            "max_seq_len": max_seq_len,
            "token_length": _length_stats(clean_lens),
        }
    else:
        # Build clean_full first, then derive compact2048 as exact <=2048 subset (identical prompt swaps!)
        full_recs, full_lens, full_gen_cnt = build_cleaned_records(
            records,
            audits,
            tok=tok,
            generic_sys_prob=generic_sys_prob,
            max_seq_len=None,
            seed=seed,
        )
        if clean_full_out is not None:
            write_jsonl(clean_full_out, full_recs)
        cleaned_outputs["clean_full"] = {
            "path": str(clean_full_out) if clean_full_out is not None else None,
            "count": len(full_recs),
            "generic_sys_replaced": full_gen_cnt,
            "generic_sys_pct": round(100.0 * full_gen_cnt / max(len(full_recs), 1), 2),
            "token_length": _length_stats(full_lens),
        }

        compact_recs: list[dict[str, Any]] = []
        compact_lens: list[int] = []
        compact_gen_cnt = 0
        for rec, l_tok in zip(full_recs, full_lens):
            if l_tok <= compact_max_tokens:
                compact_recs.append(rec)
                compact_lens.append(l_tok)
                for msg in rec.get("messages", []):
                    if str(msg.get("role", "")).strip() == "system":
                        if msg.get("content") == GENERIC_SYSTEM_PROMPT:
                            compact_gen_cnt += 1
                        break
        if clean_compact_out is not None:
            write_jsonl(clean_compact_out, compact_recs)
        cleaned_outputs["clean_compact2048"] = {
            "path": str(clean_compact_out) if clean_compact_out is not None else None,
            "max_seq_len": compact_max_tokens,
            "count": len(compact_recs),
            "generic_sys_replaced": compact_gen_cnt,
            "generic_sys_pct": round(100.0 * compact_gen_cnt / max(len(compact_recs), 1), 2),
            "token_length": _length_stats(compact_lens),
        }

    report: dict[str, Any] = {
        "input_path": str(input_path),
        "tokenizer_path": str(tokenizer_path),
        "total_records": len(records),
        "track_counts": dict(sorted(track_counts.items())),
        "require_thought_counts": {
            "True": int(req_thought_counts.get("True", 0)),
            "False": int(req_thought_counts.get("False", 0)),
        },
        "system_prompt_distribution": [
            {"count": int(cnt), "pct": round(100.0 * cnt / n_total, 2), "prompt": sp}
            for sp, cnt in sys_prompt_counts.most_common()
        ],
        "sequence_token_length": _length_stats(seq_lens),
        "sequence_length_buckets": bucket_ratios,
        "thought_token_length": _length_stats(all_thought_lens),
        "unclosed_thought_records": unclosed_records,
        "defects": defect_summary,
        "generic_system_prompt": GENERIC_SYSTEM_PROMPT,
        "generic_sys_prob": generic_sys_prob,
        "seed": seed,
        "cleaned_candidates": cleaned_outputs,
    }

    if report_out is not None:
        report_out.parent.mkdir(parents=True, exist_ok=True)
        with open(report_out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

    return report


def format_console_summary(report: dict[str, Any]) -> str:
    seq = report["sequence_token_length"]
    bkt = report["sequence_length_buckets"]
    th = report["thought_token_length"]
    d_all = report["defects"]
    d_by = d_all["by_type"]

    lines: list[str] = [
        "=== TritLine Stage C SFT Dataset Audit Summary ===",
        f"Input: {report['input_path']} ({report['total_records']:,} records)",
        f"Tracks: {report['track_counts']}",
        f"require_thought: True={report['require_thought_counts']['True']:,}, False={report['require_thought_counts']['False']:,}",
        f"System Prompts ({len(report['system_prompt_distribution'])} distinct):",
    ]
    for item in report["system_prompt_distribution"]:
        preview = item["prompt"][:76] + ("..." if len(item["prompt"]) > 76 else "")
        lines.append(f"  - [{item['count']:4d} | {item['pct']:5.2f}%] {preview}")

    lines.extend(
        [
            "",
            "Sequence Token Length (48K Qwen3 ChatML):",
            f"  mean={seq['mean']:.1f} | p50={seq['p50']:.0f} | p90={seq['p90']:.0f} | "
            f"p95={seq['p95']:.0f} | p99={seq['p99']:.0f} | max={seq['max']}",
            f"  <=1536: {bkt['le_1536']['count']:,} ({bkt['le_1536']['pct']:.2f}%) | "
            f"<=2048: {bkt['le_2048']['count']:,} ({bkt['le_2048']['pct']:.2f}%) | "
            f"<=3072: {bkt['le_3072']['count']:,} ({bkt['le_3072']['pct']:.2f}%) | "
            f">3072: {bkt['gt_3072']['count']:,} ({bkt['gt_3072']['pct']:.2f}%)",
            "",
            "Standalone <thought> Token Length:",
            f"  blocks={th['count']:,} | mean={th['mean']:.1f} | p50={th['p50']:.0f} | "
            f"p90={th['p90']:.0f} | p95={th['p95']:.0f} | p99={th['p99']:.0f} | max={th['max']} | "
            f"unclosed={report['unclosed_thought_records']}",
            "",
            "Quality Defects Detected:",
            f"  Total Defective Records: {d_all['total_defective_records']} / {report['total_records']} "
            f"(Clean: {d_all['total_clean_records']})",
            f"  - foreign_leak (outside code):  {d_by['foreign_leak']}",
            f"  - ngram8_loop:                  {d_by['ngram8_loop']}",
            f"  - unclosed_thought:             {d_by['unclosed_thought']}",
            f"  - empty_answer:                 {d_by['empty_answer']}",
            f"  - too_short_answer:             {d_by['too_short_answer']}",
            f"  - english_only_answer:          {d_by['english_only_answer']}",
            f"  - truncated_code_block:         {d_by['truncated_code_block']}",
            "",
            "Cleaned Candidate Comparison:",
        ]
    )
    for name, info in report["cleaned_candidates"].items():
        tl = info["token_length"]
        lines.append(
            f"  [{name}] count={info['count']:,} | mean_tok={tl['mean']:.1f} | "
            f"p50={tl['p50']:.0f} | p95={tl['p95']:.0f} | max={tl['max']} | "
            f"generic_sys={info['generic_sys_replaced']} ({info['generic_sys_pct']:.1f}%) -> {info['path']}"
        )
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Audit SFT JSONL dataset and produce cleaned Stage C-KL candidates.")
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    p.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    p.add_argument("--report-out", type=Path, default=DEFAULT_REPORT_OUT)
    p.add_argument("--write-clean-out", type=Path, default=None, help="Write single custom cleaned JSONL to this path.")
    p.add_argument("--max-seq-len", type=int, default=None, help="Optional token length cap when using --write-clean-out.")
    p.add_argument("--clean-full-out", type=Path, default=DEFAULT_CLEAN_FULL_OUT)
    p.add_argument("--clean-compact-out", type=Path, default=DEFAULT_CLEAN_COMPACT_OUT)
    p.add_argument("--compact-max-tokens", type=int, default=2048)
    p.add_argument("--generic-sys-prob", type=float, default=0.20)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = run_audit(
        input_path=args.input,
        tokenizer_path=args.tokenizer,
        report_out=args.report_out,
        write_clean_out=args.write_clean_out,
        max_seq_len=args.max_seq_len,
        clean_full_out=args.clean_full_out,
        clean_compact_out=args.clean_compact_out,
        compact_max_tokens=args.compact_max_tokens,
        generic_sys_prob=args.generic_sys_prob,
        seed=args.seed,
    )
    print(format_console_summary(report))
    print(f"\nSaved audit report: {args.report_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
