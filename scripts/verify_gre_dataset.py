#!/usr/bin/env python3
"""Deterministic Transfer/GRE Dataset Verifier & Tier 2 PKM Fact-KB Converter.

Reads raw teacher JSONL output from `scripts/generate_teacher_data.py --track en_gre_qwen3`
and deterministically validates and filters every item on:
  1. JSON parseability & strict schema completeness.
  2. Choice integrity: 4 to 5 non-empty, pairwise distinct choices (label-stripped dedup).
  3. Answer key validity: single unambiguous answer_index / answer_letter within [0..N-1]
     with exact index-letter agreement when both are provided.
  4. Explanation quality: minimum Korean & English character lengths, Hangul/Latin presence,
     placeholder rejection, and lexical diversity (anti-degeneracy) checks.
  5. Scalable near-duplicate filtering: exact normalized hash + inverted-index word-shingle
     Jaccard similarity (`>= --dedup-threshold`).

Outputs:
  - `verified_gre_sft.jsonl`: Clean bilingual SFT chat dialogues (`messages` format).
  - `verified_gre_pkm_kb.jsonl`: Deduplicated Entity-Attribute-Value Fact-KB records
    100% compatible with `scripts/prepare_fact_kb.py` & `scripts/eval_fact_kb.py`
    (`query_id`, `fact_id`, `entity`, `attribute`, `prompt_text`, `target_text`,
     `prompt_ids`, `target_ids`, `templates`, `metadata`).
  - `rejected_gre.jsonl`: Audit trail of rejected items with exact rejection reason codes.
  - `verification_report.json`: Pass/reject statistics, PKM stats, and optional recalibrated
    48K tokenization + Hot-4K / Hot-3072 hit-rate telemetry.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from analyze_tokenizers import load_hf_tokenizer

ALLOWED_QUESTION_TYPES = {
    "text_completion",
    "sentence_equivalence",
    "logical_reading",
    "reading_comprehension",
    "vocabulary",
}

LETTERS = ("A", "B", "C", "D", "E")

PLACEHOLDER_PATTERNS = (
    "todo",
    "tbd",
    "n/a",
    "placeholder",
    "explanation here",
    "insert explanation",
    "lorem ipsum",
    "sample answer",
)

SFT_SYSTEM_PROMPT = (
    "당신은 편입·GRE 영어 논리 독해 및 고급 어휘 전문 튜터입니다. "
    "주어진 문제의 정답을 명확히 제시하고, 한국어와 영어로 핵심 논리 근거와 주요 어휘 뉘앙스를 해설하세요."
)


def _extract_json_object(rec: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """Extract and parse GRE JSON object from either `parsed_json` or `raw_response`."""
    raw = rec.get("raw_response")
    parsed = rec.get("parsed_json")

    if isinstance(parsed, dict):
        # If raw_response is also present and obviously broken JSON, trust raw_response check
        if isinstance(raw, str) and raw.strip():
            try:
                _ = _loads_json_strict_or_fenced(raw)
            except ValueError:
                return None, "invalid_json"
        return parsed, None

    if isinstance(raw, str):
        try:
            obj = _loads_json_strict_or_fenced(raw)
            return obj, None
        except ValueError:
            return None, "invalid_json"

    # Support direct raw GRE objects passed without teacher wrapper
    if "question" in rec and "choices" in rec:
        return rec, None

    return None, "invalid_json"


def _loads_json_strict_or_fenced(raw_text: str) -> dict[str, Any]:
    s = raw_text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        obj = json.loads(s)
    except json.JSONDecodeError as exc:
        raise ValueError(f"JSON decode error: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError("Top-level JSON value must be an object.")
    return obj


def _strip_choice_label(choice: str) -> str:
    s = choice.strip()
    # Strip prefixes like "A. ", "(A) ", "A) ", "1. ", "1) "
    s = re.sub(r"^(?:\([A-Ea-e1-5]\)|[A-Ea-e1-5][.):])\s*", "", s)
    return s.strip()


def _normalize_text(text: str) -> str:
    s = text.lower()
    s = re.sub(r"[^a-z0-9\uac00-\ud7a3\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _has_hangul(text: str) -> bool:
    return any("\uac00" <= ch <= "\ud7a3" for ch in text)


def _has_latin_letters(text: str) -> bool:
    return any(("a" <= ch <= "z") or ("A" <= ch <= "Z") for ch in text)


def _is_degenerate_text(text: str) -> bool:
    low = text.lower()
    for pat in PLACEHOLDER_PATTERNS:
        if pat in low:
            return True
    words = re.findall(r"[a-zA-Z0-9\uac00-\ud7a3]+", low)
    if len(words) < 5:
        return True
    if len(words) >= 10:
        counts = Counter(words)
        unique_ratio = len(counts) / len(words)
        max_freq_ratio = counts.most_common(1)[0][1] / len(words)
        if unique_ratio < 0.35 or max_freq_ratio > 0.40:
            return True
    return False


def _resolve_answer_key(obj: dict[str, Any], num_choices: int) -> tuple[int | None, str | None, str | None]:
    """Return `(answer_index, answer_letter, error_code)` enforcing single unambiguous key."""
    valid_letters = LETTERS[:num_choices]
    raw_idx = obj.get("answer_index")
    raw_let = obj.get("answer_letter")

    idx_val: int | None = None
    let_idx: int | None = None

    if raw_idx is not None:
        if isinstance(raw_idx, bool) or not isinstance(raw_idx, int):
            return None, None, "invalid_answer_index_type"
        if not (0 <= raw_idx < num_choices):
            return None, None, "answer_index_out_of_range"
        idx_val = raw_idx

    if raw_let is not None:
        if not isinstance(raw_let, str):
            return None, None, "invalid_answer_letter_type"
        cleaned = raw_let.strip().upper().rstrip(".")
        if len(cleaned) != 1 or cleaned not in valid_letters:
            # Catches multi-key ("A, B", "AB") and out-of-range ("F", "Z")
            return None, None, "invalid_or_ambiguous_answer_letter"
        let_idx = valid_letters.index(cleaned)

    if idx_val is None and let_idx is None:
        return None, None, "missing_answer_key"

    if idx_val is not None and let_idx is not None and idx_val != let_idx:
        return None, None, "answer_key_mismatch"

    final_idx = idx_val if idx_val is not None else let_idx
    assert final_idx is not None
    return final_idx, valid_letters[final_idx], None


def _shingles(norm_text: str, k: int = 3) -> set[str]:
    words = norm_text.split()
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


class NearDuplicateIndex:
    """Scalable O(N) deterministic near-duplicate detector using exact hash + inverted 3-gram index."""

    def __init__(self, threshold: float = 0.75) -> None:
        self.threshold = threshold
        self._exact_hashes: dict[str, str] = {}
        self._doc_shingles: dict[str, set[str]] = {}
        self._doc_words: dict[str, set[str]] = {}
        self._inverted: dict[str, list[str]] = defaultdict(list)

    def check_and_add(self, sample_id: str, combined_text: str) -> tuple[bool, str | None, float]:
        """Return `(is_dup, matched_id, similarity)`. Adds to index only if NOT duplicate."""
        norm = _normalize_text(combined_text)
        h = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        if h in self._exact_hashes:
            return True, self._exact_hashes[h], 1.0

        sh = _shingles(norm, k=3)
        ws = set(norm.split())
        candidates: Counter[str] = Counter()
        for gram in sh:
            for prev_id in self._inverted.get(gram, ()):
                candidates[prev_id] += 1

        best_id: str | None = None
        best_sim = 0.0
        for prev_id, shared_sh in candidates.items():
            prev_sh = self._doc_shingles[prev_id]
            union_sh = len(sh) + len(prev_sh) - shared_sh
            sim_sh = shared_sh / max(union_sh, 1)

            prev_ws = self._doc_words[prev_id]
            inter_w = len(ws & prev_ws)
            union_w = len(ws | prev_ws)
            sim_w = inter_w / max(union_w, 1)

            # High shingle overlap OR very high blended overlap flags near-duplicates reliably
            sim = max(sim_sh, 0.5 * (sim_sh + sim_w))
            if sim > best_sim:
                best_sim = sim
                best_id = prev_id

        if best_id is not None and best_sim >= self.threshold:
            return True, best_id, round(best_sim, 4)

        self._exact_hashes[h] = sample_id
        self._doc_shingles[sample_id] = sh
        self._doc_words[sample_id] = ws
        for gram in sh:
            self._inverted[gram].append(sample_id)
        return False, None, round(best_sim, 4)


def validate_gre_record(
    rec: dict[str, Any],
    dedup_index: NearDuplicateIndex,
    min_exp_ko_chars: int = 40,
    min_exp_en_chars: int = 40,
) -> tuple[dict[str, Any] | None, list[str], dict[str, Any]]:
    """Deterministically validate a single GRE teacher record.

    Returns `(normalized_item_or_None, rejection_reasons, extra_meta)`.
    """
    sample_id = str(rec.get("sample_id") or f"anon_{hash(json.dumps(rec, sort_keys=True)) & 0xFFFF:04x}")
    obj, parse_err = _extract_json_object(rec)
    if obj is None:
        return None, [parse_err or "invalid_json"], {}

    reasons: list[str] = []

    qtype = obj.get("question_type")
    if not isinstance(qtype, str) or qtype.strip().lower() not in ALLOWED_QUESTION_TYPES:
        reasons.append("invalid_question_type")
    else:
        qtype = qtype.strip().lower()

    passage = obj.get("passage", "")
    if passage is None:
        passage = ""
    if not isinstance(passage, str):
        reasons.append("invalid_passage_type")
        passage = ""
    passage = passage.strip()

    question = obj.get("question")
    if not isinstance(question, str) or len(question.strip()) < 20:
        reasons.append("invalid_or_short_question")
        question = ""
    else:
        question = question.strip()

    combined_stem = f"{passage} {question}".strip()
    if len(combined_stem) < 35 and "invalid_or_short_question" not in reasons:
        reasons.append("stem_too_short")

    # Validate 4~5 deduplicated choices
    raw_choices = obj.get("choices")
    clean_choices: list[str] = []
    if not isinstance(raw_choices, list) or not (4 <= len(raw_choices) <= 5):
        reasons.append("invalid_choice_count")
    else:
        seen_norm_choices: set[str] = set()
        for idx, ch in enumerate(raw_choices):
            if not isinstance(ch, str):
                reasons.append("invalid_choice_type")
                continue
            body = _strip_choice_label(ch)
            norm_body = _normalize_text(body)
            if len(body) < 2 or norm_body in PLACEHOLDER_PATTERNS:
                reasons.append("empty_or_placeholder_choice")
                continue
            if norm_body in seen_norm_choices:
                reasons.append("duplicate_choices")
                continue
            seen_norm_choices.add(norm_body)
            clean_choices.append(f"{LETTERS[idx]}. {body}")

    # Validate single unambiguous answer key
    ans_idx: int | None = None
    ans_let: str | None = None
    if isinstance(raw_choices, list) and (4 <= len(raw_choices) <= 5):
        ans_idx, ans_let, key_err = _resolve_answer_key(obj, len(raw_choices))
        if key_err is not None:
            reasons.append(key_err)

    # Validate Korean + English explanations
    exp_ko = obj.get("explanation_ko")
    exp_en = obj.get("explanation_en")
    if not isinstance(exp_ko, str) or len(exp_ko.strip()) < min_exp_ko_chars:
        reasons.append("short_or_missing_explanation_ko")
    else:
        exp_ko = exp_ko.strip()
        if not _has_hangul(exp_ko):
            reasons.append("explanation_ko_missing_hangul")
        if _is_degenerate_text(exp_ko):
            reasons.append("degenerate_explanation_ko")

    if not isinstance(exp_en, str) or len(exp_en.strip()) < min_exp_en_chars:
        reasons.append("short_or_missing_explanation_en")
    else:
        exp_en = exp_en.strip()
        if not _has_latin_letters(exp_en):
            reasons.append("explanation_en_missing_english")
        if _is_degenerate_text(exp_en):
            reasons.append("degenerate_explanation_en")

    # Validate vocab_pairs structure (if present, clean valid entries)
    raw_vp = obj.get("vocab_pairs", [])
    clean_vp: list[dict[str, Any]] = []
    if not isinstance(raw_vp, list):
        reasons.append("invalid_vocab_pairs_type")
    else:
        for vp in raw_vp:
            if not isinstance(vp, dict):
                continue
            word = str(vp.get("word", "")).strip()
            gloss = str(vp.get("korean_gloss", "")).strip()
            syns = [str(x).strip() for x in (vp.get("synonyms") or []) if str(x).strip()]
            ants = [str(x).strip() for x in (vp.get("antonyms") or []) if str(x).strip()]
            nuance = str(vp.get("nuance_note", "")).strip()
            example = str(vp.get("example_sentence", "")).strip()
            pos = str(vp.get("pos", "")).strip()
            if len(word) >= 2 and (gloss or syns or nuance):
                clean_vp.append(
                    {
                        "word": word,
                        "pos": pos,
                        "korean_gloss": gloss,
                        "synonyms": syns,
                        "antonyms": ants,
                        "nuance_note": nuance,
                        "example_sentence": example,
                    }
                )

    # Deduplicate reasons while preserving deterministic order
    reasons = list(dict.fromkeys(reasons))
    if reasons:
        return None, reasons, {}

    # Near-duplicate check (only run on structurally valid items so defective items never pollute index)
    is_dup, matched_id, sim = dedup_index.check_and_add(sample_id, combined_stem)
    if is_dup:
        return None, ["near_duplicate"], {"duplicate_of": matched_id, "similarity": sim}

    assert ans_idx is not None and ans_let is not None
    assert isinstance(exp_ko, str) and isinstance(exp_en, str)
    normalized = {
        "sample_id": sample_id,
        "question_type": qtype,
        "passage": passage,
        "question": question,
        "choices": clean_choices,
        "answer_index": ans_idx,
        "answer_letter": ans_let,
        "explanation_ko": exp_ko,
        "explanation_en": exp_en,
        "vocab_pairs": clean_vp,
    }
    return normalized, [], {}


def format_sft_record(item: dict[str, Any]) -> dict[str, Any]:
    """Convert a verified GRE item into clean bilingual SFT chat format."""
    user_parts = []
    if item["passage"]:
        user_parts.append(f"[Passage]\n{item['passage']}")
    user_parts.append(f"[Question ({item['question_type']})]\n{item['question']}")
    user_parts.append("[Choices]\n" + "\n".join(item["choices"]))
    user_parts.append("정답을 고르고 한국어·영어 해설과 핵심 어휘 뉘앙스를 정리해 주세요.")
    user_content = "\n\n".join(user_parts)

    vocab_lines = []
    for vp in item["vocab_pairs"]:
        syn_str = ", ".join(vp["synonyms"]) if vp["synonyms"] else "-"
        ant_str = ", ".join(vp["antonyms"]) if vp["antonyms"] else "-"
        vocab_lines.append(
            f"- **{vp['word']}** ({vp['pos']}): {vp['korean_gloss']} | "
            f"유의어: {syn_str} | 반의어: {ant_str} | 뉘앙스: {vp['nuance_note']}"
        )
    vocab_block = ("\n\n[핵심 어휘 및 뉘앙스]\n" + "\n".join(vocab_lines)) if vocab_lines else ""

    assistant_content = (
        f"**정답: {item['answer_letter']} ({item['choices'][item['answer_index']]})**\n\n"
        f"[한국어 해설]\n{item['explanation_ko']}\n\n"
        f"[English Explanation]\n{item['explanation_en']}"
        f"{vocab_block}"
    )

    return {
        "sample_id": item["sample_id"],
        "track": "verified_gre_sft",
        "question_type": item["question_type"],
        "answer_index": item["answer_index"],
        "answer_letter": item["answer_letter"],
        "vocab_count": len(item["vocab_pairs"]),
        "messages": [
            {"role": "system", "content": SFT_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ],
    }


def _build_pkm_templates(entity: str, attr: str, target_text: str, vp: dict[str, Any]) -> list[str]:
    """Build 4 paraphrased Fact-KB templates mirroring `scripts/prepare_fact_kb.py`."""
    syn_s = ", ".join(vp["synonyms"]) if vp["synonyms"] else "none"
    ant_s = ", ".join(vp["antonyms"]) if vp["antonyms"] else "none"
    tpl0 = (
        f"{entity} | pos={vp['pos'] or 'term'} | korean_gloss={vp['korean_gloss']} "
        f"| synonyms={syn_s} | antonyms={ant_s}."
    )
    tpl1 = f"GRE vocabulary entry {entity} specifies a {attr} of {target_text} in the bilingual lexicon."
    tpl2 = f"Lexicon record: the {attr} associated with {entity} is {target_text}."
    tpl3 = f"What is the {attr} of {entity}? Answer: {target_text}"
    return [tpl0, tpl1, tpl2, tpl3]


def build_pkm_kb_records(
    verified_items: list[dict[str, Any]],
    tokenizer: Any | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract deduplicated Entity-Attribute-Value PKM Fact-KB records compatible with `prepare_fact_kb.py`."""
    entity_to_fact_id: dict[str, int] = {}
    facts_catalog: list[dict[str, Any]] = []
    seen_entity_attr: set[tuple[str, str]] = set()
    pkm_records: list[dict[str, Any]] = []

    def _encode_ids(text: str) -> list[int]:
        if tokenizer is None:
            # Deterministic UTF-8 byte fallback IDs when tokenizer is omitted
            return [int(b) for b in text.encode("utf-8")]
        return [int(i) for i in tokenizer.encode(text, add_special_tokens=False).ids]

    for item in verified_items:
        src_sid = item["sample_id"]
        for vp in item["vocab_pairs"]:
            entity = vp["word"].strip()
            ekey = entity.lower()
            if ekey not in entity_to_fact_id:
                fid = len(entity_to_fact_id)
                entity_to_fact_id[ekey] = fid
                facts_catalog.append(
                    {
                        "fact_id": fid,
                        "entity": entity,
                        "pos": vp["pos"],
                        "korean_gloss": vp["korean_gloss"],
                        "synonyms": vp["synonyms"],
                        "antonyms": vp["antonyms"],
                        "nuance_note": vp["nuance_note"],
                        "example_sentence": vp["example_sentence"],
                        "source_sample_id": src_sid,
                    }
                )
            fid = entity_to_fact_id[ekey]

            attr_pairs: list[tuple[str, str]] = []
            if vp["korean_gloss"]:
                attr_pairs.append(("korean_gloss", vp["korean_gloss"]))
            if vp["synonyms"]:
                attr_pairs.append(("synonyms", ", ".join(vp["synonyms"])))
            if vp["antonyms"]:
                attr_pairs.append(("antonyms", ", ".join(vp["antonyms"])))
            if vp["nuance_note"]:
                attr_pairs.append(("nuance", vp["nuance_note"]))

            for attr, target_text in attr_pairs:
                if (ekey, attr) in seen_entity_attr:
                    continue
                seen_entity_attr.add((ekey, attr))

                prompt_text = f"What is the {attr} of {entity}? Answer:"
                prompt_ids = _encode_ids(prompt_text)
                # Leading space matches `prepare_fact_kb.py` tiktoken target convention
                target_ids = _encode_ids(" " + target_text)
                if not target_ids:
                    continue

                pkm_records.append(
                    {
                        "query_id": len(pkm_records),
                        "fact_id": fid,
                        "entity": entity,
                        "attribute": attr,
                        "prompt_ids": prompt_ids,
                        "target_ids": target_ids,
                        "prompt_text": prompt_text,
                        "target_text": target_text,
                        "templates": _build_pkm_templates(entity, attr, target_text, vp),
                        "source_sample_id": src_sid,
                        "metadata": {
                            "pos": vp["pos"],
                            "synonyms": vp["synonyms"],
                            "antonyms": vp["antonyms"],
                            "nuance_note": vp["nuance_note"],
                            "example_sentence": vp["example_sentence"],
                        },
                    }
                )

    return pkm_records, facts_catalog


def _emit_fact_kb_memmaps(
    out_dir: Path,
    pkm_records: list[dict[str, Any]],
    facts_catalog: list[dict[str, Any]],
    tokenizer: Any,
    seed: int = 42,
) -> dict[str, Any]:
    """Optionally emit `train.bin`/`val.bin`/`queries.jsonl`/`facts.json`/`meta.json` for `prepare_fact_kb.py`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    vocab = tokenizer.get_vocab()
    eos_id = int(vocab.get("[|endofturn|]", vocab.get("[EOS]", 2)))
    all_template_seqs: list[list[int]] = []
    for rec in pkm_records:
        for tpl in rec["templates"]:
            ids = [int(i) for i in tokenizer.encode(tpl, add_special_tokens=False).ids]
            ids.append(eos_id)
            all_template_seqs.append(ids)

    rng.shuffle(all_template_seqs)
    flat: list[int] = []
    for seq in all_template_seqs:
        flat.extend(seq)
    arr = np.asarray(flat, dtype=np.uint16)
    split_idx = max(1, int(len(arr) * 0.9))
    train_arr = arr[:split_idx]
    val_arr = arr[split_idx:] if split_idx < len(arr) else arr[: min(len(arr), 64)]

    for fname, sub in (("train.bin", train_arr), ("val.bin", val_arr)):
        mm = np.memmap(out_dir / fname, dtype=np.uint16, mode="w+", shape=(len(sub),))
        mm[:] = sub
        mm.flush()

    with open(out_dir / "queries.jsonl", "w", encoding="utf-8") as f:
        for rec in pkm_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(out_dir / "facts.json", "w", encoding="utf-8") as f:
        json.dump(facts_catalog, f, indent=2, ensure_ascii=False)

    meta = {
        "tokenizer": "pruned_exaone4_48k_recal",
        "eos_token_id": eos_id,
        "vocab_size": int(max(vocab.values()) + 1) if vocab else int(tokenizer.get_vocab_size()),
        "dtype": "uint16",
        "seed": seed,
        "num_facts": len(facts_catalog),
        "num_queries": len(pkm_records),
        "train_tokens": int(len(train_arr)),
        "val_tokens": int(len(val_arr)),
    }
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return meta


def measure_jsonl_token_stats(
    records: list[dict[str, Any]],
    tokenizer: Any,
    hot_4k: int = 4096,
    hot_3072: int = 3072,
) -> dict[str, Any]:
    """Compute token volume, lossless round-trip, and Hot-4K / Hot-3072 hit rates on JSONL records."""
    total_tokens = 0
    hot_4k_hits = 0
    hot_3072_hits = 0
    lossless_ok = True
    n_texts = 0

    for rec in records:
        texts: list[str] = []
        if "messages" in rec and isinstance(rec["messages"], list):
            for m in rec["messages"]:
                if isinstance(m, dict) and isinstance(m.get("content"), str):
                    texts.append(m["content"])
        elif "templates" in rec and isinstance(rec["templates"], list):
            texts.extend(str(t) for t in rec["templates"])
        elif "prompt_text" in rec and "target_text" in rec:
            texts.append(f"{rec['prompt_text']} {rec['target_text']}")

        for txt in texts:
            if not txt:
                continue
            enc = tokenizer.encode(txt, add_special_tokens=False)
            ids = [int(i) for i in enc.ids]
            dec = tokenizer.decode(ids, skip_special_tokens=False)
            if dec != txt:
                lossless_ok = False
            total_tokens += len(ids)
            hot_4k_hits += sum(1 for i in ids if i < hot_4k)
            hot_3072_hits += sum(1 for i in ids if i < hot_3072)
            n_texts += 1

    return {
        "num_records": len(records),
        "num_text_segments": n_texts,
        "total_tokens": total_tokens,
        "avg_tokens_per_record": round(total_tokens / max(len(records), 1), 2),
        "all_lossless_roundtrip": lossless_ok,
        "hot_4k_hit_pct": round(100.0 * hot_4k_hits / max(total_tokens, 1), 2),
        "hot_3072_hit_pct": round(100.0 * hot_3072_hits / max(total_tokens, 1), 2),
    }


def verify_gre_dataset(
    input_jsonl: Path,
    out_dir: Path,
    tokenizer_json: Path | None = None,
    min_exp_ko_chars: int = 40,
    min_exp_en_chars: int = 40,
    dedup_threshold: float = 0.75,
    extra_sft_jsonl: list[Path] | None = None,
    emit_fact_kb_dir: Path | None = None,
) -> dict[str, Any]:
    """Run deterministic GRE verification & PKM KB conversion pipeline."""
    if not input_jsonl.exists():
        raise FileNotFoundError(f"Input GRE JSONL not found: {input_jsonl}")

    tok = load_hf_tokenizer(tokenizer_json) if (tokenizer_json is not None and tokenizer_json.exists()) else None
    dedup_index = NearDuplicateIndex(threshold=dedup_threshold)

    total_input = 0
    verified_items: list[dict[str, Any]] = []
    rejected_records: list[dict[str, Any]] = []
    reason_counts: Counter[str] = Counter()

    with open(input_jsonl, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            s = line.strip()
            if not s:
                continue
            total_input += 1
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                reason_counts["corrupt_jsonl_line"] += 1
                rejected_records.append(
                    {"sample_id": f"line_{line_no}", "reasons": ["corrupt_jsonl_line"], "raw_line": s[:200]}
                )
                continue

            if not isinstance(rec, dict):
                reason_counts["non_dict_jsonl_line"] += 1
                rejected_records.append(
                    {"sample_id": f"line_{line_no}", "reasons": ["non_dict_jsonl_line"]}
                )
                continue

            norm_item, reasons, extra = validate_gre_record(
                rec,
                dedup_index=dedup_index,
                min_exp_ko_chars=min_exp_ko_chars,
                min_exp_en_chars=min_exp_en_chars,
            )
            if norm_item is not None:
                verified_items.append(norm_item)
            else:
                for r in reasons:
                    reason_counts[r] += 1
                rej = {
                    "sample_id": rec.get("sample_id", f"line_{line_no}"),
                    "reasons": reasons,
                }
                if "mock_defect_tag" in rec:
                    rej["mock_defect_tag"] = rec["mock_defect_tag"]
                rej.update(extra)
                rejected_records.append(rej)

    sft_records = [format_sft_record(it) for it in verified_items]
    pkm_records, facts_catalog = build_pkm_kb_records(verified_items, tokenizer=tok)

    out_dir.mkdir(parents=True, exist_ok=True)
    sft_path = out_dir / "verified_gre_sft.jsonl"
    pkm_path = out_dir / "verified_gre_pkm_kb.jsonl"
    rej_path = out_dir / "rejected_gre.jsonl"
    report_path = out_dir / "verification_report.json"

    with open(sft_path, "w", encoding="utf-8") as f:
        for rec in sft_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with open(pkm_path, "w", encoding="utf-8") as f:
        for rec in pkm_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with open(rej_path, "w", encoding="utf-8") as f:
        for rec in rejected_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    fact_kb_meta: dict[str, Any] | None = None
    if emit_fact_kb_dir is not None and tok is not None and pkm_records:
        fact_kb_meta = _emit_fact_kb_memmaps(emit_fact_kb_dir, pkm_records, facts_catalog, tok)

    token_stats: dict[str, Any] = {}
    if tok is not None:
        token_stats["verified_gre_sft"] = measure_jsonl_token_stats(sft_records, tok)
        token_stats["verified_gre_pkm_kb"] = measure_jsonl_token_stats(pkm_records, tok)
        if extra_sft_jsonl:
            for extra_path in extra_sft_jsonl:
                if extra_path.exists():
                    extra_recs = [
                        json.loads(ln)
                        for ln in extra_path.read_text(encoding="utf-8").splitlines()
                        if ln.strip()
                    ]
                    token_stats[extra_path.stem] = measure_jsonl_token_stats(extra_recs, tok)

    report: dict[str, Any] = {
        "input_jsonl": str(input_jsonl),
        "tokenizer": str(tokenizer_json) if tokenizer_json else None,
        "outputs": {
            "verified_gre_sft": str(sft_path),
            "verified_gre_pkm_kb": str(pkm_path),
            "rejected_gre": str(rej_path),
        },
        "total_input": total_input,
        "passed": len(verified_items),
        "rejected": len(rejected_records),
        "pass_rate_pct": round(100.0 * len(verified_items) / max(total_input, 1), 2),
        "rejection_reasons": dict(reason_counts),
        "question_type_distribution": dict(Counter(it["question_type"] for it in verified_items)),
        "pkm_kb_summary": {
            "total_eav_records": len(pkm_records),
            "unique_vocab_entities": len(facts_catalog),
            "attribute_distribution": dict(Counter(r["attribute"] for r in pkm_records)),
        },
        "tokenization_stats": token_stats,
        "fact_kb_memmap_meta": fact_kb_meta,
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    return report


def parse_args() -> argparse.Namespace:
    default_recal_tok = ROOT / "runs" / "v03_prep" / "pruned_exaone4_48k_recal" / "pruned_tokenizer.json"
    default_orig_tok = ROOT / "runs" / "v03_prep" / "pruned_exaone4_48k" / "pruned_tokenizer.json"
    default_tok = default_recal_tok if default_recal_tok.exists() else default_orig_tok

    p = argparse.ArgumentParser(
        description="Deterministically verify GRE JSONL and export SFT + Tier 2 PKM Fact-KB JSONL."
    )
    p.add_argument("--in-jsonl", type=Path, required=True, help="Raw GRE JSONL from generate_teacher_data.py.")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for verified SFT & PKM KB files.")
    p.add_argument(
        "--tokenizer",
        type=Path,
        default=default_tok,
        help="Path to recalibrated 48K `pruned_tokenizer.json` for PKM IDs & Hot-4K stats.",
    )
    p.add_argument("--min-exp-ko-chars", type=int, default=40)
    p.add_argument("--min-exp-en-chars", type=int, default=40)
    p.add_argument("--dedup-threshold", type=float, default=0.75)
    p.add_argument(
        "--extra-sft-jsonl",
        type=Path,
        nargs="*",
        default=None,
        help="Optional additional JSONL files (e.g., ko_exaone45.jsonl) to include in Hot-4K token stats.",
    )
    p.add_argument(
        "--emit-fact-kb-dir",
        type=Path,
        default=None,
        help="Optional directory to also write prepare_fact_kb.py-compatible train.bin/val.bin/queries.jsonl.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    report = verify_gre_dataset(
        input_jsonl=args.in_jsonl,
        out_dir=args.out_dir,
        tokenizer_json=args.tokenizer,
        min_exp_ko_chars=args.min_exp_ko_chars,
        min_exp_en_chars=args.min_exp_en_chars,
        dedup_threshold=args.dedup_threshold,
        extra_sft_jsonl=args.extra_sft_jsonl,
        emit_fact_kb_dir=args.emit_fact_kb_dir,
    )
    print(
        f"[verify_gre_dataset] Input={report['total_input']} | "
        f"Passed={report['passed']} ({report['pass_rate_pct']:.1f}%) | "
        f"Rejected={report['rejected']} {report['rejection_reasons']}"
    )
    pkm = report["pkm_kb_summary"]
    print(
        f"[verify_gre_dataset] PKM Fact-KB: {pkm['total_eav_records']} EAV queries across "
        f"{pkm['unique_vocab_entities']} unique vocab entities ({pkm['attribute_distribution']})"
    )
    for name, ts in report.get("tokenization_stats", {}).items():
        print(
            f"  [TokStats:{name:<20}] records={ts['num_records']:>3} | "
            f"tokens={ts['total_tokens']:>6,} (avg {ts['avg_tokens_per_record']:.1f}/rec) | "
            f"lossless={ts['all_lossless_roundtrip']} | "
            f"Hot-4K={ts['hot_4k_hit_pct']:5.1f}% | Hot-3072={ts['hot_3072_hit_pct']:5.1f}%"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
