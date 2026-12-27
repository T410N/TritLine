"""Milestone M4 automated verification tests:
1. Hot-4K / Hot-3072 recalibration exact 49,152 vocab-set equivalence, exact merge
   invariance, `vocab_map.json` composition integrity, and Korean Hot-4K improvement.
2. 4-domain 100% lossless round-trip + C++20 `main_verify --tokenizer` 100% exact parity
   on `runs/v03_prep/pruned_exaone4_48k_recal/vocab.bin`.
3. `scripts/generate_teacher_data.py` `--mock` extraction across all 3 tracks
   (`ko_exaone45`, `en_gre_qwen3`, `code_future`) + crash-safe JSONL ID resume.
4. `scripts/verify_gre_dataset.py` deterministic valid vs defective filtering across all
   failure modes (malformed JSON, choice count/dup, answer key range/mismatch/ambiguous,
   short/degenerate/wrong-language explanations, exact & near-duplicate detection).
5. Tier 2 PKM Fact-KB (`verified_gre_pkm_kb.jsonl`) 100% schema & tokenization compatibility
   with `scripts/prepare_fact_kb.py` and `scripts/eval_fact_kb.py` (`load_queries` +
   `evaluate_fact_kb`).
6. End-to-End `--mock` pipeline verification (`generate_teacher_data.py --mock` ->
   `verify_gre_dataset.py` -> recalibrated 48K tokenization & Hot-4K telemetry).
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from analyze_tokenizers import BENCHMARK_DOMAINS, load_hf_tokenizer
from eval_fact_kb import evaluate_fact_kb, load_queries
from export_tokenizer_bin import build_parity_cases
from generate_teacher_data import GRE_MOCK_BANK, run_extraction
from minicore.config import MiniCoreConfig
from minicore.model import CPUNativeLM
from verify_gre_dataset import NearDuplicateIndex, validate_gre_record, verify_gre_dataset

ORIG_DIR = ROOT / "runs" / "v03_prep" / "pruned_exaone4_48k"
RECAL_DIR = ROOT / "runs" / "v03_prep" / "pruned_exaone4_48k_recal"
RECAL_REPORT = ROOT / "runs" / "v03_prep" / "hot_recalibration_report.json"
MAIN_VERIFY = ROOT / "runtime" / "build" / "main_verify"


def test_recalibrated_vocab_exact_set_equivalence_and_map_consistency() -> None:
    """Recalibration MUST preserve exact 49,152 token set, exact merges, and valid 102K map."""
    assert (ORIG_DIR / "pruned_tokenizer.json").exists()
    assert (RECAL_DIR / "pruned_tokenizer.json").exists()
    assert (RECAL_DIR / "vocab_map.json").exists()
    assert RECAL_REPORT.exists()

    orig_tok_data = json.loads((ORIG_DIR / "pruned_tokenizer.json").read_text(encoding="utf-8"))
    recal_tok_data = json.loads((RECAL_DIR / "pruned_tokenizer.json").read_text(encoding="utf-8"))
    orig_vmap = json.loads((ORIG_DIR / "vocab_map.json").read_text(encoding="utf-8"))
    recal_vmap = json.loads((RECAL_DIR / "vocab_map.json").read_text(encoding="utf-8"))
    report = json.loads(RECAL_REPORT.read_text(encoding="utf-8"))

    orig_vocab: dict[str, int] = orig_tok_data["model"]["vocab"]
    recal_vocab: dict[str, int] = recal_tok_data["model"]["vocab"]

    # 1. Exact 49,152 vocabulary set equality (zero additions, zero deletions)
    assert len(orig_vocab) == 49152
    assert len(recal_vocab) == 49152
    assert set(orig_vocab.keys()) == set(recal_vocab.keys())
    assert set(recal_vocab.values()) == set(range(49152))

    # 2. Exact added_tokens content & special-flag equality
    orig_added = {(t["content"], bool(t.get("special", False))) for t in orig_tok_data["added_tokens"]}
    recal_added = {(t["content"], bool(t.get("special", False))) for t in recal_tok_data["added_tokens"]}
    assert orig_added == recal_added

    # 3. Exact BPE merge list equality (bit-for-bit same merge rules & order)
    assert orig_tok_data["model"]["merges"] == recal_tok_data["model"]["merges"]
    assert len(recal_tok_data["model"]["merges"]) == 48534

    # 4. Exact vocab_map composition back to original EXAONE-4.0 102K IDs
    orig_n2o = orig_vmap["new_to_old"]
    recal_n2o = recal_vmap["new_to_old"]
    assert len(recal_n2o) == 49152
    assert set(orig_n2o) == set(recal_n2o)
    for piece, orig_id in orig_vocab.items():
        recal_id = recal_vocab[piece]
        assert orig_n2o[orig_id] == recal_n2o[recal_id], f"102K map mismatch for {piece!r}"
        assert recal_vmap["old_to_new"][str(recal_n2o[recal_id])] == recal_id

    # 5. Report verifies substantial Korean & Core-3-Domain Hot-4K uplift
    ko_row = report["standard_4domain_comparison"]["korean_tech_chat"]
    assert ko_row["after_hot_4k_pct"] > ko_row["before_hot_4k_pct"] + 10.0
    assert report["standard_core_3domain_summary"]["after_hot_4k_pct"] > (
        report["standard_core_3domain_summary"]["before_hot_4k_pct"] + 8.0
    )
    assert report["exact_vocab_set_identical"] is True
    assert report["all_lossless_roundtrip"] is True


def test_recalibrated_tokenizer_lossless_roundtrip_and_cpp_parity() -> None:
    """Verify 100% lossless round-trip, segmentation invariance, and C++ vocab.bin parity."""
    orig_tok = load_hf_tokenizer(ORIG_DIR / "pruned_tokenizer.json")
    recal_tok = load_hf_tokenizer(RECAL_DIR / "pruned_tokenizer.json")

    orig_vocab = json.loads((ORIG_DIR / "pruned_tokenizer.json").read_text(encoding="utf-8"))["model"]["vocab"]
    recal_vocab = json.loads((RECAL_DIR / "pruned_tokenizer.json").read_text(encoding="utf-8"))["model"]["vocab"]
    prev_to_recal = {orig_id: recal_vocab[piece] for piece, orig_id in orig_vocab.items()}

    all_cases = {
        **BENCHMARK_DOMAINS,
        **dict(build_parity_cases()),
        "edge_unicode_math": "∑_{i=0}^{N-1} α_i · x_i ≈ 3.14159 — 日本語テスト & 🚀🔥 CPU-Native 1.58-bit!",
    }
    for name, text in all_cases.items():
        orig_ids = [int(i) for i in orig_tok.encode(text, add_special_tokens=False).ids]
        recal_ids = [int(i) for i in recal_tok.encode(text, add_special_tokens=False).ids]
        assert recal_ids == [prev_to_recal[i] for i in orig_ids], f"Segmentation drifted on {name}"
        assert recal_tok.decode(recal_ids, skip_special_tokens=False) == text, f"Lossless failed on {name}"

    # C++20 runtime/build/main_verify --tokenizer parity gate on recalibrated vocab.bin
    assert MAIN_VERIFY.exists(), f"Missing {MAIN_VERIFY}"
    recal_bin = RECAL_DIR / "vocab.bin"
    recal_fix = RECAL_DIR / "tokenizer_parity_fixture.bin"
    assert recal_bin.exists() and recal_fix.exists()

    res = subprocess.run(
        [str(MAIN_VERIFY), "--tokenizer", str(recal_bin), str(recal_fix)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "4/4 domains passed" in res.stdout
    assert "100.00% exact match" in res.stdout


def test_teacher_generator_mock_tracks_and_resume(tmp_path: Path) -> None:
    """Test --mock extraction across all 3 tracks plus crash-safe JSONL ID resume."""
    ko_out = tmp_path / "ko.jsonl"
    s1 = asyncio.run(
        run_extraction(
            track="ko_exaone45",
            out_path=ko_out,
            concurrency=4,
            max_samples=6,
            mock=True,
            seed=42,
            quiet=True,
        )
    )
    assert s1["generated_ok"] == 6 and s1["resumed_skipped"] == 0

    # Simulate an abrupt mid-line crash tail before resuming up to 10 samples
    with open(ko_out, "a", encoding="utf-8") as f:
        f.write('{"sample_id": "corrupted_partial_line\n')

    s2 = asyncio.run(
        run_extraction(
            track="ko_exaone45",
            out_path=ko_out,
            concurrency=4,
            max_samples=10,
            mock=True,
            seed=42,
            quiet=True,
        )
    )
    assert s2["resumed_skipped"] == 6
    assert s2["generated_ok"] == 4

    valid_lines = []
    for ln in ko_out.read_text(encoding="utf-8").splitlines():
        try:
            valid_lines.append(json.loads(ln))
        except json.JSONDecodeError:
            pass
    ids = [r["sample_id"] for r in valid_lines]
    assert len(ids) == 10 and len(set(ids)) == 10

    # Verify code_future extensible stub runs cleanly in --mock mode
    code_out = tmp_path / "code.jsonl"
    sc = asyncio.run(
        run_extraction(
            track="code_future",
            out_path=code_out,
            concurrency=2,
            max_samples=3,
            mock=True,
            seed=7,
            quiet=True,
        )
    )
    assert sc["generated_ok"] == 3 and sc["failed"] == 0


def test_gre_verifier_valid_and_defective_filtering() -> None:
    """Verify every valid item passes and every specific defect mode is cleanly rejected."""
    dedup = NearDuplicateIndex(threshold=0.75)

    # 1. Valid GRE items from bank pass cleanly
    v0, r0, _ = validate_gre_record(
        {"sample_id": "valid_0", "raw_response": json.dumps(GRE_MOCK_BANK[0], ensure_ascii=False)},
        dedup,
    )
    assert v0 is not None and r0 == []

    v1, r1, _ = validate_gre_record(
        {"sample_id": "valid_1", "raw_response": json.dumps(GRE_MOCK_BANK[1], ensure_ascii=False)},
        dedup,
    )
    assert v1 is not None and r1 == []

    # 2. Defective cases
    base = json.loads(json.dumps(GRE_MOCK_BANK[2]))

    def _check_rejected(sample_id: str, rec: dict, expected_reason: str) -> None:
        item, reasons, _ = validate_gre_record({"sample_id": sample_id, **rec}, dedup)
        assert item is None, f"{sample_id} unexpectedly passed!"
        assert expected_reason in reasons, f"{sample_id}: expected {expected_reason} in {reasons}"

    # Malformed JSON
    _check_rejected("bad_json", {"raw_response": '{"question_type": "text_completion", '}, "invalid_json")

    # Wrong choice count (3 choices and 6 choices)
    c3 = json.loads(json.dumps(base))
    c3["choices"] = ["A. one", "B. two", "C. three"]
    _check_rejected("bad_3choices", {"parsed_json": c3}, "invalid_choice_count")

    c6 = json.loads(json.dumps(base))
    c6["choices"] = ["A. one", "B. two", "C. three", "D. four", "E. five", "F. six"]
    _check_rejected("bad_6choices", {"parsed_json": c6}, "invalid_choice_count")

    # Duplicate choices (case/label-insensitive)
    dup_c = json.loads(json.dumps(base))
    dup_c["choices"] = ["A. Ephemeral", "B. ephemeral", "C. perennial", "D. immutable"]
    _check_rejected("bad_dup_choices", {"parsed_json": dup_c}, "duplicate_choices")

    # Out-of-range answer index
    oor = json.loads(json.dumps(base))
    oor["answer_index"] = 5
    oor.pop("answer_letter", None)
    _check_rejected("bad_oor_idx", {"parsed_json": oor}, "answer_index_out_of_range")

    # Mismatched answer_index vs answer_letter
    mis = json.loads(json.dumps(base))
    mis["answer_index"] = 1
    mis["answer_letter"] = "D"
    _check_rejected("bad_mismatch_key", {"parsed_json": mis}, "answer_key_mismatch")

    # Ambiguous multi-key answer letter
    amb = json.loads(json.dumps(base))
    amb.pop("answer_index", None)
    amb["answer_letter"] = "A, B"
    _check_rejected("bad_ambig_key", {"parsed_json": amb}, "invalid_or_ambiguous_answer_letter")

    # Too-short explanations
    short_e = json.loads(json.dumps(base))
    short_e["explanation_ko"] = "짧음"
    short_e["explanation_en"] = "Too short"
    _check_rejected("bad_short_exp", {"parsed_json": short_e}, "short_or_missing_explanation_ko")

    # Degenerate repetitive explanation
    deg = json.loads(json.dumps(base))
    deg["explanation_en"] = " ".join(["good"] * 25)
    _check_rejected("bad_deg_exp", {"parsed_json": deg}, "degenerate_explanation_en")

    # Missing Hangul in explanation_ko
    no_ko = json.loads(json.dumps(base))
    no_ko["explanation_ko"] = "This is purely English text mistakenly placed inside the Korean explanation field."
    _check_rejected("bad_no_hangul", {"parsed_json": no_ko}, "explanation_ko_missing_hangul")

    # Exact duplicate & near duplicate of valid_0
    _check_rejected("bad_exact_dup", {"parsed_json": GRE_MOCK_BANK[0]}, "near_duplicate")
    near_dup = json.loads(json.dumps(GRE_MOCK_BANK[0]))
    near_dup["question"] = near_dup["question"].replace("historians", "scholars")
    _check_rejected("bad_near_dup", {"parsed_json": near_dup}, "near_duplicate")


def test_gre_pkm_kb_compatibility_and_e2e_mock_pipeline(tmp_path: Path) -> None:
    """End-to-End --mock pipeline -> GRE verifier -> PKM Fact-KB compatibility & Hot-4K stats."""
    ko_jsonl = tmp_path / "ko_exaone45.jsonl"
    gre_raw = tmp_path / "en_gre_raw.jsonl"
    out_dir = tmp_path / "verified"
    kb_dir = tmp_path / "fact_kb_bin"

    asyncio.run(
        run_extraction(
            track="ko_exaone45",
            out_path=ko_jsonl,
            concurrency=4,
            max_samples=12,
            mock=True,
            seed=42,
            quiet=True,
        )
    )
    gre_stats = asyncio.run(
        run_extraction(
            track="en_gre_qwen3",
            out_path=gre_raw,
            concurrency=4,
            max_samples=24,
            mock=True,
            mock_bad_ratio=0.35,
            seed=42,
            quiet=True,
        )
    )
    assert gre_stats["generated_ok"] == 24
    assert gre_stats["mock_injected_defects"] >= 5

    recal_tok_path = RECAL_DIR / "pruned_tokenizer.json"
    report = verify_gre_dataset(
        input_jsonl=gre_raw,
        out_dir=out_dir,
        tokenizer_json=recal_tok_path,
        extra_sft_jsonl=[ko_jsonl],
        emit_fact_kb_dir=kb_dir,
    )

    assert report["total_input"] == 24
    assert report["passed"] >= 10
    assert report["rejected"] >= gre_stats["mock_injected_defects"]
    assert report["pkm_kb_summary"]["total_eav_records"] > 0
    assert report["pkm_kb_summary"]["unique_vocab_entities"] > 0

    # Verify recalibrated tokenization stats are 100% lossless with high Korean Hot-4K hit rate
    tok_stats = report["tokenization_stats"]
    assert tok_stats["verified_gre_sft"]["all_lossless_roundtrip"] is True
    assert tok_stats["verified_gre_pkm_kb"]["all_lossless_roundtrip"] is True
    assert tok_stats["ko_exaone45"]["all_lossless_roundtrip"] is True
    assert tok_stats["ko_exaone45"]["hot_4k_hit_pct"] >= 75.0

    # Verify Tier 2 PKM KB JSONL is directly loadable by `scripts/eval_fact_kb.py:load_queries`
    pkm_jsonl = out_dir / "verified_gre_pkm_kb.jsonl"
    queries = load_queries(pkm_jsonl)
    assert len(queries) == report["pkm_kb_summary"]["total_eav_records"]

    tok = load_hf_tokenizer(recal_tok_path)
    required_keys = {
        "query_id", "fact_id", "entity", "attribute",
        "prompt_ids", "target_ids", "prompt_text", "target_text", "templates",
    }
    for q in queries:
        assert required_keys.issubset(q.keys())
        assert isinstance(q["prompt_ids"], list) and len(q["prompt_ids"]) > 0
        assert isinstance(q["target_ids"], list) and len(q["target_ids"]) > 0
        assert all(0 <= tid < 49152 for tid in q["prompt_ids"] + q["target_ids"])
        assert len(q["templates"]) == 4
        assert tok.decode(q["prompt_ids"], skip_special_tokens=False) == q["prompt_text"]

    # Verify memmap artifacts emitted match `prepare_fact_kb.py` contract
    for fname in ("train.bin", "val.bin", "queries.jsonl", "facts.json", "meta.json"):
        assert (kb_dir / fname).exists(), f"Missing Fact-KB artifact {fname}"
    train_mm = np.memmap(kb_dir / "train.bin", dtype=np.uint16, mode="r")
    assert len(train_mm) > 0 and int(train_mm.max()) < 49152

    # Verify structural compatibility with `evaluate_fact_kb()` on a mini CPUNativeLM
    cfg = MiniCoreConfig.from_yaml(ROOT / "configs" / "tritline_v03_mini_dryrun.yaml")
    mini_model = CPUNativeLM(cfg).eval()
    mini_queries = [
        {
            **q,
            "prompt_ids": [tid % cfg.vocab_size for tid in q["prompt_ids"]],
            "target_ids": [tid % cfg.vocab_size for tid in q["target_ids"]],
        }
        for q in queries[:6]
    ]
    eval_res = evaluate_fact_kb(mini_model, mini_queries, device=torch.device("cpu"), batch_size=4)
    assert eval_res["num_queries"] == 6
    assert np.isfinite(eval_res["mean_target_log_prob"])
    assert np.isfinite(eval_res["target_ppl"])
