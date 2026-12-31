"""Unit tests for `scripts/audit_sft_data.py` and `scripts/eval_chat_suite.py`.

Verifies:
1. Healthy responses (with & without `<thought>`), EOS stop detection, telemetry parsing.
2. Unclosed `<thought>` detection (and resilience to unclosed ``` fences inside `<thought>`).
3. `c = c;` repetition loop collapse detection (5-gram >= 4 repeats) without false positives.
4. Foreign script leak detection (Hanja/Japanese/Vietnamese outside code blocks, exempt inside fenced code).
5. `eval_chat_suite.py` CLI defaults (`max_tokens=1024`, `temp=0.6`, `top_p=0.9`, `rep_penalty=1.1`, `seed=42`),
   `--sys-prompt-mode generic|track`, and Markdown table generation.
6. `audit_sft_data.py` defect detection and `--write-clean-out` / dual-candidate JSONL generation.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import audit_sft_data as audit
import eval_chat_suite as ev

TOK_48K_PATH = ROOT / "runs" / "qwen3_b3" / "pruned_qwen3_48k" / "pruned_tokenizer.json"


def test_eval_scorer_healthy_response_with_and_without_thought() -> None:
    """Healthy Korean response with closed `<thought>` (and direct response without `<thought>`) passes all checks."""
    stdout = (
        "<thought>\n"
        "The user asks about blocking assignment inside always @(posedge clk).\n"
        "Explain race condition and show non-blocking fix.\n"
        "</thought>\n"
        "순차 논리(`always @(posedge clk)`)에서 블로킹 대입(`=`)을 쓰면 시뮬레이션 순서에 따라 "
        "값이 즉시 덮어써져 의도치 않은 파이프라인 관통과 레이스 컨디션이 발생합니다.\n"
        "```verilog\n"
        "// 核心 테스트 주석은 코드블록 내부라 허용\n"
        "always @(posedge clk) begin\n"
        "  a <= b;\n"
        "  c <= a;\n"
        "end\n"
        "```\n"
        "모든 순차 레지스터 대입을 논블로킹(`<=`)으로 변경하면 합성 결과와 시뮬레이션이 일치합니다.\n"
        "[prefill: 145.2 tok/s (112 tok) | decode: 132.8 tok/s (96 tok) | hot_lm_hit: 78.5% | l3_state: 14.00 MiB]\n"
        "[gen_ids: 10, 20, 30, 2]\n"
    )
    resp_text, tel = ev.parse_main_chat_output(stdout)
    sc = ev.score_response(
        resp_text,
        qid="Q1",
        name="Verilog_Debug_Step4Q1",
        track_key="code_debug",
        sys_prompt_mode="track",
        telemetry=tel,
        max_tokens=1024,
        eos_token_ids={0, 2},
    )
    assert sc.eos_stopped is True
    assert sc.thought_started is True
    assert sc.thought_closed is True
    assert sc.thought_tokens > 5
    assert sc.has_korean_answer is True
    assert sc.korean_answer_chars >= 20
    assert sc.loop_collapsed is False
    assert sc.foreign_leak == 0
    assert sc.prefill_tps == pytest.approx(145.2)
    assert sc.decode_tps == pytest.approx(132.8)
    assert sc.hot_lm_hit == pytest.approx(78.5)

    # Direct simple response without <thought>
    direct_out = (
        "현재 디렉토리의 남은 디스크 용량을 사람이 읽기 쉬운 단위로 보려면 `df -h .` 명령어를 실행하세요.\n"
        "[prefill: 150.0 tok/s (98 tok) | decode: 140.0 tok/s (35 tok) | hot_lm_hit: 82.0% | l3_state: 14.00 MiB]\n"
        "[gen_ids: 15, 22, 2]\n"
    )
    d_text, d_tel = ev.parse_main_chat_output(direct_out)
    sc_dir = ev.score_response(d_text, qid="Q10", telemetry=d_tel, max_tokens=1024, eos_token_ids={0, 2})
    assert sc_dir.eos_stopped is True
    assert sc_dir.thought_started is False
    assert sc_dir.thought_closed is None
    assert sc_dir.thought_tokens == 0
    assert sc_dir.has_korean_answer is True
    assert sc_dir.loop_collapsed is False
    assert sc_dir.foreign_leak == 0


def test_eval_scorer_unclosed_thought_truncation() -> None:
    """Unclosed `<thought>` (missing `</thought>`) is flagged with `thought_closed=False` and `has_korean_answer=False`."""
    stdout = (
        "<thought>\n"
        "The user asks about 24 MiB L3 cache on laptop CPU for 1.7B model.\n"
        "Let me analyze KV cache size and GLA recurrent state size carefully...\n"
        "[prefill: 157.9 tok/s (148 tok) | decode: 115.1 tok/s (1024 tok) | hot_lm_hit: 43.4% | l3_state: 14.00 MiB]\n"
        "[gen_ids: 100, 101, 102, 555]\n"
    )
    resp_text, tel = ev.parse_main_chat_output(stdout)
    sc = ev.score_response(resp_text, qid="Q2", telemetry=tel, max_tokens=1024, eos_token_ids={0, 2})
    assert sc.eos_stopped is False
    assert sc.thought_started is True
    assert sc.thought_closed is False
    assert sc.thought_tokens > 10
    assert sc.has_korean_answer is False
    assert sc.korean_answer_chars == 0

    # Unclosed ``` fence INSIDE <thought> must NOT swallow </thought> or break Korean answer scoring!
    tricky = (
        "<thought>\n"
        "Drafting code:\n"
        "```c\n"
        "int x = 0;\n"
        "</thought>\n"
        "순차 논리에서는 반드시 논블로킹 대입을 사용해야 시뮬레이션과 합성이 일치합니다.\n"
        "```c\n"
        "int y = 1;\n"
        "```\n"
    )
    sc_tricky = ev.score_response(tricky, telemetry=ev.MainChatTelemetry(decode_tokens=40), max_tokens=1024)
    assert sc_tricky.thought_started is True
    assert sc_tricky.thought_closed is True
    assert sc_tricky.has_korean_answer is True
    assert sc_tricky.korean_answer_chars >= 20


def test_eval_scorer_loop_collapse_c_eq_c() -> None:
    """Repetitive collapse (`c = c; c = c; ...` and `en = en = ...`) triggers `loop_collapsed=True`."""
    c_loop = (
        "<thought>\n"
        "Key points:\n"
        "- b = b; c = a;\n"
        "- c = c; c = c; c = c; c = c; c = c; c = c; c = c; c = c;\n"
        "</thought>\n"
        "블로킹 대입을 논블로킹 대입으로 수정해야 합니다."
    )
    sc = ev.score_response(c_loop, telemetry=ev.MainChatTelemetry(decode_tokens=256), max_tokens=256)
    assert sc.loop_collapsed is True
    assert sc.max_5gram_repeats >= 4
    assert sc.eos_stopped is False

    # Normal markdown table & varied Korean explanation must NOT trigger loop_collapsed
    clean_table = (
        "## INT4 vs INT8 비교\n\n"
        "| 항목 | INT4 | INT8 |\n"
        "| :--- | ---: | ---: |\n"
        "| 가중치 | 4.00 MiB | 8.00 MiB |\n"
        "| 스케일 | 0.02 MiB | 0.02 MiB |\n\n"
        "행별 FP32 스케일을 포함해도 전체 크기가 4.02 MiB 수준으로 L3 캐시에 안전하게 수납됩니다."
    )
    sc_clean = ev.score_response(clean_table, telemetry=ev.MainChatTelemetry(decode_tokens=60), max_tokens=1024)
    assert sc_clean.loop_collapsed is False
    assert sc_clean.has_korean_answer is True


def test_eval_scorer_foreign_leak_detection_and_code_exemption() -> None:
    """Hanja/Japanese/Vietnamese outside code blocks are counted; inside fenced code blocks are exempted."""
    leaked = (
        "<thought>\n"
        "Checking race condition.\n"
        "```c\n"
        "int unclosed_in_thought = 1;\n"
        "</thought>\n"
        "자식 프로세스에는 背后的 커널 드라이버가 없고, 라인 所有权을 独占させる 문제가 발생합니다. Tiếng Việt.\n"
        "```python\n"
        "s = '코드 내부 核心 日本語 는 허용'\n"
        "```\n"
    )
    sc_leak = ev.score_response(leaked, telemetry=ev.MainChatTelemetry(decode_tokens=80), max_tokens=1024)
    # 背后的 (3) + 所有权 (3) + 独占させる (5) + ế (1) + ệ (1) = 13 offending chars outside fenced code
    assert sc_leak.foreign_leak == 13
    assert "背" in sc_leak.foreign_leak_chars
    assert "さ" in sc_leak.foreign_leak_chars

    # Pure Korean prose + foreign chars strictly inside closed fenced code block -> 0 leak
    exempt = (
        "<thought>\nChecking UTF-8 test string inside fenced code.\n</thought>\n"
        "다국어 테스트 문자열은 코드블록 내부에 배치하면 필터에서 정상적으로 제외됩니다.\n"
        "```python\n"
        "sample = '核心 日本語テスト Tiếng Việt'\n"
        "```\n"
    )
    sc_ok = ev.score_response(exempt, telemetry=ev.MainChatTelemetry(decode_tokens=60), max_tokens=1024)
    assert sc_ok.foreign_leak == 0


def test_eval_chat_suite_sys_prompt_modes_and_cli_harness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify CLI defaults (`max_tokens=1024`), `generic` vs `track` system prompts, and Markdown output."""
    args_def = ev.parse_args([])
    assert args_def.max_tokens == 1024
    assert args_def.temp == pytest.approx(0.6)
    assert args_def.top_p == pytest.approx(0.9)
    assert args_def.rep_penalty == pytest.approx(1.1)
    assert args_def.seed == 42

    assert len(ev.EVAL_QUESTIONS_10Q) == 10
    q1, q2, q3 = ev.EVAL_QUESTIONS_10Q[0], ev.EVAL_QUESTIONS_10Q[1], ev.EVAL_QUESTIONS_10Q[2]
    assert ev.resolve_system_prompt(q1, "generic") == ev.GENERIC_SYSTEM_PROMPT
    assert ev.resolve_system_prompt(q1, "track") != ev.GENERIC_SYSTEM_PROMPT
    assert ev.resolve_system_prompt(q1, "track") != ev.resolve_system_prompt(q2, "track")
    assert ev.resolve_system_prompt(q2, "track") != ev.resolve_system_prompt(q3, "track")

    # Mock binary, model, vocab.bin, and subprocess.run to test full CLI end-to-end
    fake_bin = tmp_path / "main_chat"
    fake_model = tmp_path / "fake.trit"
    fake_vocab = tmp_path / "vocab.bin"
    for p in (fake_bin, fake_model, fake_vocab):
        p.write_bytes(b"stub")

    captured_cmds: list[list[str]] = []

    def _fake_run(cmd, capture_output=True, text=True, check=False):
        captured_cmds.append(list(cmd))
        out = (
            "<thought>\nAnalyzing prompt carefully.\n</thought>\n"
            "핵심 원인은 블로킹 대입이며 논블로킹 대입으로 수정해야 시뮬레이션과 합성이 정확히 일치합니다.\n"
            "[prefill: 150.0 tok/s (110 tok) | decode: 130.0 tok/s (48 tok) | hot_lm_hit: 80.0% | l3_state: 14.00 MiB]\n"
            "[gen_ids: 11, 22, 33, 2]\n"
        )
        return subprocess.CompletedProcess(cmd, returncode=0, stdout=out, stderr="")

    monkeypatch.setattr(ev.subprocess, "run", _fake_run)

    out_json = tmp_path / "eval_out.json"
    out_md = tmp_path / "eval_out.md"
    rc = ev.main([
        "--main-chat", str(fake_bin),
        "--model", str(fake_model),
        "--tokenizer", str(fake_vocab),
        "--sys-prompt-mode", "track",
        "--questions", "Q1,Q2",
        "--out-json", str(out_json),
        "--out-md", str(out_md),
    ])
    assert rc == 0
    assert len(captured_cmds) == 2
    assert "--max-tokens" in captured_cmds[0]
    assert captured_cmds[0][captured_cmds[0].index("--max-tokens") + 1] == "1024"
    assert "--print-ids" in captured_cmds[0]

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["sys_prompt_mode"] == "track"
    assert len(payload["results"]) == 2
    assert all(r["eos_stopped"] and r["thought_closed"] and r["has_korean_answer"] for r in payload["results"])
    md_text = out_md.read_text(encoding="utf-8")
    assert "| Q1 |" in md_text and "| **SUM/AVG** |" in md_text


def test_audit_sft_data_defects_and_clean_writers(tmp_path: Path) -> None:
    """Verify `audit_sft_data.py` detects all defect types and builds clean full & compact JSONLs."""
    sys_p = ev.TRACK_SYSTEM_PROMPTS["code_debug"]
    good_ans = (
        "<thought>\nCheck pointer lifetime and stack bounds carefully.\n</thought>\n"
        "스택 버퍼의 수명이 함수 종료와 함께 끝나므로 동적 할당이나 호출자 제공 버퍼를 사용해야 안전합니다."
    )
    long_good_ans = (
        "<thought>\nLong technical explanation.\n</thought>\n"
        + " ".join(
            f"단계{i}: 버퍼 오프셋 {i * 64}바이트 정렬과 캐시 라인 {i + 10}번 슬롯의 소유권 경계를 점검합니다."
            for i in range(1, 35)
        )
    )
    records = [
        {
            "sample_id": "clean_short",
            "track": "code_debug",
            "require_thought": True,
            "messages": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": "포인터 버그 원인이 뭐야?"},
                {"role": "assistant", "content": good_ans},
            ],
        },
        {
            "sample_id": "clean_long",
            "track": "code_debug",
            "require_thought": True,
            "messages": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": "길게 설명해줘."},
                {"role": "assistant", "content": long_good_ans},
            ],
        },
        {
            "sample_id": "bad_foreign",
            "track": "code_debug",
            "require_thought": True,
            "messages": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": "원인은?"},
                {
                    "role": "assistant",
                    "content": (
                        "<thought>\n```c\nint x;\n</thought>\n"
                        "메모리 所有权 문제 때문에 크래시가 발생합니다. 반드시 소유권을 명확히 분리하세요."
                    ),
                },
            ],
        },
        {
            "sample_id": "bad_unclosed",
            "track": "code_debug",
            "require_thought": True,
            "messages": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": "원인은?"},
                {"role": "assistant", "content": "<thought>\nThinking forever without closing tag"},
            ],
        },
        {
            "sample_id": "bad_loop",
            "track": "code_debug",
            "require_thought": True,
            "messages": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": "원인은?"},
                {
                    "role": "assistant",
                    "content": (
                        "<thought>\nOk.\n</thought>\n"
                        + ("이 코드는 같은 버퍼를 계속 덮어쓰면서 무한 루프에 빠집니다 " * 6)
                    ),
                },
            ],
        },
        {
            "sample_id": "bad_english",
            "track": "collab_multiturn",
            "require_thought": True,
            "messages": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": "설명해줘."},
                {
                    "role": "assistant",
                    "content": (
                        "<thought>\nThinking.\n</thought>\n"
                        "Answer: Yes, you should always include the assistant header token in the training loss "
                        "because otherwise the model fails to learn role transitions cleanly."
                    ),
                },
            ],
        },
    ]

    in_jsonl = tmp_path / "mini_sft.jsonl"
    in_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
    rep_path = tmp_path / "audit_report.json"
    full_path = tmp_path / "clean_full.jsonl"
    compact_path = tmp_path / "clean_compact.jsonl"

    rep = audit.run_audit(
        input_path=in_jsonl,
        tokenizer_path=TOK_48K_PATH,
        report_out=rep_path,
        clean_full_out=full_path,
        clean_compact_out=compact_path,
        compact_max_tokens=300,
        generic_sys_prob=1.0,
        seed=42,
    )
    assert rep_path.exists() and full_path.exists() and compact_path.exists()
    by_type = rep["defects"]["by_type"]
    assert by_type["foreign_leak"] == 1
    assert by_type["unclosed_thought"] == 1
    assert by_type["empty_answer"] == 1  # bad_unclosed has empty answer
    assert by_type["ngram8_loop"] == 1
    assert by_type["english_only_answer"] == 1
    assert rep["defects"]["total_defective_records"] == 4
    assert rep["defects"]["total_clean_records"] == 2

    full_rows = [json.loads(l) for l in full_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    compact_rows = [json.loads(l) for l in compact_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert [r["sample_id"] for r in full_rows] == ["clean_short", "clean_long"]
    assert [r["sample_id"] for r in compact_rows] == ["clean_short"]
    assert all(r["messages"][0]["content"] == audit.GENERIC_SYSTEM_PROMPT for r in full_rows)

    # Also verify --write-clean-out custom path option
    custom_out = tmp_path / "custom_clean.jsonl"
    rc = audit.main([
        "--input", str(in_jsonl),
        "--tokenizer", str(TOK_48K_PATH),
        "--report-out", str(tmp_path / "rep2.json"),
        "--write-clean-out", str(custom_out),
        "--max-seq-len", "300",
        "--generic-sys-prob", "0.0",
    ])
    assert rc == 0
    custom_rows = [json.loads(l) for l in custom_out.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert [r["sample_id"] for r in custom_rows] == ["clean_short"]
    assert custom_rows[0]["messages"][0]["content"] == sys_p
