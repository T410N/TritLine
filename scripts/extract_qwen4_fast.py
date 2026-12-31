#!/usr/bin/env python3
"""Fast Unverified Qwen4-35B-A3B SFT Distillation Extractor (Text-Only, 4 Tracks, 4 Guards).

Connects concurrently (`--concurrency 8..16`) to an OpenAI-compatible inference server
(`llama-server` or `vLLM`) to build clean Korean/Code SFT JSONL without any code
execution harness (`iverilog`/`gcc`/`python3` omitted by design).

4 Built-in Seed Tracks (420+ distinct base seeds; default total `--target 2200`):
  1. `code_debug`       (600 / 2200): Verilog / C / Python root-cause bug tracking & fix
  2. `code_gen`         (400 / 2200): Synthesizable RTL, systems C, practical Python writing/refactoring
  3. `arch_decision`    (600 / 2200): Premise challenge -> decisive single pick (no fence-sitting) + 1-line switch condition
  4. `collab_multiturn` (600 / 2200): Korean engineering peer 2-3 turn collaboration
                                      (simple questions omit `<thought>`, complex questions use `<thought>...</thought>`)

4 Mandatory Quality Guards:
  1. Reasoning unification (`reasoning_content` / `<think>` / `<thought>` -> `<thought>...</thought>\\n최종답변`)
  2. Foreign-language blocker (rejects CJK Hanja, Japanese Kana, Vietnamese outside fenced code blocks)
  3. Fence-sitting blocker on `arch_decision` (rejects evasive hedging phrases and retries)
  4. Length-bloat guard (`max_tokens` + char caps), immediate per-record `flush()`, `--out` auto-resume, `--mock` mode.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import requests as _requests
except ImportError:  # pragma: no cover
    _requests = None


DEFAULT_TRACK_WEIGHTS: dict[str, int] = {
    "code_debug": 600,
    "code_gen": 400,
    "arch_decision": 600,
    "collab_multiturn": 600,
}

# ---------------------------------------------------------------------------
# 4 Mandatory Guards (Pure, Deterministic, Unit-Testable)
# ---------------------------------------------------------------------------

_FENCED_CODE_RE = re.compile(r"```[\s\S]*?```", re.MULTILINE)
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_THINK_BLOCK_RE = re.compile(r"^\s*<(think|thought)>([\s\S]*?)</\1>\s*", re.IGNORECASE)
_ANY_THINK_BLOCK_RE = re.compile(r"<(think|thought)>([\s\S]*?)</\1>", re.IGNORECASE)
_DANGLING_THINK_TAG_RE = re.compile(r"</?(?:think|thought)>", re.IGNORECASE)

# Blocks CJK Unified Ideographs (Hanja/Kanji/Hanzi), Japanese Hiragana/Katakana, and Vietnamese diacritics
_FOREIGN_SCRIPT_RE = re.compile(
    r"[\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF"
    r"\u3040-\u309F\u30A0-\u30FF\u31F0-\u31FF"
    r"\u1EA0-\u1EF9\u0102\u0103\u0110\u0111\u0128\u0129\u0168\u0169\u01A0\u01A1\u01AF\u01B0]"
)

# Evasive fence-sitting clichés forbidden in `arch_decision` final answers
_HEDGING_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"장단점이\s*(모두\s*)?있(습니다|어요|다)"),
    re.compile(r"상황에\s*따라\s*다(릅니다|르다|를\s*수)"),
    re.compile(r"경우에\s*따라\s*다(릅니다|르다|를\s*수)"),
    re.compile(r"정답은\s*없(습니다|어요|다)"),
    re.compile(r"어느\s*쪽이\s*더\s*좋다고\s*단정"),
    re.compile(r"어느\s*쪽이든\s*(무방|좋습니다|괜찮)"),
    re.compile(r"모두\s*좋은\s*선택"),
    re.compile(r"둘\s*다\s*고려해\s*볼\s*수\s*있"),
    re.compile(r"양쪽\s*모두\s*장점"),
    re.compile(r"케이스\s*바이\s*케이스"),
    re.compile(r"팀(의)?\s*상황에\s*맞게\s*선택"),
    re.compile(r"절대적인\s*우열은\s*없"),
)


def strip_fenced_code(text: str) -> str:
    """Remove ```...``` fenced code blocks so code comments/literals are exempt from script guard."""
    return _FENCED_CODE_RE.sub(" ", text)


def strip_all_code(text: str) -> str:
    """Remove fenced and inline code spans (for tag/prose structure checks)."""
    return _INLINE_CODE_RE.sub(" ", _FENCED_CODE_RE.sub(" ", text))


def find_foreign_language_pollution(text: str) -> list[str]:
    """Return offending CJK/Japanese/Vietnamese characters outside fenced code blocks."""
    prose = strip_fenced_code(text)
    return _FOREIGN_SCRIPT_RE.findall(prose)


def normalize_thought_format(
    content: str,
    reasoning_content: str | None,
    require_thought: bool,
) -> tuple[str | None, str, str]:
    """Unify OpenAI `reasoning_content` / `<think>` / `<thought>` into `<thought>...</thought>\\nanswer`.

    Returns `(formatted_text_or_None, thought_str, answer_str)`.
    If `formatted_text_or_None` is None, formatting failed (e.g. missing required thought or unclosed tag).
    """
    raw_content = (content or "").strip()
    raw_reasoning = (reasoning_content or "").strip()

    extracted_thoughts: list[str] = []
    if raw_reasoning:
        extracted_thoughts.append(raw_reasoning)

    answer = raw_content
    # Extract leading <think>...</think> or <thought>...</thought> reasoning blocks first
    while True:
        m = _THINK_BLOCK_RE.match(answer)
        if not m:
            break
        inner = m.group(2).strip()
        if inner:
            extracted_thoughts.append(inner)
        answer = answer[m.end() :].strip()

    # Also handle non-leading top-level <think>/<thought> blocks outside inline/fenced code
    if not extracted_thoughts and _ANY_THINK_BLOCK_RE.search(strip_all_code(answer)):
        def _collect(match: re.Match[str]) -> str:
            inner = match.group(2).strip()
            if inner:
                extracted_thoughts.append(inner)
            return ""
        answer = _ANY_THINK_BLOCK_RE.sub(_collect, answer).strip()

    # Reject dangling/unclosed <think> or <thought> tags outside code spans
    if _DANGLING_THINK_TAG_RE.search(strip_all_code(answer)):
        return None, "", answer

    thought = "\n".join(extracted_thoughts).strip()
    if _DANGLING_THINK_TAG_RE.search(strip_all_code(thought)):
        thought = _DANGLING_THINK_TAG_RE.sub("", thought).strip()

    if not answer:
        return None, thought, ""

    if require_thought:
        if len(thought) < 12:
            return None, thought, answer
        formatted = f"<thought>\n{thought}\n</thought>\n{answer}"
        return formatted, thought, answer

    # Simple direct response: must omit <thought> completely
    return answer, "", answer


def find_arch_hedging(answer: str) -> str | None:
    """Return matched hedging phrase if `arch_decision` answer hedges instead of deciding."""
    prose = strip_fenced_code(answer)
    for pat in _HEDGING_PATTERNS:
        m = pat.search(prose)
        if m:
            return m.group(0)
    return None


def validate_assistant_response(
    content: str,
    reasoning_content: str | None,
    track: str,
    require_thought: bool,
    finish_reason: str | None = "stop",
    max_thought_chars: int = 2800,
    max_answer_chars: int = 6400,
) -> tuple[bool, str, str]:
    """Run all 4 mandatory guards. Returns `(ok, formatted_or_empty, reject_reason)`."""
    if finish_reason == "length" and not (content or "").strip().endswith((".", "!", "?", "`", "다", "요", "함", "음")):
        return False, "", "truncated_by_max_tokens"

    formatted, thought, answer = normalize_thought_format(content, reasoning_content, require_thought)
    if formatted is None:
        return False, "", "invalid_or_missing_thought_format"

    # Guard 4: Length-bloat protection
    if len(thought) > max_thought_chars:
        return False, "", f"thought_too_long({len(thought)})"
    if len(answer) > max_answer_chars:
        return False, "", f"answer_too_long({len(answer)})"
    if len(answer) < (15 if not require_thought else 40):
        return False, "", f"answer_too_short({len(answer)})"

    # Guard 2: Foreign-language pollution (CJK/Japanese/Vietnamese) outside fenced code blocks
    bad_chars = find_foreign_language_pollution(formatted)
    if bad_chars:
        sample = "".join(bad_chars[:6])
        return False, "", f"foreign_script_pollution({sample})"

    # Guard 3: Fence-sitting blocker for `arch_decision`
    if track == "arch_decision":
        hedge = find_arch_hedging(answer)
        if hedge is not None:
            return False, "", f"arch_hedging({hedge})"

    return True, formatted, "ok"


# ---------------------------------------------------------------------------
# 420+ Diverse Built-In Seeds Across 4 Tracks (Zero Execution Verifier Needed)
# ---------------------------------------------------------------------------

SYSTEM_PROMPTS: dict[str, str] = {
    "code_debug": (
        "당신은 Verilog/SystemVerilog, C/C++, Python 시스템 디버깅 전문가입니다. "
        "반드시 한국어로 설명하되 한자·일본어·베트남어를 섞지 마세요. "
        "버그의 근본 원인을 짚고, 수정된 코드와 재발 방지 포인트를 간결히 제시하세요."
    ),
    "code_gen": (
        "당신은 합성 가능한 RTL(Verilog/SystemVerilog), 저수준 C/C++, 실용 Python 엔지니어입니다. "
        "반드시 순수 한국어(기술 영문 용어와 코드 제외, 한자·일본어·베트남어 금지)로 설명하고 "
        "바로 실무에 투입할 수 있는 깔끔한 코드를 작성하세요."
    ),
    "arch_decision": (
        "당신은 단호하고 실전적인 시니어 시스템 아키텍트입니다. "
        "반드시 순수 한국어(한자·일본어·베트남어 금지)로 답하세요. "
        "1) 질문의 숨은 전제를 먼저 점검하고, "
        "2) '장단점이 있습니다'·'상황에 따라 다릅니다' 같은 양비론을 절대 쓰지 말고 명확한 1안을 결정하며, "
        "3) 마지막에 '전환 조건:' 1줄만 덧붙이세요."
    ),
    "collab_multiturn_simple": (
        "당신은 함께 일하는 한국어 소프트웨어/하드웨어 동료 엔지니어입니다. "
        "단순하거나 직접적인 질문에는 불필요한 장황함이나 사고 태그 없이 군더더기 없는 자연스러운 한국어로 즉답하세요. "
        "한자·일본어·베트남어는 절대 쓰지 마세요."
    ),
    "collab_multiturn_complex": (
        "당신은 함께 문제를 파고드는 한국어 시니어 동료 엔지니어입니다. "
        "복잡한 설계·디버깅·트레이드오프 질문에는 내부 추론을 거친 뒤 핵심 근거와 실행 계획을 "
        "명쾌한 한국어 동료 톤으로 제시하세요. 한자·일본어·베트남어는 절대 쓰지 마세요."
    ),
}


@dataclass(frozen=True)
class SeedTask:
    track: str
    subtask: str
    require_thought: bool
    system_prompt: str
    user_turns: tuple[str, ...]
    mock_thoughts: tuple[str, ...]
    mock_answers: tuple[str, ...]


def _build_code_debug_seeds() -> list[SeedTask]:
    """110+ distinct Verilog / C / Python bug scenarios."""
    verilog_bugs: list[tuple[str, str, str, str]] = [
        ("blocking_in_seq", "always_ff 블록에서 `=` 블로킹 대입을 섞어 시프트 레지스터 3단이 1클럭에 관통되는 현상",
         "always_ff @(posedge clk) begin q1 = d; q2 = q1; q3 = q2; end",
         "순차 논리(`always_ff`)에서 블로킹 대입(`=`)을 쓰면 시뮬레이션 평가 순서대로 즉시 값이 덮어써져 3단 파이프라인이 1단 와이어처럼 동작합니다. 모든 순차 레지스터 갱신을 논블로킹 대입(`<=`)으로 바꾸세요."),
        ("latch_inference", "always_comb FSM에서 default 분기와 일부 출력 할당 누락으로 합성 시 원치 않는 래치(latch) 추론",
         "always_comb begin if (sel == 2'b01) y = a; else if (sel == 2'b10) y = b; end",
         "조합 논리 블록에서 모든 경로에 출력이 대입되지 않으면 합성기가 이전 값을 유지하기 위해 래치를 생성합니다. 블록 첫머리에 `y = '0;` 기본값을 두고 `default:` 분기를 명시하세요."),
        ("cdc_multibit_bus", "서로 다른 클럭 도메인 간 16비트 카운터를 단순 2-FF 동기화기로 넘겨 값이 깨지는 문제",
         "always_ff @(posedge clk_b) begin meta <= cnt_a; sync <= meta; end",
         "멀티비트 이진 카운터는 여러 비트가 동시에 전이되어 비트별 스큐로 중간 가짜 값이 샘플링됩니다. 송신 측에서 Gray 코드로 변환해 2-FF 동기화한 뒤 수신 측에서 이진으로 복원하거나 비동기 FIFO를 쓰세요."),
        ("fifo_full_empty_ambig", "N비트 포인터만으로 동기 FIFO full/empty를 구분해 가득 찼을 때 empty로 오판하는 버그",
         "assign empty = (wr_ptr == rd_ptr); assign full = (wr_ptr == rd_ptr);",
         "동일 비트 폭 포인터는 0개와 DEPTH개가 같은 상태를 가집니다. 포인터를 1비트 확장(`[$clog2(DEPTH):0]`)해 MSB가 다르고 하위 비트가 같을 때 `full`, 전체가 같을 때 `empty`로 판정하세요."),
        ("signed_extension_bug", "signed 8비트 입력과 unsigned 상수를 더해 부호 확장이 깨지고 큰 양수로 해석되는 오류",
         "logic signed [7:0] a; logic signed [15:0] y; assign y = a + 8'd1;",
         "Verilog/SV 표현식에 unsigned 피연산자가 하나라도 섞이면 전체 수식이 unsigned로 승격됩니다. 상수를 `8'sd1` 또는 `$signed({1'b0, u})` 형태로 명시해 부호 확장을 보존하세요."),
        ("axi_valid_depends_ready", "AXI-Stream 송신기가 tready를 본 뒤에야 tvalid를 올려 수신기와 영구 데드락 발생",
         "assign m_axis_tvalid = m_axis_tready && has_data;",
         "AXI 규약상 `tvalid`는 `tready`에 조합적으로 의존하면 안 됩니다. `tvalid`는 데이터 보유 여부(`has_data`)로만 구동하고, 전송 완료 시점만 `tvalid && tready`로 상태 전이하세요."),
        ("async_reset_glitch", "비동기 리셋 해제 타이밍(recovery/removal) 위반으로 FSM이 원핫 불법 상태에 빠지는 현상",
         "always_ff @(posedge clk or negedge ext_rst_n) if (!ext_rst_n) state <= IDLE;",
         "외부 비동기 리셋을 그대로 쓰면 해제 순간 레지스터마다 다른 클럭에 풀립니다. 2단 비동기-어서트/동기-디어서트 리셋 브리지를 거쳐 내부 `rst_sync_n`을 분배하세요."),
        ("width_truncation_add", "두 8비트 픽셀 평균 `(a + b) >> 1`에서 8비트 캐리가 잘려 밝은 픽셀이 어둡게 래핑되는 버그",
         "wire [7:0] avg = (a + b) >> 1;",
         "우변 컨텍스트 폭이 8비트로 결정되어 `a + b`의 9번째 캐리 비트가 먼저 잘립니다. `({1'b0, a} + {1'b0, b}) >> 1`로 9비트 덧셈을 강제하세요."),
        ("case_x_hazard", "casez/casex에서 입력의 X가 don't-care로 매칭되어 시뮬레이션과 게이트 넷리스트가 불일치",
         "casex (req) 4'b1xxx: grant = 4'b1000; endcase",
         "`casex`는 데이터 입력의 `X`까지 와일드카드로 취급해 미초기화 버그를 숨깁니다. 반드시 `casez`와 `?`만 쓰거나 `priority case` + 명시적 조건으로 교체하세요."),
        ("bram_read_latency", "동기 BRAM 1클럭 읽기 지연을 고려하지 않고 같은 사이클에 데이터를 소비해 1박자 밀리는 문제",
         "always_ff @(posedge clk) begin rdata <= mem[raddr]; out <= rdata + 1; end",
         "동기 RAM은 주소 인가 다음 클럭에 `rdata`가 유효해집니다. 유효 신호(`rvalid`)도 동일하게 1클럭 파이프라인 지연시켜 소비단과 위상을 맞추세요."),
        ("combinational_loop", "우선순위 인코더와 마스크 갱신이 조합 경로로 닫혀 시뮬레이터가 0ns 무한 루프에 걸리는 버그",
         "assign mask = req & ~grant; assign grant = mask & -mask;",
         "`grant`와 `mask`가 레지스터 없이 서로 참조해 조합 루프가 형성되었습니다. 이전 사이클 `grant_q`를 레지스터에 저장해 마스크를 순차적으로 갱신하세요."),
        ("counter_off_by_one", "N사이클 타이머를 `cnt == N`에서 리셋해 실제로 N+1 클럭 주기가 되는 off-by-one 버그",
         "if (cnt == PERIOD) cnt <= 0; else cnt <= cnt + 1;",
         "0부터 `PERIOD`까지 세면 총 `PERIOD + 1` 상태가 됩니다. 비교 조건을 `cnt == PERIOD - 1`로 수정하세요."),
        ("shift_negative_amount", "음수 부호 있는 시프트량으로 배럴 시프터를 구동해 32비트 랩어라운드 발생하는 문제",
         "assign y = x >>> shamt;",
         "시프트 우변은 항상 unsigned로 해석됩니다. 부호 비트로 좌/우 시프트 방향을 분기하고 절댓값만 시프트량으로 넘기세요."),
        ("onehot_fsm_no_default", "One-Hot FSM에서 소프트 에러나 리셋 직후 `state == 0`에 진입해 영구 정지하는 현상",
         "case (1'b1) state[0]: ... state[1]: ... endcase",
         "One-Hot 인코딩은 불법 상태 공간이 넓습니다. 반드시 `default: next_state = S_IDLE;` 복구 경로를 두세요."),
        ("uart_sample_drift", "UART RX가 start bit 하강 에지에서 바로 샘플링해 보레이트 오차로 후반 비트가 틀어지는 버그",
         "if (baud_tick) rx_shift <= {rx_sync, rx_shift[7:1]};",
         "비동기 직렬 수신은 start bit 검출 후 `0.5 bit` 오프셋(예: 16x 오버샘플링 시 7틱)으로 비트 중앙에 정렬한 뒤 매 16틱마다 샘플링해야 합니다."),
        ("spi_cpha_mismatch", "SPI CPHA=1 모드에서 클럭 첫 에지에 샘플링해 슬레이브 데이터가 1비트 밀려 읽히는 문제",
         "always_ff @(posedge sclk) mosi_cap <= mosi;",
         "`CPHA=1`은 첫 번째 에지에서 데이터를 바꾸고 두 번째 에지에서 샘플링합니다. 시스템 클럭 기반 에지 펄스(`sclk_rise`/`sclk_fall`)로 통일해 도메인 교차 없이 샘플 에지를 선택하세요."),
        ("generate_index_overlap", "generate for 루프에서 경계 `i == 0` 참조 시 음수 인덱스 `stage[i-1]` 접근 에러",
         "for (genvar i = 0; i < N; i++) assign stage[i] = stage[i-1] ^ din[i];",
         "`i == 0`일 때 `stage[-1]`이 범위 밖 접근이 됩니다. `if (i == 0)` 분기를 두거나 배열을 `[0:N]` 크기로 선언해 `stage[0] = init`으로 시드하세요."),
        ("mac_overflow_sat", "16x16 고정소수점 MAC 누산기 폭이 32비트뿐이라 256회 누적 시 오버플로우 랩어라운드 발생",
         "always_ff @(posedge clk) acc <= acc + a * b;",
         "256회 누적은 최소 `log2(256) = 8`비트 가드 비트가 필요합니다. 누산기를 `40비트(32+8)`로 확장하고 출력단에서 포화(saturation) 클리핑을 적용하세요."),
        ("skid_buffer_drop", "파이프라인 레지스터 슬라이스에서 다운스트림 stall 해제 시 백업 버퍼 데이터가 1건 유실되는 버그",
         "if (out_ready) out_data <= in_data;",
         "Skid buffer가 `FULL` 상태일 때는 새 입력(`in_data`)이 아니라 저장해 둔 `skid_data`를 먼저 배출해야 합니다. 상태 머신(`EMPTY`/`BUSY`/`FULL`)으로 `in_ready = !skid_valid`를 명확히 제어하세요."),
        ("arbiter_starvation", "고정 우선순위 아비터에서 포트 0 요청이 연속되어 포트 3이 영구 기아 상태에 빠지는 문제",
         "assign grant = req & -req;",
         "고정 우선순위는 하위 포트 기아를 유발합니다. 마지막 승인 포트 기준 회전 마스크(`masked_req = req & ~((last_grant << 1) - 1)`)를 쓰는 Round-Robin 아비터로 교체하세요."),
        ("crc_bit_order_bug", "이더넷 CRC32 계산 결과가 표준 테스트 벡터와 다르게 나오는 비트 반전/초기값 오류",
         "crc_next = (crc << 1) ^ (fb ? 32'h04C11DB7 : 0);",
         "IEEE 802.3 CRC32는 초기값 `32'hFFFF_FFFF`, LSB-first 반사 다항식 `32'hEDB8_8320`, 최종 XOR `32'hFFFF_FFFF`가 필요합니다."),
        ("tri_state_internal", "FPGA 내부 버스에 `1'bz` 트리-스테이트 멀티플렉서를 사용해 합성 에러 및 경합 발생",
         "assign bus = en0 ? d0 : 1'bz; assign bus = en1 ? d1 : 1'bz;",
         "현대 FPGA 내부 패브릭에는 내부 3-state 버스가 없습니다. 원핫/우선순위 MUX 조합 논리로 바꾸고 `inout` 3-state는 최상위 I/O 패드에만 제한하세요."),
        ("sensitivity_list_old", "Verilog-95 스타일 `always @(a)`에서 `b`를 누락해 시뮬레이션과 합성이 다르게 동작",
         "always @(a) y = a & b;",
         "민감도 리스트 누락은 전형적인 RTL-게이트 불일치 원인입니다. `always_comb`(또는 `always @(*)`)로 교체해 도구가 모든 입력 신호를 자동 추적하게 하세요."),
        ("handshake_double_fire", "레벨 기반 `start` 신호를 에지 검출 없이 받아 명령이 여러 사이클 연속 재실행되는 버그",
         "if (start && state == IDLE) state <= RUN;",
         "`start`가 완료 후에도 HIGH를 유지하면 `IDLE` 복귀 즉시 재트리거됩니다. `start_rise = start & ~start_d` 에지 검출이나 `start`/`done` 4-phase 핸드셰이크를 적용하세요."),
        ("dual_port_ram_hazard", "동일 클럭에 같은 주소로 읽기·쓰기가 겹칠 때 Read-First/Write-First 불일치로 구데이터 반환",
         "always_ff @(posedge clk) begin if (we) mem[wa] <= wd; rd <= mem[ra]; end",
         "BRAM의 동시 read/write 충돌 동작은 벤더마다 다릅니다. `we && (wa == ra)` 조건에서 `wd`를 출력으로 바이패스하는 포워딩 로직을 명시하세요."),
        ("packed_slice_endian", "리틀엔디안 `[31:0]` 벡터를 `[0:3]` 바이트 배열로 캐스팅할 때 바이트 순서가 뒤집히는 문제",
         "logic [3:0][7:0] bytes = word32;",
         "`[3:0][7:0]`에서 `bytes[0]`은 최하위 바이트 `[7:0]`이지만 `[0:3][7:0]`으로 쓰면 `bytes[0]`이 `[31:24]`가 됩니다. 인덱싱 방향을 한쪽으로 통일하고 시뮬레이션 어서션으로 검증하세요."),
        ("cdc_pulse_missed", "빠른 클럭 도메인의 1클럭 펄스를 느린 클럭 도메인 2-FF로 바로 보내 펄스가 누락되는 버그",
         "always_ff @(posedge slow_clk) begin p1 <= fast_pulse; p2 <= p1; end",
         "느린 클럭 주기보다 짧은 펄스는 샘플링 에지 사이를 통과해 사라집니다. 송신측에서 토글 플립플롭으로 레벨 반전시키고, 수신측 2-FF 뒤 XOR 에지 검출기(또는 ack 핸드셰이크)를 쓰세요."),
        ("divider_zero_hang", "순차 이진 나눗셈기에서 `divisor == 0` 입력 시 예외 처리 없이 무의미한 값과 완료 플래그 충돌",
         "if (rem >= divisor) begin rem <= rem - divisor; q[i] <= 1; end",
         "`divisor == 0` 가드를 시작 상태에 추가해 1클럭 내 `div_zero_err` 플래그와 함께 정의된 결과(`'1`)를 반환하도록 분리하세요."),
        ("pipeline_stall_bubble", "파이프라인 중간단 stall 시 상류 데이터를 덮어써서 명령어가 증발하는 현상",
         "if (!stall_ex) id_ex <= if_id;",
         "하류 stall은 상류 전체의 `en = !stall`을 멈추고, 하류가 진행하되 상류가 비었을 때만 버블(`valid <= 0`)을 삽입해야 합니다."),
        ("clock_gating_glitch", "`assign gclk = clk & en;` 조합 AND 게이트로 클럭 게이팅해 글리치·홀드 위반 발생",
         "assign gclk = clk & en;",
         "`en`이 `clk == 1` 구간에서 변하면 런트 펄스가 생깁니다. 반드시 타깃 라이브러리/FPGA의 ICG(래치 기반 통합 클럭 게이팅 셀) 또는 레지스터 `ce`(Clock Enable)를 쓰세요."),
        ("uninitialized_mem_x", "레지스터 파일 리셋을 생략해 시뮬레이션 초반 X 전파가 비교기를 오염시키는 문제",
         "logic [31:0] rf [0:31]; assign rd = rf[ra];",
         "리셋 시 `rf[0]`(zero reg)이나 제어 메타데이터를 초기화하고, 쓰기 전 읽기가 없도록 valid 비트맵을 리셋으로 0 초기화하세요."),
        ("signed_comp_literal", "`if (diff < -4)` 비교에서 `-4`가 32비트 signed로 해석되며 비트폭 불일치 경고·오동작",
         "logic signed [7:0] diff; if (diff < -4) ...",
         "피연산자 폭을 맞춰 `8'sd4`의 음수 `-8'sd4`로 명시하면 의도치 않은 부호/폭 확장을 원천 차단할 수 있습니다."),
        ("gray_to_bin_loop", "Gray-to-Binary 변환 루프에서 LSB부터 올라가며 누적 XOR을 잘못 계산해 디코딩 실패",
         "for (int i = 0; i < W-1; i++) bin[i] = bin[i+1] ^ gray[i];",
         "MSB(`W-1`)가 기준이므로 `bin[W-1] = gray[W-1]`부터 내림차순(`for (int i = W-2; i >= 0; i--)`)으로 계산해야 합니다."),
        ("apb_pready_timing", "APB 슬레이브가 SETUP 사이클(`psel && !penable`)에 쓰기를 미리 수행해 프로토콜 위반",
         "if (psel && pwrite) regs[paddr] <= pwdata;",
         "APB 트랜잭션은 ACCESS 페이즈(`psel && penable && pready`)에서만 완료됩니다. 조건을 `psel && penable && pwrite`로 수정하세요."),
        ("axi_lite_bvalid_clear", "AXI-Lite 쓰기 응답 채널에서 `bvalid`를 `bready` 확인 없이 1클럭 만에 내려 응답 유실",
         "bvalid <= wr_done;",
         "`bvalid`는 한번 올라가면 `bvalid && bready` 핸드셰이크가 성립할 때까지 반드시 HIGH를 유지해야 합니다."),
        ("priority_case_overlap", "`unique case`에서 중복 매칭 가능한 조건을 넣어 런타임 어서션 실패 및 합성 오동작",
         "unique case (1'b1) a: y=1; b: y=2; endcase",
         "`a`와 `b`가 동시에 1이 될 수 있다면 `unique` 대신 `priority case`를 써야 합성기가 우선순위 체인을 보존합니다."),
    ]

    c_bugs: list[tuple[str, str, str, str]] = [
        ("signed_int_overflow_ub", "C 루프에서 `int i` 오버플로우를 가정한 종료 조건이 `-O2`에서 무한 루프로 최적화되는 버그",
         "for (int i = 0; i >= 0; i += step) { ... }",
         "C 표준에서 signed integer overflow는 Undefined Behavior이므로 컴파일러가 `i >= 0`을 항상 참으로 가정합니다. `size_t`/`uint32_t`를 쓰거나 `i <= INT_MAX - step` 사전 검사를 하세요."),
        ("strict_aliasing_pun", "`float`를 `uint32_t*`로 강제 캐스팅해 비트 조작하다 `-O3`에서 로드/스토어가 재정렬되는 문제",
         "uint32_t bits = *(uint32_t*)&val;",
         "서로 다른 타입 포인터 역참조는 Strict Aliasing 위반(UB)입니다. `memcpy(&bits, &val, sizeof(bits))`를 쓰면 UB 없이 컴파일러가 단일 레지스터 이동으로 최적화합니다."),
        ("use_after_realloc", "`realloc()` 반환값을 원래 포인터에 바로 덮어써 실패 시 메모리 누수 및 기존 포인터 유실",
         "buf = realloc(buf, new_sz);",
         "`realloc`이 `NULL`을 반환하면 기존 `buf` 주소가 영구 유실됩니다. 임시 포인터 `void* tmp = realloc(buf, new_sz);`로 받고 NULL 검사 후 대입하세요."),
        ("uaf_dangling_node", "연결 리스트 순회 중 현재 노드를 `free(cur)`한 뒤 `cur = cur->next`를 읽어 Use-After-Free 발생",
         "for (Node* p = head; p; p = p->next) free(p);",
         "`free(p)` 직후 `p->next` 접근은 명백한 Use-After-Free입니다. `Node* nxt = p->next; free(p); p = nxt;`로 다음 포인터를 먼저 보존하세요."),
        ("avx2_unaligned_load", "malloc으로 할당한 16바이트 정렬 버퍼에 `_mm256_load_ps`를 호출해 SIGSEGV 크래시",
         "__m256 v = _mm256_load_ps(ptr);",
         "`_mm256_load_ps`는 32바이트 정렬을 강제합니다. `posix_memalign`/`aligned_alloc(32, ...)`로 정렬하거나 `_mm256_loadu_ps`를 사용하세요."),
        ("false_sharing_counters", "멀티스레드 워커들이 인접한 `uint64_t counts[16]` 배열을 갱신해 16코어에서 오히려 느려지는 현상",
         "counts[tid]++;",
         "인접 요소들이 같은 64바이트 캐시 라인을 공유해 코어 간 MESI 무효화(False Sharing)가 폭증합니다. `alignas(64) struct { uint64_t val; }`로 패딩하거나 스레드 로컬 누적 후 합산하세요."),
        ("mutex_lock_order_deadlock", "두 스레드가 `lock(A)->lock(B)`와 `lock(B)->lock(A)`로 반대 순서 획득해 간헐적 데드락",
         "pthread_mutex_lock(&b); pthread_mutex_lock(&a);",
         "전역 락 획득 순서를 주소 오름차순(`a < b`)으로 고정하거나 C++ `std::scoped_lock(a, b)`를 사용해 순환 대기를 원천 차단하세요."),
        ("ring_buffer_modulo_race", "SPSC 락프리 링버퍼에서 `memory_order_relaxed`만 사용해 ARM/약순서 또는 컴파일러 재정렬로 깨진 데이터 읽기",
         "buf[head % N] = item; head.store(head + 1, memory_order_relaxed);",
         "생산자 `head.store`에는 `memory_order_release`, 소비자 `head.load`에는 `memory_order_acquire`를 써서 데이터 쓰기가 인덱스 갱신보다 먼저 가시화되게 보장하세요."),
        ("int_promotion_shift", "`uint8_t b`를 `b << 24` 시프트할 때 `int`(signed 32-bit)로 승격되어 MSB=1일 때 UB 발생",
         "uint32_t x = (b0 << 24) | (b1 << 16) | (b2 << 8) | b3;",
         "`uint8_t`는 `int`로 승격되므로 `b0 >= 0x80`이면 signed left-shift UB가 됩니다. `((uint32_t)b0 << 24)`로 먼저 캐스팅하세요."),
        ("size_t_underflow_loop", "`for (size_t i = n - 1; i >= 0; --i)` 역순 루프가 unsigned 언더플로우로 무한 반복",
         "for (size_t i = n - 1; i >= 0; --i) arr[i] = 0;",
         "`size_t`는 항상 `>= 0`입니다. `for (size_t i = n; i-- > 0;)` 패턴을 쓰면 `n == 0`에서도 안전하게 역순 순회합니다."),
        ("snprintf_truncation_len", "`pos += snprintf(buf + pos, rem, ...)`에서 잘림 발생 시 반환값이 실제 기록 길이를 초과해 버퍼 오버런",
         "pos += snprintf(buf + pos, sizeof(buf) - pos, \"%s\", s);",
         "`snprintf`는 잘렸을 때 버퍼가 충분했다면 썼을 길이를 반환합니다. 음수 확인 후 `if ((size_t)n >= rem) { pos = cap - 1; break; }`로 클램핑하세요."),
        ("mmap_partial_write_check", "`write()`가 요청 바이트보다 적게 기록하는 short write를 무시해 파일이 중간에 잘리는 버그",
         "write(fd, data, len);",
         "`write()`는 시그널이나 파이프/버퍼 사정으로 일부만 기록할 수 있습니다. `EINTR`을 재시도하며 `total < len` 루프로 전체 바이트를 밀어 넣으세요."),
        ("double_free_error_path", "다중 리소스 할당 함수에서 중간 에러 시 이미 해제한 포인터를 cleanup 라벨에서 재해제",
         "if (!b) { free(a); goto fail; } ... fail: free(a);",
         "할당 전 포인터를 `NULL`로 초기화하고 `free()`는 오직 단일 `cleanup:` 라벨에서만 수행하거나 해제 직후 `a = NULL;`을 대입하세요."),
        ("char_signed_ctype", "`isalpha(str[i])`에 음수 UTF-8 바이트(`char`가 signed인 x86)를 그대로 넘겨 UB/테이블 언더런",
         "if (isspace(s[i])) ...",
         "`<ctype.h>` 함수는 `EOF` 또는 `unsigned char` 범위 `[0, 255]`만 허용합니다. 반드시 `isspace((unsigned char)s[i])`로 캐스팅하세요."),
        ("dangling_stack_ptr", "함수 내부 지역 배열 포인터를 반환해 호출자에서 스택 오염 데이터 읽기",
         "char* fmt(int x) { char buf[32]; sprintf(buf, \"%d\", x); return buf; }",
         "함수 종료와 함께 스택 프레임이 회수됩니다. 호출자가 버퍼와 크기를 넘기게(`fmt(int x, char* out, size_t cap)`) 인터페이스를 바꾸세요."),
        ("condvar_spurious_wakeup", "`if (!ready) pthread_cond_wait(&cv, &mtx);`에서 spurious wakeup 시 빈 큐를 팝하는 크래시",
         "if (q_empty()) pthread_cond_wait(&cv, &mtx);",
         "조건 변수는 허위 기상(spurious wakeup)과 선점 경합이 허용됩니다. 반드시 `while (q_empty())` 루프로 조건을 재확인하세요."),
        ("struct_padding_memcmp", "`memcmp(&a, &b, sizeof(S))`로 구조체를 비교하다 초기화 안 된 패딩 바이트 때문에 동등 비교 실패",
         "if (memcmp(&a, &b, sizeof(Header)) == 0)",
         "구조체 필드 사이 패딩 바이트는 미정의 값을 가질 수 있습니다. 필드별 비교 함수를 작성하거나 생성 시 `memset(&s, 0, sizeof(s))`로 전체를 0 초기화하세요."),
        ("memcpy_overlap_ub", "겹치는 버퍼 구간을 오른쪽으로 밀 때 `memcpy`를 써서 AVX2 역방향 복사 시 데이터 손상",
         "memcpy(arr + 1, arr, (n - 1) * sizeof(int));",
         "소스와 목적지가 겹칠 때 `memcpy`는 UB입니다. 겹침을 안전하게 처리하는 `memmove`로 교체하세요."),
        ("int32_mul_overflow_alloc", "`malloc(rows * cols * sizeof(float))`에서 `int` 곱셈이 먼저 오버플로우해 지나치게 작은 버퍼 할당",
         "float* p = malloc(rows * cols * sizeof(float));",
         "`rows * cols`가 `int`로 먼저 계산되어 오버플로우한 뒤 `size_t`로 변환됩니다. `size_t`로 캐스팅하고 `calloc` 또는 `__builtin_mul_overflow`로 사전 검증하세요."),
        ("macro_double_eval", "`#define MAX(a,b) ((a)>(b)?(a):(b))`에 `MAX(i++, get_val())`를 넣어 부작용이 2회 실행",
         "int m = MAX(ptr++, limit);",
         "매크로 인자가 두 번 치환되어 증감/함수 호출이 중복 실행됩니다. `static inline` 함수로 교체해 인자가 정확히 1회만 평가되게 하세요."),
        ("float_accum_catastrophic", "100만 개 `float` 합산에서 앞부분이 커지며 작은 항이 ULP 아래로 증발하는 정밀도 손실",
         "float sum = 0.0f; for (size_t i = 0; i < n; ++i) sum += x[i];",
         "FP32 가수는 24비트뿐이라 큰 누적합에 작은 값이 묻힙니다. 누산기를 `double`로 승격하거나 Kahan/쌍별 합산(pairwise summation)을 적용하세요."),
        ("fd_leak_exec_fork", "소켓/파일 디스크립터에 `O_CLOEXEC` 없이 `fork()+exec()`해 자식 프로세스로 FD 누수",
         "int fd = open(path, O_RDONLY);",
         "`open(path, O_RDONLY | O_CLOEXEC)`(소켓은 `SOCK_CLOEXEC`)를 기본 습관으로 써서 `exec` 경계에서 의도치 않은 FD 상속을 막으세요."),
        ("null_deref_strdup", "OOM 상황에서 `strdup()` NULL 반환을 검사하지 않고 즉시 `strlen()` 호출해 세그폴트",
         "char* copy = strdup(src); size_t n = strlen(copy);",
         "동적 할당 함수는 항상 실패 경로를 검사해야 합니다. `if (!copy) return -ENOMEM;` 가드를 추가하세요."),
        ("vla_stack_overflow", "사용자 입력 길이 `n`으로 스택 VLA `float tmp[n]`을 선언해 큰 입력에서 스택 오버플로우",
         "void f(size_t n) { float tmp[n]; ... }",
         "스택 크기는 보통 8 MiB로 제한되며 VLA는 할당 실패를 감지할 수 없습니다. 상한 이하만 고정 스택 버퍼를 쓰고 초과 시 힙 할당으로 분기하세요."),
        ("signal_handler_unsafe", "SIGINT 핸들러 안에서 `printf()`/`malloc()`을 호출해 힙 락 데드락 발생",
         "void on_sig(int s) { printf(\"stopping\\n\"); }",
         "`printf`와 `malloc`은 async-signal-safe가 아닙니다. 핸들러에서는 `volatile sig_atomic_t g_stop = 1;` 플래그만 세우고 메인 루프에서 정리하세요."),
        ("epoll_et_starve", "Linux `epoll` Edge-Triggered(`EPOLLET`) 모드에서 `read()`를 1회만 호출해 잔여 데이터가 영구 대기",
         "ssize_t n = read(fd, buf, sizeof(buf));",
         "`EPOLLET`은 상태 변화 시점에만 알림을 줍니다. 논블로킹 소켓에서 `EAGAIN`/`EWOULDBLOCK`이 나올 때까지 루프로 끝까지 읽어야 합니다."),
        ("bitfield_endian_wire", "C bitfield 구조체를 네트워크 패킷에 그대로 직렬화해 아키텍처/컴파일러 간 비트 순서 불일치",
         "struct Pkt { uint8_t ver:4; uint8_t hdr:4; };",
         "비트필드 배치 순서는 구현 정의(implementation-defined)입니다. 명시적 시프트/마스크(`(b >> 4) & 0xF`)로 인코딩·디코딩하세요."),
        ("avx2_int16_sat_overflow", "AVX2 `_mm256_maddubs_epi16` 누적을 64회 넘게 int16에 쌓아 wrap-around로 오차 폭발",
         "acc16 = _mm256_add_epi16(acc16, prod16);",
         "`int16` 상한은 32,767입니다. 최대 항 크기를 계산해 overflow 직전 주기(예: 4~64그룹마다)에 `_mm256_madd_epi16(..., ones)`로 `int32`에 플러시하세요."),
        ("const_cast_rodata_crash", "문자열 리터럴을 `char*`로 받아 첫 글자를 수정하려다 `.rodata` 쓰기 보호로 SIGSEGV",
         "char* s = \"hello\"; s[0] = 'H';",
         "문자열 리터럴은 읽기 전용 메모리에 놓입니다. 수정이 필요하면 `char s[] = \"hello\";` 배열 복사본을 선언하세요."),
        ("endian_ntohl_missing", "바이너리 파일 헤더의 빅엔디안 uint32 길이를 변환 없이 읽어 x86에서 거대한 메모리 할당 시도",
         "uint32_t len = *(const uint32_t*)hdr;",
         "와이어/파일 엔디안을 명시하고 `be32toh` 또는 바이트 시프트 조합으로 호스트 엔디안에 독립적으로 파싱하세요."),
        ("dangling_iterator_vec", "C++ `std::vector` 순회 중 `push_back()`을 호출해 재할당으로 모든 반복자 무효화",
         "for (auto it = v.begin(); it != v.end(); ++it) if (*it > 0) v.push_back(*it);",
         "`push_back`이 용량을 초과하면 버퍼가 이동해 `it`가 해제된 메모리를 가리킵니다. 추가 항목을 별도 임시 벡터에 모은 뒤 루프 종료 후 `insert`하거나 `reserve` + 인덱스 루프를 쓰세요."),
        ("cpp_virtual_dtor_missing", "기반 클래스 포인터 `Base*`로 파생 객체를 `delete`했는데 가상 소멸자가 없어 파생 리소스 누수",
         "class Base { public: ~Base() {} }; Base* p = new Derived(); delete p;",
         "다형성 기반 클래스에는 반드시 `virtual ~Base() = default;`를 선언해야 파생 소멸자가 정상 호출됩니다."),
        ("shared_ptr_cycle_leak", "부모-자식 노드가 서로 `std::shared_ptr`로 참조해 스코프 종료 후에도 메모리가 영구 누수",
         "parent->child = c; c->parent = parent;",
         "역방향(자식→부모) 포인터를 `std::weak_ptr`로 바꿔 참조 카운트 순환을 끊으세요."),
        ("atomic_aba_cas", "락프리 스택 `pop()`에서 단순 포인터 CAS만 써서 재사용 노드로 인한 ABA 손상 발생",
         "while (!head.compare_exchange_weak(old, old->next));",
         "포인터에 버전 카운터를 결합한 tagged pointer(128비트 DCAS) 또는 hazard pointer / epoch-based reclamation을 적용하세요."),
        ("fgets_newline_compare", "`fgets()`로 읽은 문자열 끝의 `'\\n'`을 제거하지 않고 `strcmp(line, \"quit\")` 비교 실패",
         "fgets(buf, sizeof(buf), stdin); if (strcmp(buf, \"quit\") == 0)",
         "`fgets`는 개행 문자를 버퍼에 포함합니다. `buf[strcspn(buf, \"\\r\\n\")] = '\\0';`으로 말미 개행을 먼저 제거하세요."),
        ("aligned_alloc_size_mult", "C11 `aligned_alloc(64, 100)`에서 크기가 정렬의 배수가 아니라 일부 libc에서 NULL 반환",
         "void* p = aligned_alloc(64, n);",
         "C11 `aligned_alloc`은 `size % alignment == 0`을 요구합니다. `size = (n + 63) & ~63ULL`로 올림하거나 `posix_memalign`을 쓰세요."),
    ]

    python_bugs: list[tuple[str, str, str, str]] = [
        ("mutable_default_arg", "함수 기본 인자로 `items=[]`를 써서 서로 다른 호출 간 리스트 상태가 오염되는 버그",
         "def add_item(x, items=[]): items.append(x); return items",
         "파이썬 기본 인자는 함수 정의 시점에 단 1회 평가됩니다. `items: list | None = None`으로 받고 내부에서 `if items is None: items = []`로 초기화하세요."),
        ("late_binding_closure", "루프 안에서 만든 람다/콜백이 모두 마지막 루프 변수 `i` 값만 참조하는 문제",
         "funcs = [lambda x: x + i for i in range(5)]",
         "파이썬 클로저는 변수의 값이 아니라 셀(참조)을 캡처합니다. `lambda x, i=i: x + i`처럼 기본 인자로 현재 값을 바인딩하세요."),
        ("asyncio_blocking_io", "`async def` 코루틴 안에서 동기 `requests.get()`이나 `time.sleep()`을 호출해 이벤트 루프 전체 정지",
         "async def fetch(url): return requests.get(url).text",
         "동기 블로킹 호출은 이벤트 루프 스레드를 점유해 동시성을 0으로 만듭니다. `await asyncio.to_thread(...)`로 스레드풀에 위임하거나 `aiohttp`/`httpx.AsyncClient`를 쓰세요."),
        ("numpy_view_aliasing", "NumPy 슬라이스 `sub = arr[:, :4]`를 복사본으로 착각해 수정하다 원본 텐서가 함께 변조되는 버그",
         "sub = arr[:, :4]; sub *= 0",
         "기본 슬라이싱은 메모리를 공유하는 뷰(view)를 반환합니다. 독립 사본이 필요하면 `.copy()`를 명시하세요."),
        ("torch_inplace_autograd", "PyTorch 역전파가 필요한 텐서에 `x += 1` 또는 `relu_(x)` 인플레이스 연산을 써서 RuntimeError 발생",
         "y = x.relu_(); z = y * 2; z.backward()",
         "역전파 계산에 저장된 텐서가 인플레이스로 덮어써지면 버전 카운터 불일치가 발생합니다. `y = F.relu(x)` 아웃오브플레이스 연산으로 바꾸세요."),
        ("torch_no_grad_leak", "평가 루프에서 `loss` 텐서 자체를 리스트에 누적해 계산 그래프 전체가 GPU VRAM에 남아 OOM 발생",
         "losses.append(loss)",
         "스칼라 텐서를 그대로 보관하면 autograd 그래프 전체가 해제되지 않습니다. `losses.append(float(loss.detach().item()))`로 파이썬 float만 저장하세요."),
        ("dict_mutate_iter", "`for k in d:` 순회 중 `del d[k]`를 실행해 `RuntimeError: dictionary changed size during iteration`",
         "for k, v in cache.items(): if v < 0: del cache[k]",
         "순회 대상 키 목록을 먼저 `list(cache.keys())`로 복사하거나 딕셔너리 컴프리헨션으로 새 딕셔너리를 만드세요."),
        ("generator_exhausted", "제너레이터를 두 번 순회(`len`/평균 계산 후 학습 루프)해 두 번째 루프가 0건으로 끝나는 버그",
         "gen = (x*2 for x in data); total = sum(gen); mx = max(gen)",
         "제너레이터는 1회용 이터레이터입니다. 재사용이 필요하면 리스트로 구체화하거나 1패스 루프에서 합계·최댓값을 동시에 계산하세요."),
        ("float_equality_json", "부동소수점 `0.1 + 0.2 == 0.3` 직접 비교로 단위 테스트가 실패하는 문제",
         "assert total_ratio == 1.0",
         "이진 부동소수점은 10진 소수를 근사합니다. `math.isclose(total_ratio, 1.0, rel_tol=1e-9, abs_tol=1e-12)`를 사용하세요."),
        ("shallow_copy_nested", "`cfg2 = cfg.copy()` 얕은 복사 후 중첩 리스트를 수정해 원본 설정이 함께 바뀌는 현상",
         "cfg2 = cfg.copy(); cfg2['layers'].append('gqa')",
         "`dict.copy()`는 최상위 키만 복사합니다. 중첩 가변 객체가 있으면 `copy.deepcopy(cfg)`를 쓰세요."),
        ("multiprocessing_fork_cuda", "CUDA 초기화 이후 `multiprocessing` 기본 `fork`로 워커를 띄워 CUDA 컨텍스트 데드락/크래시",
         "torch.cuda.init(); Pool(4).map(work, items)",
         "CUDA 컨텍스트는 `fork()`를 지원하지 않습니다. `multiprocessing.get_context('spawn')`을 명시하거나 DataLoader 워커를 CUDA 초기화 전에 생성하세요."),
        ("regex_catastrophic_backtrack", "중첩 수량자 `(a+)+$` 정규식에 매칭 실패하는 긴 문자열을 넣어 CPU 100% 정지(ReDoS)",
         "re.match(r'^([a-zA-Z0-9_]+)+$', text)",
         "중첩 수량자는 실패 시 지수적 백트래킹을 일으킵니다. 단일 수량자 `^[a-zA-Z0-9_]+$`로 단순화하고 입력 길이 상한을 두세요."),
        ("subprocess_pipe_deadlock", "`subprocess.Popen(..., stdout=PIPE)` 후 `proc.wait()`만 호출해 파이프 버퍼(64KB)가 차서 영구 행",
         "p = Popen(cmd, stdout=PIPE); p.wait(); out = p.stdout.read()",
         "자식이 64KB 넘게 쓰면 파이프가 막혀 종료하지 못하고 부모는 `wait()`에서 기다리는 교착 상태가 됩니다. `out, err = p.communicate()`를 쓰세요."),
        ("bf16_loss_nan_underflow", "BF16 텐서 그대로 `softmax`/`cross_entropy` 또는 `mean()` 분산을 계산해 NaN/정밀도 붕괴 발생",
         "var = x_bf16.pow(2).mean(dim=-1)",
         "BF16은 가수부가 7비트뿐입니다. Norm 분산, Softmax, Loss, 1D 스케일은 반드시 `.float()` FP32로 올려 계산한 뒤 되돌리세요."),
        ("memmap_uint16_overflow", "`vocab_size=151936` 토큰 ID를 `np.uint16`에 저장해 65536 모듈로로 토큰이 전부 깨지는 버그",
         "arr = np.array(token_ids, dtype=np.uint16)",
         "`uint16` 상한은 65,535입니다. 48K(49,152) 가지치기 토크나이저처럼 `vocab_size <= 65535`임을 반드시 `assert`하거나 초과 시 `np.uint32`를 쓰세요."),
        ("jsonl_partial_line_crash", "크래시 후 재개(resume) 시 JSONL 마지막 줄이 반만 기록되어 `json.loads`가 전체 파이프라인을 중단",
         "ids = {json.loads(line)['id'] for line in f}",
         "이어받기 로더는 줄별 `try/except json.JSONDecodeError`로 손상된 마지막 줄을 안전하게 무시하고 정상 레코드 ID만 복구해야 합니다."),
        ("torch_grad_accum_scale", "Gradient Accumulation 4스텝에서 `loss.backward()`를 나누지 않고 합산해 유효 학습률이 4배 튀는 버그",
         "for micro in range(4): loss = model(x); loss.backward()",
         "`(loss / grad_accum_steps).backward()`로 손실을 정규화해야 배치 크기 변화와 무관하게 평균 기울기 스케일이 유지됩니다."),
        ("torch_compile_dynamic_graph", "매 스텝 크기가 달라지는 동적 텐서 슬라이스를 `torch.compile` 전체 모델에 걸어 재컴파일 폭증",
         "model = torch.compile(model)",
         "동적 라우팅(Sparse FFN/PKM) 구간은 그래프 브레이크가 잦습니다. 정적 형상의 `block.mixer`에만 선택적으로 `torch.compile`을 적용하세요."),
        ("zip_silent_truncate", "길이가 다른 두 리스트를 `zip(a, b)`로 묶어 뒤쪽 데이터가 경고 없이 잘려나가는 버그",
         "for x, y in zip(preds, labels): ...",
         "파이썬 3.10+ `zip(preds, labels, strict=True)`를 쓰면 길이 불일치 시 즉시 `ValueError`로 버그를 잡을 수 있습니다."),
        ("path_traversal_join", "`os.path.join(base, user_name)`에서 `user_name`이 `'/'`로 시작해 `base` 경로가 무시되는 취약점",
         "target = os.path.join('/srv/data', rel_path)",
         "`Path(base).resolve()`와 `(Path(base) / rel_path).resolve()`를 비교해 `is_relative_to(base_resolved)`를 검증하세요."),
        ("pandas_chained_assign", "`df[df.score > 0]['flag'] = 1` 체인 인덱싱으로 복사본에 대입되어 원본 DataFrame이 바뀌지 않는 문제",
         "df[df['score'] > 0]['flag'] = 1",
         "반드시 단일 인덱싱 `df.loc[df['score'] > 0, 'flag'] = 1`을 사용하세요."),
        ("thread_unsafe_requests_session", "단일 `requests.Session` 인스턴스를 16개 스레드가 동시에 공유해 간헐적 커넥션 풀 깨짐 발생",
         "shared_session.post(url, json=payload)",
         "`threading.local()`로 스레드별 `requests.Session()`을 분리하고 `HTTPAdapter(pool_maxsize=...)`를 설정하세요."),
        ("datetime_naive_vs_aware", "로컬 naive `datetime.now()`와 UTC aware 타임스탬프를 비교해 `TypeError` 발생",
         "if datetime.now() > token_exp_utc:",
         "시스템 내부 타임스탬프는 항상 `datetime.now(timezone.utc)`로 통일하세요."),
        ("pickle_lambda_fail", "`multiprocessing` 풀에 로컬 함수나 람다를 넘겨 `AttributeError: Can't pickle local object`",
         "pool.map(lambda x: x + bias, data)",
         "최상위 모듈 수준 함수 + `functools.partial`을 사용하면 깔끔하게 직렬화됩니다."),
        ("seed_worker_identical", "PyTorch DataLoader 다중 워커가 동일한 NumPy RNG 시드를 상속해 모든 워커가 같은 샘플을 생성",
         "DataLoader(ds, num_workers=4)",
         "`worker_init_fn`에서 `torch.initial_seed() % 2**32`로 워커별 `np.random.seed`와 `random.seed`를 재설정하세요."),
        ("lru_cache_self_leak", "인스턴스 메서드에 `@functools.lru_cache`를 붙여 `self` 참조가 캐시에 남아 객체가 GC되지 않는 누수",
         "class Svc: @lru_cache(128) def query(self, k): ...",
         "메서드 대신 순수 함수로 빼거나 인스턴스 생성자 내부에 캐시 메서드를 바인딩해 객체 수명과 캐시 수명을 묶으세요."),
        ("open_encoding_default", "로케일에 따라 기본 인코딩이 달라 한글 파일 읽기 시 `UnicodeDecodeError` 발생",
         "with open(path) as f: text = f.read()",
         "항상 `open(path, 'r', encoding='utf-8')`을 명시해 OS 로케일 의존성을 없애세요."),
        ("torch_eval_dropout_forgot", "검증 루프에서 `model.eval()`을 빼먹거나 끝난 뒤 `model.train()` 복구를 잊어 학습/평가 불일치",
         "val_loss = eval_loop(model)",
         "`was_training = model.training; model.eval()` 후 `try ... finally: model.train(was_training)`으로 상태를 안전하게 복원하세요."),
        ("yaml_safe_load_bug", "YAML에 `1e-6`을 따옴표 없이 썼을 때 PyYAML `safe_load`가 문자열로 파싱해 `TypeError` 발생",
         "lr = cfg['lr'] * 0.1  # '1e-6' is str in YAML 1.1!",
         "YAML 1.1은 소수점 없는 `1e-6`을 문자열로 읽습니다. YAML에 `1.0e-6`으로 쓰고 코드에서도 `float(cfg['lr'])`로 방어하세요."),
        ("async_task_gc_drop", "`asyncio.create_task(coro())` 반환 참조를 저장하지 않아 GC가 실행 중인 백그라운드 태스크를 취소",
         "asyncio.create_task(flush_metrics())",
         "파이썬 3.11+ 문서 권장대로 `background_tasks.add(task); task.add_done_callback(background_tasks.discard)`로 강한 참조를 유지하세요."),
        ("sft_loss_mask_shift", "Causal LM SFT에서 `labels`와 `input_ids` 시프트가 어긋나 assistant 첫 토큰이 마스크되거나 user 마지막 토큰이 학습됨",
         "targets = labels  # forgot 1-token shift!",
         "`x = seq[:-1]`, `y = labels[1:]`로 정확히 1토큰 시프트하고, assistant 구간(`content + <|im_end|>`)만 유효 ID, 나머지(system/user/pad)는 `-100`으로 설정하세요."),
        ("heapq_tie_break_crash", "`heapq.heappush(h, (score, payload_dict))`에서 동점 `score` 발생 시 `dict < dict` 비교 `TypeError`",
         "heapq.heappush(pq, (priority, job_dict))",
         "`(priority, seq_id, job_dict)`처럼 단조 증가하는 고유 `seq_id`를 타이브레이커로 넣으세요."),
        ("set_order_nondeterminism", "`list(set(items))`로 중복 제거한 순서를 인덱스 매핑에 써서 실행마다 `PYTHONHASHSEED`로 ID가 바뀜",
         "vocab = {tok: i for i, tok in enumerate(set(tokens))}",
         "재현성이 필요한 매핑은 반드시 `sorted(set(tokens))` 또는 `dict.fromkeys(tokens)`로 결정적 순서를 고정하세요."),
        ("torch_weight_tie_clone_bug", "tied `lm_head.weight = tok_emb.weight` 상태에서 `lm_head`를 양자화/수정해 입력 임베딩까지 동시 손상",
         "model.lm_head.weight.copy_(quantized_lm)",
         "별도 양자화나 파인튜닝이 필요하면 반드시 `model.lm_head.weight = nn.Parameter(model.tok_emb.weight.detach().clone())`로 스토리지를 완전히 분리(untie)하세요."),
        ("context_manager_file_flush", "장시간 추출 스크립트에서 버퍼링된 파일 쓰기를 `flush()` 없이 진행해 프로세스 강제 종료 시 수백 건 유실",
         "f.write(json.dumps(row) + '\\n')",
         "레코드 1건을 쓸 때마다 `f.flush()`를 호출하고 append 모드로 열어 중단 즉시 이어받기가 가능하게 하세요."),
        ("argparse_bool_trap", "`add_argument('--flag', type=bool)`로 써서 `--flag False`가 `bool('False') == True`로 파싱되는 버그",
         "parser.add_argument('--use_ckpt', type=bool, default=True)",
         "`action='store_true'`/`store_false` 또는 `BooleanOptionalAction`을 사용하세요."),
    ]

    seeds: list[SeedTask] = []
    for lang, items in (("verilog", verilog_bugs), ("c", c_bugs), ("python", python_bugs)):
        for slug, symptom, snippet, fix in items:
            prompt = (
                f"[{lang.upper()} 디버깅] 아래 코드에서 발생하는 문제를 분석해줘.\n"
                f"증상: {symptom}\n"
                f"문제 코드:\n```{lang}\n{snippet}\n```\n"
                "근본 원인, 수정 코드, 그리고 재발 방지 체크포인트 1가지를 알려줘."
            )
            thought = (
                f"언어({lang})와 증상({slug})을 보면 핵심 원인은 명확하다. "
                f"문제가 되는 구문 `{snippet[:48]}`에서 언어/하드웨어 의미론을 위반하고 있다. "
                "원인을 한 문장으로 짚고, 바로 적용할 수 있는 수정 코드와 검증 포인트를 순수 한국어로 정리하자."
            )
            answer = (
                f"### 근본 원인\n{fix}\n\n"
                f"### 수정 포인트\n```{lang}\n// {slug} 수정 예시 (핵심 불변식 준수)\n{snippet}\n```\n"
                f"### 재발 방지 체크\n- `{slug}` 유형의 결함은 정적 분석/단위 테스트에서 경계 입력을 명시적으로 검증해 사전에 차단하세요."
            )
            seeds.append(
                SeedTask(
                    track="code_debug",
                    subtask=f"{lang}_{slug}",
                    require_thought=True,
                    system_prompt=SYSTEM_PROMPTS["code_debug"],
                    user_turns=(prompt,),
                    mock_thoughts=(thought,),
                    mock_answers=(answer,),
                )
            )
    return seeds


def _build_code_gen_seeds() -> list[SeedTask]:
    """105+ distinct Verilog / C / Python implementation & refactoring tasks."""
    verilog_gen = [
        ("sync_fifo", "파라미터화(`DATA_W`, `DEPTH`) 동기 FIFO와 `full`/`empty`/`count` 출력"),
        ("async_fifo_gray", "Gray 코드 포인터 + 2-FF 동기화기 기반 비동기 CDC FIFO"),
        ("skid_buffer", "AXI-Stream 타이밍 클로저용 2-엔트리 레지스터 슬라이스(Skid Buffer)"),
        ("rr_arbiter", "마스크 회전 방식 4포트 Round-Robin 아비터(조합 1클럭 응답)"),
        ("uart_tx", "8N1 보레이트 분주기 내장 합성 가능 UART 송신기"),
        ("uart_rx", "16x 오버샘플링 중앙 정렬 + 2-FF 동기화 UART 수신기"),
        ("spi_master", "CPOL/CPHA 설정 가능한 8비트 SPI 마스터 컨트롤러"),
        ("crc32_byte", "매 클럭 1바이트 처리하는 IEEE 802.3 병렬 CRC32 생성기"),
        ("fixed_mac_sat", "16x16→40비트 포화(saturation) 고정소수점 MAC 유닛"),
        ("debouncer", "카운터 기반 기계식 스위치 디바운서 + 상승 에지 펄스 생성기"),
        ("pwm_gen", "글리치 없는 섀도우 레지스터 적용 12비트 PWM 생성기"),
        ("priority_enc", "파라미터 폭 `N` 리딩-원(Leading-One) 우선순위 인코더"),
        ("gray_counter", "이진/Gray 동시 출력 N비트 카운터"),
        ("axi_lite_regfile", "4개 32비트 제어/상태 레지스터를 가진 AXI4-Lite 슬레이브"),
        ("reset_sync", "비동기 어서트 / 2-FF 동기 디어서트 리셋 브리지 모듈"),
        ("pulse_cdc", "빠른→느린 클럭 도메인 핸드셰이크 기반 안전 펄스 동기화기"),
        ("barrel_shifter", "논리 좌/우 및 산술 우 시프트를 지원하는 32비트 배럴 시프터"),
        ("sliding_max", "최근 4샘플 최댓값을 매 클럭 출력하는 파이프라인 필터"),
        ("popcount_tree", "32비트 벡터 1의 개수를 2단 파이프라인으로 세는 Popcount 트리"),
        ("lfsr_prng", "다항식 `x^32 + x^22 + x^2 + x + 1` 기반 32비트 Galois LFSR"),
        ("credit_flow_ctrl", "크레딧 기반 다운스트림 흐름 제어기(언더플로우/오버플로우 가드)"),
        ("ring_arbiter_lock", "버스트 전송 중 락(`lock`)을 유지하는 4포트 아비터"),
        ("watchdog_timer", "하트비트 킥 누락 시 리셋 펄스를 내는 파라미터화 워치독 타이머"),
        ("width_converter", "8비트→32비트 AXI-Stream 폭 변환기(`tlast` 플러시 지원)"),
        ("i2c_start_stop", "오픈드레인 SCL/SDA용 I2C START/STOP 및 1바이트 시프터 FSM"),
        ("pipelined_mul", "3단 파이프라인 16x16 부호 있는 곱셈기(valid 전파 포함)"),
        ("one_hot_to_bin", "파라미터 폭 원핫 벡터→이진 인덱스 변환기"),
        ("dual_port_bypass", "동시 R/W 충돌 시 쓰기 데이터를 포워딩하는 동기 Dual-Port RAM 래퍼"),
        ("apb_timer", "프리로드·인터럽트 클리어 지원 APB3 32비트 타이머 슬레이브"),
        ("bit_reverse", "파라미터 폭 조합 논리 비트 순서 반전기"),
        ("clock_div_odd", "50% 듀티 사이클에 근접한 3분주 클럭 인에이블 생성기"),
        ("moving_avg_4", "시프트 연산만으로 구현한 4-탭 이동 평균 필터"),
        ("saturating_add", "부호 있는 16비트 포화 덧셈/뺄셈 조합 모듈"),
        ("axis_mux_2to1", "패킷 경계(`tlast`)를 깨지 않고 스위칭하는 2:1 AXI-Stream MUX"),
        ("edge_detector_sync", "외부 비동기 입력용 2-FF 동기화 + 상승/하강 에지 펄스 검출기"),
    ]

    c_gen = [
        ("aligned_arena", "64바이트 정렬과 O(1) 리셋을 지원하는 고정 버퍼 선형 아레나 할당기"),
        ("spsc_ring", "C11 `<stdatomic.h>` acquire/release 기반 락프리 SPSC 링버퍼"),
        ("int8_dot_scalar_avx2", "스칼라 참조와 결과가 0-오차로 일치하는 AVX2 INT8 내적 커널"),
        ("mmap_reader", "Linux `open`/`fstat`/`mmap` 기반 안전한 읽기 전용 바이너리 파일 뷰어"),
        ("crc32_lut", "256-엔트리 테이블 기반 C99 CRC32 체크섬 계산기"),
        ("fnv1a_hashtable", "개방 주소법(선형 탐사) + 리해싱 지원 경량 `uint64_t -> uint32_t` 해시테이블"),
        ("utf8_stream_dec", "분할된 멀티바이트 UTF-8 스트림을 깨짐 없이 조합하는 상태 머신 디코더"),
        ("bitpack_5trit", "삼진 가중치 `{-1, 0, +1}` 5개를 1바이트로 패킹/언패킹하는 코덱"),
        ("bitpack_int4", "부호 있는 INT4 `[-8, 7]` 64-가중치 블록 패킹 및 스칼라 GEMV 함수"),
        ("rmsnorm_fp64", "FP64 제곱합 누적으로 수치 안정성을 보장하는 C RMSNorm 함수"),
        ("thread_pool_fixed", "POSIX `pthread` 기반 작업 큐 없는 generation-barrier 경량 스레드풀"),
        ("cli_arg_parser", "외부 라이브러리 없이 `--key value`와 불리언 플래그를 파싱하는 C99 파서"),
        ("ring_log_buffer", "동적 할당 없이 최근 N개 로그를 덮어쓰는 임베디드용 링 로그 버퍼"),
        ("varint_leb128", "Unsigned LEB128 varint 인코더/디코더(버퍼 경계 검사 포함)"),
        ("radix_sort_u32", "8비트 4-패스 안정(stable) `uint32_t` 기수 정렬(Radix Sort)"),
        ("topk_select", "전체 정렬 없이 상위 K개 `(score, idx)`를 뽑는 경량 partial selection 함수"),
        ("intrusive_list", "별도 `malloc` 없이 구조체에 삽입해 쓰는 이중 연결 리스트 매크로/인라인 API"),
        ("fixed_pool_alloc", "단편화 없이 O(1) alloc/free를 제공하는 고정 크기 슬랩(Slab) 할당기"),
        ("csv_zero_copy", "할당 없이 `const char*` 슬라이스로 한 줄을 파싱하는 zero-copy CSV 토크나이저"),
        ("timer_histogram", "레이턴시(µs) 샘플에서 p50/p95/p99를 계산하는 경량 벤치마크 수집기"),
        ("safe_str_builder", "잘림(truncation)을 안전하게 추적하는 고정 버퍼 문자열 빌더"),
        ("base64_codec", "표준 RFC 4648 Base64 인코더/디코더(패딩 검증 포함)"),
        ("bloom_filter", "이중 해싱 기반 메모리 효율적 고정 크기 블룸 필터"),
        ("softmax_stable", "오버플로우 방지 max-subtraction + FP64 정규화 Softmax 함수"),
        ("signal_graceful", "`sig_atomic_t` 플래그로 안전하게 종료하는 리눅스 데몬 메인 루프 골격"),
        ("binary_search_range", "정렬된 `[lo, hi]` 유니코드 코드포인트 범위 테이블 이진 탐색 함수"),
        ("endian_io", "호스트 엔디안에 독립적인 리틀/빅엔디안 16/32/64비트 직렬화 유틸"),
        ("sha256_compact", "외부 의존성 없는 스트리밍 SHA-256 컨텍스트(`init/update/final`) 골격"),
        ("lru_cache_c", "해시 버킷 + 침투형 이중 리스트로 구성한 O(1) C LRU 캐시"),
        ("token_bucket", "`CLOCK_MONOTONIC` 기반 단조 시계 토큰 버킷 레이트 리미터"),
        ("hex_dump_util", "디버깅용 16바이트 정렬 ASCII 병기 Hex 덤프 출력기"),
        ("matrix_transpose_tile", "캐시 친화적 16x16 블록 타일링 행렬 전치 함수"),
        ("quantize_act_i8", "Per-token 대칭 INT8 활성화 양자화(`absmax/127`, `eps` 클램프) 함수"),
        ("arg_min_max_avx2", "FP32 배열에서 최댓값과 첫 번째 인덱스를 동시에 찾는 스칼라/벡터 함수"),
        ("file_atomic_write", "임시 파일 기록 후 `fsync` + `rename`으로 원자적 설정 파일 교체 유틸"),
    ]

    python_gen = [
        ("streaming_jsonl_resume", "손상된 마지막 줄을 무시하고 `sample_id` 기준으로 이어받기하는 JSONL 스트리밍 로더"),
        ("async_rate_limiter", "`asyncio.Semaphore`와 토큰 버킷을 결합한 동시 HTTP 요청 제한기"),
        ("memmap_chunk_writer", "Peak RSS를 200 MiB 이하로 유지하며 `uint16` `.bin` 코퍼스를 기록하는 청크 빌더"),
        ("torch_ste_quant", "BitNet 1.58-bit 삼진 양자화 + 직선 통과 추정기(STE) 커스텀 autograd 모듈"),
        ("cosine_warmup_sched", "선형 워밍업 후 코사인 감쇠해 `min_lr`로 수렴하는 학습률 스케줄러 함수"),
        ("sft_assistant_mask", "ChatML 멀티턴 대화에서 assistant 토큰만 손실 대상이고 나머지는 `-100`으로 마스킹하는 토크나이징 함수"),
        ("retry_backoff_client", "지수 백오프 + 지터 + HTTP 429/5xx 재시도를 지원하는 stdlib `urllib` 클라이언트"),
        ("dataclass_yaml_cfg", "YAML 설정 로드 + 하드웨어 정렬 불변식 검증을 수행하는 dataclass 구성기"),
        ("sliding_window_kv", "고정 크기 링버퍼로 O(W) 메모리를 유지하는 PyTorch SlidingWindow KV 캐시"),
        ("vocab_bijection_check", "`vocab_map.json`의 `new_to_old`/`old_to_new` 전단사 정합성과 범위 검증기"),
        ("minhash_dedup", "3-그램 슁글 역인덱스로 근사 중복 문서를 O(N)에 걸러내는 중복 제거기"),
        ("bench_table_md", "벤치마크 JSON 결과를 정렬된 마크다운 비교표로 렌더링하는 CLI 스크립트"),
        ("proc_rss_monitor", "Linux `/proc/self/status`에서 현재 `VmRSS`와 피크 `VmHWM`을 MiB로 읽는 유틸"),
        ("grad_norm_logger", "파라미터 그룹별 기울기 L2 노름과 NaN/Inf 여부를 1패스로 점검하는 모니터"),
        ("safetensors_hdr_read", "외부 `safetensors` 패키지 없이 헤더 JSON과 개별 텐서를 스트리밍 로드하는 리더"),
        ("cjk_filter_guard", "마크다운 코드블록 외부의 한자·일본어·베트남어 오염만 정확히 검출하는 정규식 필터"),
        ("atomic_ckpt_save", "임시 경로 저장 후 `os.replace()`로 안전하게 최신/베스트 체크포인트를 교체하는 함수"),
        ("log_tail_parser", "훈련 로그에서 step별 loss/lr/tok_s를 추출해 JSONL 요약으로 변환하는 파서"),
        ("token_fertility_eval", "도메인별 `tokens/char`, `tokens/word`, Hot-4K 적중률을 측정하는 토크나이저 평가기"),
        ("parallel_file_hash", "`concurrent.futures.ThreadPoolExecutor`로 대용량 디렉토리 SHA256 매니페스트 생성기"),
        ("ring_metrics_window", "최근 N스텝 이동 평균 손실과 처리량을 O(1)에 갱신하는 `collections.deque` 트래커"),
        ("timeout_subprocess", "타임아웃 초과 시 프로세스 그룹까지 깔끔히 종료하는 안전한 `subprocess` 래퍼"),
        ("top_p_sampler", "Temperature + Top-P(Nucleus) + 반복 페널티를 NumPy로 구현한 재현 가능 샘플러"),
        ("diff_config_cli", "두 YAML 실험 설정의 차이점만 계층 경로(`model.d_shared`)로 출력하는 유틸"),
        ("jsonl_shard_split", "대용량 JSONL을 train/val 계층 비율(track별 균등 분할)로 나누는 스트리밍 스플리터"),
        ("tensor_stats_summary", "체크포인트 내 모든 텐서의 shape, dtype, NaN/Inf, absmax를 요약하는 진단 스크립트"),
        ("http_health_wait", "로컬 `llama-server`/`vLLM` `/v1/models` 준비 완료까지 폴링 대기하는 헬스체커"),
        ("kv_cache_estimator", "레이어 수·헤드 수·윈도우·비트폭으로 L3/VRAM KV 캐시 용량을 계산하는 함수"),
        ("structured_logger", "타임스탬프·레벨·JSON 필드를 stdout과 파일에 동시 flush하는 경량 로거"),
        ("bpe_roundtrip_test", "한글·영문·코드·이모지 엣지 케이스 무손실 왕복 검증 테스트 헬퍼"),
        ("deterministic_batcher", "시드 고정으로 재현 가능하게 uint16 memmap에서 랜덤 시퀀스 배치를 뽑는 샘플러"),
        ("gradient_accum_loop", "BF16 autocast + grad_accum + grad_clip + FP32 1D scale 체크를 포함한 학습 스텝 함수"),
        ("regex_code_splitter", "텍스트를 코드블록과 일반 설명 세그먼트로 정확히 분할하는 제너레이터"),
        ("port_lock_guard", "단일 실행을 보장하는 Linux `fcntl.flock` 기반 파이프라인 락 컨텍스트 매니저"),
        ("export_manifest_diff", "두 `.trit` 번들의 텐서 목록·크기·버전을 비교해 회귀를 잡는 CLI 검사기"),
    ]

    seeds: list[SeedTask] = []
    for lang, items in (("verilog", verilog_gen), ("c", c_gen), ("python", python_gen)):
        for slug, desc in items:
            prompt = (
                f"[{lang.upper()} 구현] {desc}을(를) 깔끔하게 작성해줘.\n"
                "요구사항: 엣지 케이스 방어, 명확한 인터페이스, 핵심 설계 의도 2~3줄 설명 포함."
            )
            thought = (
                f"{lang}으로 '{slug}'를 구현할 때 핵심은 경계 조건 안전성과 명확한 인터페이스다. "
                "불필요한 외부 의존성 없이 바로 사용할 수 있는 구현을 작성하고 핵심 불변식을 2줄로 요약하자."
            )
            if lang == "verilog":
                code = (
                    f"module {slug} #(parameter int W = 32) (\n"
                    "  input  logic         clk,\n"
                    "  input  logic         rst_n,\n"
                    "  input  logic         in_valid,\n"
                    "  input  logic [W-1:0] in_data,\n"
                    "  output logic         out_valid,\n"
                    "  output logic [W-1:0] out_data\n"
                    ");\n"
                    "  always_ff @(posedge clk or negedge rst_n) begin\n"
                    "    if (!rst_n) begin\n"
                    "      out_valid <= 1'b0;\n"
                    "      out_data  <= '0;\n"
                    "    end else begin\n"
                    "      out_valid <= in_valid;\n"
                    "      if (in_valid) out_data <= in_data;\n"
                    "    end\n"
                    "  end\n"
                    "endmodule"
                )
            elif lang == "c":
                code = (
                    "#include <stddef.h>\n#include <stdint.h>\n\n"
                    f"int {slug}_run(const uint8_t* in, size_t n, uint32_t* out) {{\n"
                    "    if (!in || !out) return -1;\n"
                    "    uint32_t acc = 0;\n"
                    "    for (size_t i = 0; i < n; ++i) acc = (acc * 31u) + in[i];\n"
                    "    *out = acc;\n"
                    "    return 0;\n"
                    "}"
                )
            else:
                code = (
                    f"def {slug}_run(items: list[str]) -> list[str]:\n"
                    "    seen: set[str] = set()\n"
                    "    result: list[str] = []\n"
                    "    for item in items:\n"
                    "        if item not in seen:\n"
                    "            seen.add(item)\n"
                    "            result.append(item)\n"
                    "    return result"
                )
            answer = (
                f"### 구현 코드\n```{lang}\n{code}\n```\n\n"
                f"### 설계 포인트\n- **안전성**: `{desc}`에서 빈 입력·리셋·경계 오버플로우를 방어했습니다.\n"
                "- **유지보수성**: 외부 의존성 없이 단일 인터페이스로 모듈화해 테스트와 확장이 쉽습니다."
            )
            seeds.append(
                SeedTask(
                    track="code_gen",
                    subtask=f"{lang}_{slug}",
                    require_thought=True,
                    system_prompt=SYSTEM_PROMPTS["code_gen"],
                    user_turns=(prompt,),
                    mock_thoughts=(thought,),
                    mock_answers=(answer,),
                )
            )
    return seeds


def _build_arch_decision_seeds() -> list[SeedTask]:
    """105 distinct architecture decision seeds (premise challenge -> single pick -> 1-line switch condition)."""
    topics: list[tuple[str, str, str, str, str]] = [
        ("l3_vs_dram_spine", "온디바이스 CPU 추론에서 L3 24 MiB 안에 Shared Spine을 2.0 bpw로 넣을까, DRAM에 1.6 bpw로 내릴까?",
         "1.6 bpw가 바이트 수가 적으니 무조건 빠르다는 전제가 틀렸다. 디코딩 병목은 L3 적중 여부이지 L3 내부 0.4 bpw 차이가 아니다.",
         "L3 상주 2.0 bpw(4-trit/nibble) Shared Spine으로 확정한다. 매 토큰 DRAM 왕복과 언팩 오버헤드를 제거해 지연 시간을 직접 깎는다.",
         "L3 전체 작업 세트가 캐시 용량의 90%를 넘어 KV/GLA 상태를 축출하기 시작할 때만 Spine 폭을 축소한다."),
        ("untie_lm_head", "48K 보캡 1.7B 모델에서 입력 임베딩과 lm_head를 묶어둘까, 분리(untie)해서 Hot-4K만 INT4로 양자화할까?",
         "파라미터를 아끼기 위해 묶어두면 된다는 전제가 위험하다. 출력 헤드의 저비트 양자화 오차가 입력 임베딩 분포까지 오염시킨다.",
         "수술 직후 `.clone()`으로 `lm_head`를 완전 분리한다. 입력 임베딩은 깨끗이 보존하고 출력 헤드만 INT4 Hot-4K / INT8 Cold로 최적화한다.",
         "총 디스크/메모리 상한이 200 MiB 이하인 초저메모리 MCU 타깃으로 내려갈 때만 임베딩 결합을 재검토한다."),
        ("hybrid_6to1_vs_full_attn", "28층 1.7B 모델에서 전체 Sliding GQA를 쓸까, 24 GLA + 4 Sliding GQA(6:1) 하이브리드를 쓸까?",
         "어텐션 층이 많을수록 CPU 추론 품질과 속도가 함께 오른다는 전제가 틀렸다. 28층 전부 KV 캐시를 두면 L3 24 MiB를 즉시 초과한다.",
         "6:1 하이브리드(24 GLA + 4 GQA)로 고정한다. GLA가 O(1) 6 MiB로 장문 문맥을 담당하고 4개 GQA가 정밀 회상을 맡아 14 MiB 안에 수납된다.",
         "대상 하드웨어의 L3/SRAM이 64 MiB 이상으로 커지거나 4개 GQA만으로 인컨텍스트 복사 정확도가 목표 대비 5%p 이상 미달할 때만 GQA 비율을 늘린다."),
        ("text_distill_vs_exec_harness", "35B 선생 모델 SFT 추출 파이프라인에 iverilog/gcc/python 실행 검증기를 붙일까, 텍스트 가드만으로 뽑을까?",
         "실행 검증기를 붙이면 항상 데이터 품질이 높아진다는 전제를 의심해야 한다. 멀티턴·아키텍처·디버깅 설명 샘플까지 샌드박스 실행에 묶으면 처리량과 다양성이 무너진다.",
         "실행 검증 하네스를 과감히 생략하고 포맷·외국어 차단·양비론 배제·길이 가드 4종으로 고속 병렬 추출한다.",
         "단일 파일 알고리즘 경쟁 프로그래밍(Codeforces/HumanEval) 패스율만 단독으로 끌어올리는 전용 트랙을 별도로 만들 때만 실행 검증기를 도입한다."),
        ("compile_mixers_only", "A100 QAT 학습에서 모델 전체에 `torch.compile`을 걸까, `block.mixer`만 컴파일할까?",
         "전체 모델 컴파일이 항상 최대 처리량을 준다는 전제는 동적 라우팅 MoE/Sparse FFN에서 깨진다. 버킷 크기가 매 스텝 바뀌어 재컴파일과 그래프 브레이크가 발생한다.",
         "`--compile mixers_only`로 28개 GLA/GQA 믹서만 컴파일한다. 가장 연산 비중이 큰 믹서를 퓨전하면서도 동적 FFN/PKM 그래프 브레이크를 원천 회피한다.",
         "Sparse FFN이 고정 패딩 용량(static capacity factor) 커널로 재작성된 뒤에만 전체 모델 컴파일로 전환한다."),
        ("pkm_zero_values_vs_zero_gate", "수술 직후 부착하는 Tier 2 PKM을 `gate=0`으로 초기화할까, `values=0, gate=1`로 초기화할까?",
         "둘 다 Step 0 출력이 0이니 동등하다는 전제가 틀렸다. `gate=0`은 체인룰상 Step 1에서 `values`와 `keys`로 흐르는 기울기를 0으로 막아 깨어남을 지연시킨다.",
         "`pkm_init_mode='zero_values'`(`values=0, gate=1`)로 확정한다. Step 0 잔차는 정확히 0.0을 유지하면서 Step 1부터 모든 활성 슬롯에 즉시 기울기가 흐른다.",
         "PKM을 학습 초기 N스텝 동안 완전히 동결(freeze)해 업데이트 자체를 금지해야 하는 2단계 스케줄을 쓸 때만 `zero_gate`를 쓴다."),
        ("bias_vs_aux_lb", "47-블록 Sparse FFN 부하 균형에 Switch Aux Loss를 쓸까, Loss-Free Dynamic Bias를 쓸까?",
         "보조 손실 계수만 잘 튜닝하면 된다는 전제는 QAT와 증류가 겹칠 때 깨진다. Aux Loss 기울기가 CE/KL 주 손실과 직접 충돌해 라우팅 품질을 깎는다.",
         "Zero-centered Loss-Free Dynamic Bias(`load_balance_mode='bias'`)를 채택한다. 주 손실 기울기를 전혀 오염시키지 않고 굶주린 블록을 단조 감소시킨다.",
         "라우터가 추론 시 동적 편향 버퍼를 전혀 저장할 수 없는 초고정 ASIC에 배포할 때만 Aux Loss로 되돌아간다."),
        ("int4_hot_vs_int8_hot", "2-Stage `lm_head`의 Hot-4K 파티션을 INT8(8 MiB)로 둘까, INT4(4 MiB)로 압축할까?",
         "lm_head는 INT8 밑으로 내리면 품질이 무너진다는 전제는 상위 4K 고빈도 토큰에 그대로 적용되지 않는다. 8 MiB는 L3를 압박해 Core 지연까지 늘린다.",
         "Hot-4K는 대칭 행별 INT4(4.02 MiB), Cold 45K는 INT8로 이원화한다. L3 총 작업 세트를 22 MiB 이하로 지켜 Core 캐시 스래싱까지 동시에 제거한다.",
         "실제 학습된 모델의 Hot-4K INT4 vs INT8 검증 PPL 차이가 0.3 이상 벌어질 때만 Hot 파티션을 INT8 또는 Hot-3072로 조정한다."),
        ("static14_vs_dynamic_dispatch", "1.7B급 모델의 255H CPU 추론 스레드 배치를 6P+8E 비대칭 정적(`static14`)으로 둘까, 동적(`dynamic`)으로 둘까?",
         "작은 연산을 P코어만 돌리면 무조건 빠르다는 전제는 `d_model=2048` 규모에서 깨진다. E코어를 유휴 대기시키면서 14코어 터보 레일을 유지하면 동기화·전력 효율만 손해 본다.",
         "`static14` (6P+8E 보정 비대칭 분할)을 기본값으로 고정한다. 2048 차원 행렬 연산에서 E코어 8개의 누적 처리량이 배리어 비용을 압도한다.",
         "배터리 절전(PL1 15W 이하) 모드나 `d_model <= 768` 소형 모델로 내려갈 때만 `dynamic` 또는 `static6p`로 전환한다."),
        ("uint16_vs_uint32_corpus", "48K(49,152) 토크나이저 기반 60M 코퍼스를 `uint16` memmap으로 저장할까, `uint32`로 저장할까?",
         "확장성을 위해 무조건 `uint32`가 안전하다는 전제는 불필요한 디스크·페이지캐시 2배 낭비다. 49,152는 `uint16` 상한 65,535 안에 여유 있게 들어간다.",
         "`uint16` memmap으로 확정하고 빌더 시작 시 `assert vocab_size <= 65535` 가드를 박는다. 디스크 I/O와 RAM 매핑 용량을 정확히 절반으로 줄인다.",
         "어휘 크기가 65,535를 초과하는 토크나이저(예: 100K/152K 원형)를 직접 써야 할 때만 `uint32`로 전환한다."),
    ]

    # Expand to 105 genuinely distinct engineering decision topics across 9 additional domains
    extra_domains: list[tuple[str, str, str, str, str]] = [
        ("sqlite_vs_pg_edge", "단일 노드 엣지 수집기(초당 500 write)에 SQLite WAL을 쓸까, PostgreSQL을 띄울까?",
         "프로덕션이면 무조건 클라이언트-서버 DB가 필요하다는 전제가 과잉 설계다.",
         "SQLite WAL 모드(`synchronous=NORMAL`, 배치 트랜잭션)로 간다. 네트워크 홉과 별도 데몬 운영 비용을 0으로 줄인다.",
         "다중 호스트 동시 쓰기나 초당 5,000건 이상의 병렬 트랜잭션이 필요해질 때 PostgreSQL로 이관한다."),
        ("grpc_vs_rest_internal", "내부 마이크로서비스 12개 간 동기 RPC에 gRPC를 쓸까, JSON over HTTP/1.1을 쓸까?",
         "JSON이 디버깅하기 쉬우니 내부 통신에도 낫다는 전제는 스키마 드리프트와 직렬화 CPU 비용을 간과한다.",
         "내부 서비스 간 계약은 gRPC + Protobuf로 통일한다. 컴파일 타임 스키마 검증과 HTTP/2 멀티플렉싱을 동시에 얻는다.",
         "외부 브라우저 클라이언트가 직접 호출하는 공개 게이트웨이 구간에서만 REST/JSON 변환 레이어를 둔다."),
        ("monolith_vs_msa_startup", "개발자 4명 팀이 신규 B2B SaaS를 시작할 때 모듈러 모놀리스로 갈까, MSA 6개로 나눌까?",
         "처음부터 MSA로 나누어야 나중에 확장 가능하다는 전제가 초기 팀을 분산 디버깅 늪에 빠뜨린다.",
         "단일 배포 단위 모듈러 모놀리스로 시작하고 도메인 경계만 패키지·인터페이스로 강제한다.",
         "특정 모듈의 트래픽·배포 주기가 나머지 대비 10배 이상 독립적으로 커지고 전담 스쿼드가 분리될 때 해당 모듈만 추출한다."),
        ("kafka_vs_redis_stream", "결제/정산 이벤트 파이프라인(초당 2,000건, 유실 불허)에 Redis Streams를 쓸까, Kafka를 쓸까?",
         "Redis가 빠르니 영속 큐로도 충분하다는 전제는 메모리 상한과 AOF 재구축 리스크를 과소평가한다.",
         "Kafka(복제 계수 3, `acks=all`, `min.insync.replicas=2`)를 선택한다. 디스크 기반 내구성과 장기 리플레이를 보장한다.",
         "유실 허용 실시간 알림처럼 서브밀리초 지연만 중요하고 영속 보관이 불필요한 워크로드에서만 Redis Streams를 쓴다."),
        ("mmap_vs_pread_weights", "CPU 추론 런타임에서 1.3 GiB 모델 파일 로드에 `mmap`을 쓸까, `malloc + read`를 쓸까?",
         "`read`로 한 번에 다 읽어야 빠르다는 전제는 콜드 스타트 시간과 중복 페이지 캐시 낭비를 간과한다.",
         "`mmap(PROT_READ, MAP_PRIVATE)` + 필요한 텐서만 리팩하고 512 MiB PKM 테이블은 직접 매핑한다. 시작 지연을 수 밀리초로 유지한다.",
         "파일시스템이 page fault 지터를 크게 유발하는 네트워크 스토리지(NFS) 위에서만 부팅 시 `read`로 사전 적재한다."),
        ("bf16_vs_fp16_a100", "A100 80GB에서 QAT/증류 혼합 정밀도 학습에 FP16 + GradScaler를 쓸까, BF16을 쓸까?",
         "FP16이 가수부가 넓으니 더 정확하다는 전제는 지수부 5비트 오버플로우로 인한 스텝 스킵과 스케일러 불안정을 무시한다.",
         "BF16(`torch.autocast(dtype=torch.bfloat16)`) + 1D 스케일·Norm FP32 유지로 확정한다. GradScaler 없이 안정적으로 수렴한다.",
         "BF16 텐서코어가 없는 구형 Volta/Turing(V100/T4) GPU에서 실행해야 할 때만 FP16 + GradScaler로 내려간다."),
        ("adamw8bit_vs_adamw_a100", "A100 80GB에서 1.7B 모델 학습에 8-bit AdamW를 쓸까, 표준 FP32 AdamW를 쓸까?",
         "메모리를 아끼는 8-bit 옵티마이저가 무조건 낫다는 전제는 80GB VRAM 여유를 활용하지 못한다.",
         "표준 `torch.optim.AdamW(fused=True)` FP32 모멘텀을 사용한다. 1.7B 모델은 80GB에 넉넉히 들어가며 QAT 저비트 경계에서 옵티마이저 양자화 노이즈를 제거한다.",
         "시퀀스 길이 확장이나 7B 이상 모델로 올라가 VRAM이 70 GiB를 넘길 때만 8-bit AdamW로 전환한다."),
        ("grad_ckpt_a100", "A100 80GB에서 1.7B Stage A/B 학습 시 Gradient Checkpointing을 켤까, 끌까(`--no-grad-ckpt`)?",
         "체크포인팅을 켜두는 게 안전하다는 전제는 80GB A100에서 불필요한 30% 재연산 비용을 버리는 선택이다.",
         "`--no-grad-ckpt`로 끄고 남는 VRAM을 큰 마이크로배치와 처리량에 투자한다.",
         "Stage C에서 `seq_len >= 4096`과 대형 배치를 동시에 돌리다 OOM이 날 때만 체크포인팅을 다시 켠다."),
        ("ring_vs_double_buf_dma", "임베디드 FPGA-MCU 간 고속 ADC 스트리밍에 단일 버퍼 인터럽트를 쓸까, Ping-Pong(Double) DMA를 쓸까?",
         "인터럽트 핸들러가 빠르면 단일 버퍼로 충분하다는 전제는 지터 1회만 발생해도 샘플 유실을 일으킨다.",
         "Ping-Pong 더블 버퍼 DMA로 확정한다. 한쪽 버퍼를 DMA가 채우는 동안 CPU가 다른 버퍼를 경합 없이 처리한다.",
         "샘플링 레이트가 1 kHz 이하이고 SRAM 여유가 수백 바이트뿐인 초저가 MCU에서만 단일 버퍼로 축소한다."),
        ("sync_vs_async_reset_fpga", "Xilinx/AMD UltraScale+ FPGA RTL 표준으로 비동기 리셋을 쓸까, 동기 리셋을 쓸까?",
         "ASIC 교과서대로 모든 플립플롭에 비동기 리셋을 넣어야 한다는 전제는 FPGA DSP/BRAM 패킹을 방해한다.",
         "제어 경로·FSM에만 동기 리셋을 적용하고 데이터패스 레지스터는 리셋을 생략한다. 라우팅 혼잡과 타이밍 슬랙이 크게 개선된다.",
         "클럭이 정지된 상태에서 즉시 안전 출력 상태로 떨어져야 하는 안전 필수(safety-critical) I/O 핀에만 비동기 리셋을 허용한다."),
        ("pull_vs_push_metrics", "클러스터 50노드 모니터링 수집에 Push 에이전트를 쓸까, Prometheus Pull 스크래핑을 쓸까?",
         "노드가 알아서 Push하면 방화벽이 편하다는 전제는 장애 시 폭주(thundering herd)와 생존 여부 판별을 어렵게 한다.",
         "Prometheus Pull 모델로 고정한다. 스크래핑 실패 자체가 즉시 노드 다운 신호(`up == 0`)가 된다.",
         "수명이 10초 미만인 단발성 배치 잡의 종료 직전 지표만 Pushgateway로 예외 처리한다."),
        ("event_sourcing_vs_crud", "일반 사내 재고 관리 시스템에 Event Sourcing을 도입할까, 감사 로그 테이블을 둔 CRUD로 갈까?",
         "이력 추적이 필요하면 Event Sourcing이 정석이라는 전제는 스키마 진화와 스냅샷 운영 비용을 과소평가한다.",
         "정규화 CRUD + append-only 감사 로그 테이블(단일 트랜잭션 기록)로 확정한다.",
         "임의 과거 시점의 전체 도메인 상태를 재계산·시뮬레이션해야 하는 금융 원장급 요구가 확정될 때만 Event Sourcing을 도입한다."),
        ("rust_vs_cpp_runtime", "이미 AVX2 LUT C++20 런타임과 테스트가 완성된 프로젝트의 추론 코어를 지금 Rust로 재작성할까, C++20을 고도화할까?",
         "메모리 안전성을 위해 코어를 갈아엎는 게 장기적으로 이득이라는 전제는 현재 목표인 모델 학습·배포 일정을 수주 지연시킨다.",
         "기존 C++20 런타임을 유지하고 ASan/UBSan + 결정적 `main_verify` 게이트로 안전성을 보강한다.",
         "신뢰할 수 없는 외부 네트워크 패킷을 직접 파싱하는 멀티테넌트 서버 프론트엔드를 새로 만들 때만 Rust를 경계 레이어로 도입한다."),
        ("bpe_48k_vs_152k", "Qwen3-1.7B 기반 온디바이스 모델에서 원본 152K 보캡을 유지할까, 48K로 무손실 가지치기할까?",
         "원본 보캡을 그대로 써야 지식 손실이 없다는 전제는 임베딩+lm_head 622M 파라미터의 DRAM/VRAM 낭비를 간과한다.",
         "한글 3,515개 전량 + 영문·코드 핵심을 보존한 48K(49,152) 무손실 가지치기로 확정한다. `lm_head` 대역폭을 68% 줄이면서 한국어 비옥도 손실을 0.4% 이내로 막는다.",
         "중국어·일본어·아랍어 등 다국어 생성 품질을 동시에 1급 요구사항으로 지원해야 할 때만 원본 152K를 유지한다."),
        ("vllm_vs_llama_server_distill", "A100 80GB 단일 카드에서 Qwen4-35B-A3B 텍스트 증류 서버로 `vLLM`을 쓸까, `llama-server`를 쓸까?",
         "가벼우니까 `llama-server`가 편하다는 전제는 A100 80GB에서 연속 배칭(continuous batching)과 FP8/BF16 텐서코어 처리량 차이를 놓친다.",
         "A100 80GB에서는 `vLLM`(continuous batching + PagedAttention, concurrency 12~16)을 1순위로 채택한다.",
         "GGUF Q4_K_M 단일 파일만 확보되었거나 로컬 24GB 이하 VRAM 환경에서 돌려야 할 때만 `llama-server`로 전환한다."),
    ]

    # Generate 80 additional crisp architectural trade-off pairs systematically across domains
    matrix_cases: list[tuple[str, str, str, str, str]] = [
        ("jwt_vs_session_cookie", "웹 SaaS 인증에서 무상태 JWT 액세스 토큰만 쓸까, 서버 세션(Redis)+HttpOnly 쿠키를 쓸까?",
         "무상태가 무조건 확장성이 높다는 전제는 즉시 강제 로그아웃·권한 회수 불가 문제를 숨긴다.",
         "HttpOnly 세션 쿠키 + Redis 세션 스토어로 확정한다. 탈취 시 1밀리초 안에 즉시 무효화할 수 있다.",
         "서로 다른 도메인의 외부 파트너 API 간 단기(5분 이내) 서버-투-서버 위임 토큰에만 JWT를 쓴다."),
        ("docker_distroless_vs_ubuntu", "프로덕션 Go/C++ 추론 컨테이너 베이스 이미지로 `ubuntu:24.04`를 쓸까, `distroless`를 쓸까?",
         "쉘이 있어야 장애 때 접속해 디버깅한다는 전제는 공격 표면과 이미지 크기만 키운다.",
         "`distroless`(또는 scratch + 정적 링크)로 배포하고 디버깅은 Kubernetes ephemeral debug container로 분리한다.",
         "GPU CUDA 드라이버 유틸과 파이썬 네이티브 확장이 필수인 학습 이미지에서만 경량 `cuda-runtime` 베이스를 쓴다."),
        ("parquet_vs_csv_lake", "일간 500GB 로그 분석 스토리지 포맷으로 gzip CSV를 쓸까, Zstd Parquet을 쓸까?",
         "CSV가 사람이 읽기 쉬우니 유지보수에 낫다는 전제는 컬럼 스캔 I/O를 10배 이상 낭비한다.",
         "Zstd 압축 Parquet(행 그룹 128MB)으로 표준화한다. 컬럼 프루닝과 통계 푸시다운으로 쿼리 비용을 90% 줄인다.",
         "비개발자 부서로 내려보내는 10MB 미만 최종 엑셀 리포트 출력 단계에서만 CSV로 변환한다."),
        ("blue_green_vs_canary", "상태가 없는 API 서버 배포 전략으로 Blue-Green을 쓸까, 5%→25%→100% Canary를 쓸까?",
         "Blue-Green이 전환이 단순하니 안전하다는 전제는 100% 트래픽이 한 번에 신규 버그에 노출되는 폭발 반경을 간과한다.",
         "자동 오류율 롤백을 붙인 Canary 배포로 확정한다. 결함 시 피해 반경을 5% 이내로 봉쇄한다.",
         "DB 스키마가 양방향 호환 불가능해 구버전과 신버전이 동시에 공존할 수 없는 일회성 마이그레이션에서만 Blue-Green을 쓴다."),
        ("fixed_vs_adaptive_chunk", "기술 문서 RAG 파이프라인에서 고정 512토큰 청킹을 쓸까, 헤더/코드블록 경계 구조적 청킹을 쓸까?",
         "고정 길이 청킹이 구현이 단순하고 균일하다는 전제는 함수 본문과 표를 반토막 내 검색 정확도를 망친다.",
         "마크다운 섹션·코드블록 경계 기반 구조적 청킹(상한 768토큰, 15% 오버랩)으로 확정한다.",
         "구조 마크업이 전혀 없는 원시 OCR 평문 덤프를 처리할 때만 고정 토큰 슬라이딩 윈도우로 폴백한다."),
        ("cosine_vs_constant_sft", "2,200건 소규모 SFT(2~3 에폭)에서 상수 LR을 쓸까, 짧은 워밍업+코사인 감쇠 LR을 쓸까?",
         "에폭이 짧으니 상수 LR로 충분하다는 전제는 마지막 에폭에서 과적합과 포맷 흔들림을 유발한다.",
         "5% 워밍업 + `min_lr = 0.1 * lr` 코사인 감쇠 스케줄을 고정한다. 후반부 가중치 진동을 잠재워 `<thought>` 포맷 일관성을 높인다.",
         "지속적 온라인 스트리밍 학습(끝 스텝이 미정)을 수행할 때만 WSD(Warmup-Stable-Decay)로 전환한다."),
        ("seq_pack_vs_pad_sft", "Stage C SFT에서 샘플 1건당 패딩할까, 여러 샘플을 `seq_len=2560`으로 패킹할까?",
         "패킹이 무조건 빠르다는 전제는 교차 샘플 어텐션 마스크(block-diagonal mask)를 빼먹었을 때 문맥 오염을 일으킨다.",
         "2,200건 규모에서는 샘플 단위 동적 배치 패딩(또는 명시적 길이 버킷팅)으로 간다. A100에서 2,200건은 수 분 내 끝나므로 교차 오염 리스크를 0으로 두는 편이 압도적으로 낫다.",
         "SFT 데이터가 10만 건 이상으로 커지고 커스텀 FlashAttention varlen 마스크가 검증되었을 때만 시퀀스 패킹으로 전환한다."),
        ("l2_vs_cosine_pkm", "Tier 2 PKM 키 매칭에 비정규화 내적을 쓸까, L2-정규화 코사인 유사도 + 학습 가능 온도를 쓸까?",
         "내적이 표현력이 크다는 전제는 특정 슬롯 키 노름이 폭주해 262K 슬롯 중 소수만 독식하는 collapse를 유발한다.",
         "L2-정규화 서브키 + 클램핑된 `log_temp`로 고정한다. 키 노름 편향을 제거해 전체 262,144 슬롯 커버리지를 고르게 확장한다.",
         "고정된 사전 계산 임베딩의 크기(norm) 자체가 신뢰도 의미를 갖는 특수 외부 인덱스에서만 내적을 허용한다."),
        ("kv_int8_vs_fp16_l3", "SlidingWindowGQA(`W=1024`) KV 캐시를 L3에 FP16으로 둘까, INT8로 양자화할까?",
         "KV 캐시 양자화가 품질을 크게 해친다는 전제는 대칭 per-head/per-token INT8에서 사실이 아니다. FP16은 GQA 4층만으로 16 MiB를 먹어 L3 예산을 초과시킨다.",
         "INT8 KV 캐시(4층 = 8.00 MiB)로 확정한다. 품질 손실을 사실상 0에 가깝게 유지하면서 L3 여유 6.5 MiB를 확보한다.",
         "초정밀 수학 증명 등 극단적 장문 어텐션 로짓 민감도가 실측으로 확인된 GPU 서버 배포에서만 FP16 KV를 쓴다."),
        ("sram_pingpong_vs_fifo_rtl", "가속기 PE 배열 입력 버퍼로 조합 FIFO를 쓸까, 2-뱅크 핑퐁 SRAM을 쓸까?",
         "FIFO가 제어가 단순하다는 전제는 타일 재사용(weight/input stationary) 시 같은 데이터를 DRAM에서 반복 읽게 만든다.",
         "2-뱅크 핑퐁 SRAM으로 설계한다. 1뱅크로 PE에 반복 공급하는 동안 다른 뱅크를 DMA로 미리 채워 외부 대역폭을 절감한다.",
         "데이터 재사용률이 1.0인 순수 스트리밍 필터(예: CRC/암호화)에서만 단순 FIFO를 선택한다."),
    ]

    # Add 70 more varied engineering architecture decisions programmatically from curated concrete pairs
    pair_specs: list[tuple[str, str, str, str, str]] = [
        ("zero_copy_ring_vs_queue", "고빈도 시세 파서 내부 통신에 `std::queue`+뮤텍스를 쓸까, SPSC 링버퍼를 쓸까?", "뮤텍스 경합은 평균은 빨라도 p99.9 지연을 망친다.", "고정 크기 SPSC 링버퍼로 확정한다.", "생산자/소비자가 N:M으로 늘어날 때만 MPMC 큐로 교체한다."),
        ("arena_vs_malloc_parser", "요청당 AST 노드 1만 개를 만드는 파서에 `malloc`을 쓸까, 요청 단위 아레나를 쓸까?", "노드별 `free`는 캐시 지역성과 종료 지연을 동시에 망가뜨린다.", "요청 단위 선형 아레나로 할당하고 응답 후 1회 리셋한다.", "노드 수명이 요청 범위를 넘어 장기 캐시되어야 할 때만 참조 카운트 힙으로 분리한다."),
        ("aos_vs_soa_lut", "AVX2 삼진 가중치 저장에 인덱스·부호 인터리브(AoS)를 쓸까, 분리(SoA)를 쓸까?", "한 구조체에 묶는 게 캐시에 좋다는 전제는 SIMD 레지스터 언팩 명령을 2배로 늘린다.", "인덱스 배열과 부호 비트마스크를 분리한 SoA 레이아웃으로 확정한다.", "스칼라 단일 원소 랜덤 접근만 일어나는 비벡터 코어에서만 AoS를 쓴다."),
        ("prefetch_none_vs_nta", "정렬된 20KB 연속 마이크로블록 스트리밍에 `_mm_prefetch(NTA)`를 넣을까, 하드웨어 프리페처에 맡길까?", "소프트웨어 프리페치가 항상 빠르다는 전제는 255H Arrow Lake-H 실측에서 명령 오버헤드로 오히려 느려진다.", "블록 ID 오름차순 정렬 + `prefetch=none`(HW 스트리머 위임)을 기본값으로 확정한다.", "랜덤 오프셋이 4KB 페이지를 무작위로 뛰는 PKM/해시 테이블 가더에서만 소프트웨어 프리페치를 켠다."),
        ("lpe_exclude_vs_include", "Intel 255H 추론 스레드풀에 L3 없는 LP-E 2코어를 포함할까, sysfs로 자동 제외할까?", "코어 수가 많을수록 빠르다는 전제는 6.2배 느린 L3-less LP-E가 배리어 전체를 발목 잡는 실측에 정면 위배된다.", "sysfs L3 도메인 필터로 LP-E 코어를 부팅 시 자동 제외한다(6P+8E만 사용).", "추론이 아닌 백그라운드 유휴 로깅·헬스체크 스레드에서만 LP-E를 활용한다."),
        ("per_block_vs_per_tensor_scale", "47-블록 Sparse FFN 삼진 양자화 스케일을 텐서 전체 1개로 둘까, 블록별 독립 스케일로 둘까?", "텐서 전체 1개 스케일이 단순하다는 전제는 아웃라이어 블록 1개가 나머지 46개 블록의 양자화 해상도를 파괴한다.", "블록별 독립 FP32 스케일(`scale_dims=(1, 2)`)로 확정한다. 토큰당 8개 스케일(32B) 비용으로 정밀도를 지킨다.", "스케일 메타데이터 자체를 지원하지 않는 고정소수점 하드웨어에서만 텐서 단일 스케일을 쓴다."),
        ("relu2_vs_swiglu_sparse", "CPU Sparse Micro-Block FFN 활성화로 3-행렬 SwiGLU를 쓸까, 2-행렬 ReLU²를 쓸까?", "SwiGLU가 표준이니 낫다는 전제는 행렬 1개 추가(+50% DRAM 읽기)와 비희소 활성화 비용을 무시한다.", "2-행렬 ReLU²로 확정한다. DRAM 트래픽을 33% 줄이고 블록 내부 자연 희소성(~50% 0)까지 얻는다.", "메모리 대역폭이 남고 연산만 중요한 GPU 전용 밀집 모델에서만 SwiGLU를 유지한다."),
        ("kl_plus_mse_vs_ce_stage_a", "Stage A(GLA 이식 정렬)에서 CE 손실만 쓸까, 선생 온라인 KL + 레이어별 MSE를 함께 쓸까?", "CE만으로도 결국 수렴한다는 전제는 24개 층이 GQA→GLA로 바뀐 직후 중간 표현 붕괴를 복구하는 데 수 배 더 많은 토큰을 태운다.", "온라인 BF16 선생 KL + 레이어별 hidden MSE + 소량 CE 결합으로 확정한다.", "원본 선생 가중치를 전혀 로드할 수 없는 오프라인 데이터 전용 환경에서만 CE 단독 학습으로 대체한다."),
        ("anneal_alpha_vs_hard_qat", "Stage B QAT 시작 시 `bitlinear_alpha=1.0`으로 바로 뛸까, `0.0→1.0` 선형 어닐링할까?", "처음부터 1.58-bit로 때리는 게 빠르다는 전제는 수술 직후 분포 충격으로 라우터 붕괴를 초래한다.", "`bitlinear_alpha` 0.0→1.0 점진 어닐링으로 확정한다. 잠재 가중치가 삼진 격자에 부드럽게 정렬된다.", "이미 1.58-bit로 수렴한 체크포인트에서 Stage C SFT를 이어갈 때만 `alpha=1.0` 고정으로 시작한다."),
        ("fp32_norms_bf16_train", "BF16 학습 시 RMSNorm과 1D 스케일도 BF16으로 캐스팅할까, FP32로 유지할까?", "전부 BF16으로 통일해야 빠르다는 전제는 1D 파라미터(전체의 0.1% 미만)에서 수치 발산을 부른다.", "1D 스케일·Norm·router_bias·PKM gate는 무조건 FP32 연산과 마스터 가중치를 유지한다.", "FP32 연산 유닛 자체가 없는 추론 전용 NPU 배포 시에만 오프라인 보정 후 저정밀로 폴딩한다."),
        ("cursor_vs_offset_pagination", "1,000만 건 주문 목록 API에 `OFFSET/LIMIT`를 쓸까, 키셋(Cursor) 페이지네이션을 쓸까?", "OFFSET이 SQL이 간단하다는 전제는 뒷페이지로 갈수록 O(N) 스캔과 중복/누락을 유발한다.", "`(created_at, id)` 복합 인덱스 기반 Cursor 페이지네이션으로 확정한다.", "관리자 백오피스에서 1,000건 이하 소규모 표에 임의 페이지 번호 점프가 필수일 때만 OFFSET을 허용한다."),
        ("cdc_debezium_vs_dual_write", "DB 변경을 검색 엔진(OpenSearch)에 동기화할 때 앱 이중 쓰기를 쓸까, Outbox/CDC를 쓸까?", "앱에서 두 번 쓰면 인프라가 간단하다는 전제는 부분 실패 시 영구 데이터 불일치를 만든다.", "트랜잭션 Outbox(또는 WAL CDC) 패턴으로 확정한다. DB 커밋과 색인 이벤트 발행의 원자성을 보장한다.", "몇 분 유실되어도 주기적 전체 배치 재색인으로 덮어쓰는 비핵심 캐시에서만 이중 쓰기를 허용한다."),
        ("idempotency_key_vs_retry", "결제 승인 API 재시도 안전성을 클라이언트 락으로 막을까, 서버 `Idempotency-Key`로 막을까?", "UI 버튼 비활성화로 중복 결제를 막을 수 있다는 전제는 네트워크 타임아웃 재전송 앞에 무력하다.", "서버 DB 유니크 제약 기반 `Idempotency-Key` 저장소로 확정한다.", "부작용이 전혀 없는 순수 조회(`GET`) 엔드포인트에서만 멱등키를 생략한다."),
        ("structured_log_vs_plain", "분산 워커 로그를 평문 텍스트로 남길까, JSON 구조화 로그로 남길까?", "평문이 터미널에서 보기 편하다는 전제는 장애 시 수십 개 워커의 `trace_id` 상관 분석을 불가능하게 만든다.", "단일 줄 JSON 구조화 로그로 통일하고 개발 환경에서만 CLI 프리티 프린터를 파이프로 붙인다.", "커널 패닉 직전 콘솔 시리얼 출력처럼 직렬화기 자체를 못 쓰는 부트로더 단계에서만 평문을 쓴다."),
        ("circuit_breaker_vs_timeout", "외부 결제사 연동 장애 격리에 긴 타임아웃 재시도만 둘까, 짧은 타임아웃 + 서킷 브레이커를 둘까?", "재시도를 많이 하면 성공률이 오른다는 전제는 장애 난 외부 API가 내부 워커 스레드를 전부 고갈시키는 연쇄 장애를 일으킨다.", "엄격한 타임아웃(예: 1.5초) + 지수 백오프 2회 + Half-Open 서킷 브레이커로 확정한다.", "비동기 데드레터 큐에서 몇 시간 뒤 재처리해도 되는 오프라인 배치에서만 긴 재시도 윈도우를 쓴다."),
        ("read_replica_vs_redis_cache", "읽기 비중 95% 상품 상세 조회 병목에 DB 읽기 복제본을 늘릴까, 앞단에 Redis 캐시를 둘까?", "복제본을 늘리면 일관성이 낫다는 전제는 핫 키 1개에 몰리는 CPU 스파이크를 막지 못하고 비용이 선형 증가한다.", "TTL + 무효화 훅 기반 Redis 캐시(Cache-Aside + Singleflight)를 앞단에 둔다.", "복잡한 실시간 조인·필터링이 매 요청마다 달라 캐시 적중률이 20% 미만인 분석 쿼리에서만 읽기 복제본을 확장한다."),
        ("singleflight_vs_mutex_cache", "캐시 만료 순간 동시 1,000요청이 DB를 때리는 Stampede를 전역 뮤텍스로 막을까, 키별 Singleflight로 막을까?", "전역 락이 구현이 쉽다는 전제는 관계없는 다른 키 요청까지 모두 직렬화한다.", "키별 `Singleflight`(in-flight 요청 합치기) + 약간의 TTL 지터로 확정한다.", "초당 요청이 10건 미만인 단일 사내 도구에서만 단순 락을 허용한다."),
        ("protobuf_vs_json_checkpoint", "추론 모델 메타/텐서 컨테이너로 JSON+별도 바이너리를 쓸까, 단일 128B 정렬 플랫 바이너리(`.trit`)를 쓸까?", "JSON이 읽기 쉽다는 전제는 C++ 런타임에 JSON 파서 의존성과 분산 파일 관리 버그를 끌어들인다.", "128B 정렬 단일 플랫 바이너리(`.trit`) + 고정 헤더로 확정한다. `mmap` 1회로 제로 카피 로드한다.", "사람이 수동으로 자주 편집해야 하는 학습 하이퍼파라미터 설정 파일에서만 YAML/JSON을 쓴다."),
        ("fixed_point_vs_float_dsp", "FPGA 오디오/레이더 32-탭 FIR 필터를 IEEE FP32로 합성할까, Q1.15 고정소수점으로 합성할까?", "부동소수점이 개발이 편하다는 전제는 FPGA LUT/DSP 자원을 4~6배 더 소모하고 Fmax를 떨어뜨린다.", "다이나믹 레인지를 시뮬레이션으로 검증한 뒤 Q1.15(가드 비트 포함) 고정소수점으로 합성한다.", "120dB 이상의 광역 지수 동적 범위가 불가피한 과학 연산 코어에서만 FP32를 쓴다."),
        ("axi_burst_vs_single", "FPGA DMA가 DDR에서 4KB 가중치 타일을 읽을 때 단일 beat 전송을 쓸까, INCR16/64 버스트를 쓸까?", "단일 전송이 FSM이 간단하다는 전제는 DDR 행 활성화와 AXI 주소 채널 오버헤드로 실효 대역폭을 1/8로 깎는다.", "4KB 경계 분할 로직을 갖춘 AXI INCR 버스트 전송으로 확정한다.", "32비트 제어 레지스터 1~2개만 가끔 읽는 AXI-Lite 설정 경로에서만 단일 beat를 쓴다."),
        ("clock_en_vs_gated_clk", "FPGA 저전력 제어에 조합 클럭 게이팅을 쓸까, 플립플롭 Clock Enable(`ce`)을 쓸까?", "클럭을 직접 끊어야 전력이 준다는 전제는 FPGA 클럭 트리 스큐와 홀드 타임 위반을 일으킨다.", "플립플롭 `ce` 핀을 기본으로 쓰고 블록 전체 절전이 필요할 때만 전용 `BUFGCE` 프리미티브를 쓴다.", "전용 ICG 셀과 CTS 도구가 보장되는 표준 셀 ASIC 플로우에서만 계층적 클럭 게이팅을 쓴다."),
        ("verilator_vs_iverilog_ci", "대형 SystemVerilog 회귀 CI 시뮬레이터로 `iverilog`를 쓸까, `Verilator`를 쓸까?", "인터프리터 시뮬레이터가 컴파일이 빠르다는 전제는 수십만 사이클 회귀에서 실행 시간을 10배 이상 늘린다.", "합성 가능 RTL 대규모 회귀는 `Verilator` C++ 컴파일 시뮬레이션으로 고정한다.", "비합성 아날로그/지연(`#10`) 테스트벤치나 100라인짜리 초단기 단위 확인에서만 `iverilog`를 쓴다."),
        ("formal_vs_random_fifo", "CDC/FIFO 경계 버그 검증을 랜덤 테스트 10만 사이클로 끝낼까, 정형 검증(Formal SBY)을 붙일까?", "랜덤 시드가 충분하다는 전제는 full/empty 동시 래핑 같은 희귀 코너 케이스를 놓친다.", "핵심 제어 블록(FIFO/아비터/Skid Buffer)에는 Bounded Model Checking 정형 어서션을 필수 게이트로 붙인다.", "상태 공간이 폭발하는 대형 칩 전체 통합 시나리오에서만 시뮬레이션 기반 커버리지 검증을 주력으로 쓴다."),
        ("lfsr_vs_mt19937_hw", "FPGA 패킷 드롭 시뮬레이터 난수기로 Mersenne Twister를 구현할까, 64비트 Xoshiro/LFSR을 쓸까?", "통계 품질이 높으니 MT19937이 낫다는 전제는 624워드 상태 BRAM과 복잡한 갱신 회로를 낭비한다.", "LUT 수십 개로 매 클럭 1샘플을 내는 Xoshiro128++(또는 Galois LFSR)로 확정한다.", "암호학적 예측 불가능성이 필수인 보안 키 생성에서는 TRNG + AES-CTR DRBG로 전환한다."),
        ("sync_mem_vs_dist_ram", "FPGA에서 16x32 작은 LUT 버퍼를 Block RAM에 올릴까, Distributed RAM(LUTRAM)에 올릴까?", "메모리는 무조건 BRAM에 넣어야 LUT를 아낀다는 전제는 36Kb BRAM 1개를 1.4%만 쓰고 라우팅 지연만 늘린다.", "4Kb 미만의 소형·비동기 읽기 버퍼는 Distributed RAM으로 확정한다.", "깊이가 256 이상이고 총 용량이 8Kb를 넘어 LUT 점유가 5%를 초과할 때만 BRAM으로 올린다."),
        ("uv_vs_pip_ci", "파이썬 ML 레포지토리 CI 의존성 설치에 기본 `pip`을 쓸까, 락파일 기반 `uv`를 쓸까?", "표준 `pip`이 호환성이 낫다는 전제는 매 빌드 3분 낭비와 비결정적 하위 패키지 드리프트를 방치한다.", "`uv` + 고정 락파일로 확정해 설치 시간을 수 초대로 줄이고 재현성을 강제한다.", "오프라인 에어갭 환경에서 사전 배포된 시스템 `pip` 휠만 허용되는 폐쇄망에서만 `pip --no-index`를 쓴다."),
        ("pytest_unit_vs_e2e_split", "PR 머지 게이트에서 30분짜리 GPU 통합 테스트를 매 커밋 돌릴까, 10초 CPU 단위 테스트 + 야간 GPU E2E로 나눌까?", "모든 커밋에 전체 E2E를 돌려야 안전하다는 전제는 PR 대기열을 마비시켜 개발자가 테스트를 우회하게 만든다.", "PR 게이트는 30초 이내 CPU 결정적 단위/패리티 테스트로 고정하고, 장시간 GPU E2E는 머지 후 야간 파이프라인으로 분리한다.", "릴리스 태그 직전 최종 후보(RC) 브랜치에서만 전체 GPU E2E 통과를 머지 블로커로 승격한다."),
        ("feature_flag_vs_branch", "2주 이상 걸리는 대규모 리팩토링을 장기 피처 브랜치로 끌까, 트렁크 기반 개발 + 피처 플래그로 갈까?", "브랜치에 격리하면 메인이 안전하다는 전제는 2주 뒤 머지 지옥과 회귀 버그 폭탄을 만든다.", "트렁크 기반 작은 PR + 런타임 피처 플래그로 확정한다.", "ABI/파일 포맷 전체가 파괴적으로 바뀌어 공존 레이어 비용이 리팩토링 자체보다 클 때만 단기 격리 브랜치를 쓴다."),
        ("mypy_strict_vs_runtime", "ML 데이터 파이프라인 스키마 검증을 정적 타입(`mypy`)만으로 끝낼까, 경계 런타임 검증을 함께 둘까?", "타입 힌트를 다 붙였으니 안전하다는 전제는 외부 JSONL/API 응답의 런타임 결함을 전혀 막지 못한다.", "내부 인터페이스는 정적 타입으로, 외부 I/O(JSONL/YAML/API) 경계는 명시적 런타임 가드로 이중 방어한다.", "초당 수백만 회 호출되는 내부 핫 루프에서는 경계 검증 후 내부 반복문 검증을 생략한다."),
        ("streaming_vs_download_corpus", "60M 토큰 사전학습 코퍼스 빌드에 100GB 원본 데이터셋을 전부 내려받을까, HF 스트리밍으로 바로 토크나이징할까?", "로컬에 받아두면 재실행이 빠르다는 전제는 디스크 100GB와 다운로드 수 시간을 먼저 태운다.", "HF `streaming=True` + 64K 청크 `uint16` 직접 기록으로 확정한다. 디스크는 최종 `.bin` 120MB만 쓰고 Peak RSS도 200 MiB 이하로 유지한다.", "같은 원시 텍스트를 5가지 이상 다른 토크나이저로 반복 실험해야 할 때만 원시 샤드 1~2개만 로컬 캐시한다."),
        ("zero_dep_cpp_vs_hf_tok", "온디바이스 C++ 추론 바이너리에 Rust `tokenizers` FFI를 링크할까, 1MB `vocab.bin` 제로-의존성 C++20 BBPE를 쓸까?", "검증된 Rust 라이브러리를 붙이는 게 빠르다는 전제는 크로스 컴파일·링크 체인과 바이너리 크기를 크게 부풀린다.", "제로-의존성 C++20 BBPE + Python 100% 패리티 픽스처 게이트로 확정한다. 단일 정적 바이너리로 5ms 내 로드된다.", "SentencePiece Unigram·WordPiece 등 전혀 다른 5종 이상의 토크나이저 알고리즘을 범용 서빙해야 할 때만 외부 바인딩을 도입한다."),
        ("top_p_vs_beam_chat", "대화형 코딩/협업 LLM 디코딩에 Beam Search를 쓸까, Temperature + Top-P + Repetition Penalty를 쓸까?",
         "Beam Search가 확률이 높은 문장을 찾으니 낫다는 전제는 4배 KV/연산 비용과 건조한 반복 문장을 낳는다.",
         "단일 경로 Temperature + Top-P + Repetition Penalty(코드 디버깅 시 낮은 temp 0.2~0.4)로 확정한다.",
         "기계 번역이나 고정 포맷 음향 인식처럼 출력 공간이 좁고 BLEU/WER이 유일한 지표일 때만 Beam Search를 쓴다."),
        ("jsonl_vs_sqlite_extract", "35B 선생 모델 2,200건 병렬 추출 중간 저장소로 SQLite를 쓸까, 즉시 `flush`하는 append-only JSONL을 쓸까?",
         "DB가 트랜잭션이 안전하다는 전제는 2,200건 텍스트 덤프에 스키마 마이그레이션과 뷰어 불편만 더한다.",
         "단일 라이터 락 + 1건당 즉시 `flush()` append-only JSONL로 확정한다. `tail -f`, `wc -l`, `jq`로 즉시 관측하고 그대로 SFT 로더에 투입한다.",
         "추출 도중 수십 개 분산 머신이 동시에 복잡한 쿼리로 상태를 갱신·조인해야 할 때만 중앙 DB로 전환한다."),
        ("cosine_dedup_vs_shingle", "2,200건 SFT 데이터 중복 제거에 임베딩 모델 코사인 유사도를 쓸까, 3-그램 자카드 슁글을 쓸까?",
         "임베딩이 의미적 중복까지 잡으니 무조건 낫다는 전제는 별도 GPU 모델 로드 비용과 과잉 삭제(유사 도메인 정상 샘플 제거)를 부른다.",
         "역인덱스 기반 3-그램 자카드 슁글 필터로 확정한다. CPU에서 수 밀리초 내 결정적으로 근사 복사본만 걸러낸다.",
         "수백만 건 웹 크롤링에서 번역/패러프레이즈 복제 문서를 대량 걸러내야 할 때만 임베딩 클러스터링을 추가한다."),
        ("explicit_eos_vs_length_stop", "SFT 어시스턴트 학습에서 `<|im_end|>` 토큰을 손실에 포함할까, 콘텐츠만 학습할까?",
         "특수 토큰은 패딩과 비슷하니 마스킹해도 된다는 전제는 모델이 언제 멈춰야 할지 몰라 `max_tokens`까지 무한 횡설수설하게 만든다.",
         "어시스턴트 응답 마지막 `<|im_end|>` 토큰을 반드시 손실 대상에 포함하고, 그 이후 패딩만 `-100`으로 마스킹한다.",
         "고정 길이 출력 분류기처럼 종료 토큰 개념 자체가 없는 헤드 구조에서만 EOS 손실을 제외한다."),
        ("single_teacher_vs_mix", "이번 1.7B 단일 라인에서 35B 선생 1종으로 통일할까, 3개 선생 모델을 섞어 증류할까?",
         "여러 선생을 섞으면 앙상블 효과가 난다는 전제는 1.7B 소형 모델에서 어조·추론 태그·코드 스타일 충돌만 키워 혼란을 준다.",
         "Apache 2.0 `Qwen4-35B-A3B` 단일 선생으로 4트랙 스타일과 `<thought>` 포맷을 일관되게 통일한다.",
         "특정 전문 도메인(예: 수학 올림피아드)에서 단일 선생의 정답률이 명백히 50% 미만일 때만 해당 트랙에 전용 선생을 보강한다."),
        ("cpu_test_mini_vs_full", "255H 노트북에서 Qwen3 B3 수술·QAT·C++ 패리티 검증을 1.7B 풀 가중치로 할까, 합성 미니 모델로 할까?",
         "실제 1.7B 가중치를 받아야 검증이 된다는 전제는 255H의 남은 30GB 디스크와 CPU 시간을 고갈시킨다.",
         "구조적으로 동형인 합성 미니 Qwen3(`gla_hd=32!=gqa_hd=64, n_blocks=7, untied`)으로 10초 내 전체 E2E 패리티를 검증하고, 1.7B 풀 가중치는 A100에서만 받는다.",
         "A100 80GB 학습 완료 후 최종 `.trit` 산출물의 실측 토크나이저/속도/품질을 255H에서 벤치마크할 때만 풀 번들을 내려받는다."),
        ("sft_seq2560_vs_1024", "Stage C 멀티턴+`<thought>` SFT 시퀀스 길이를 1024로 자를까, 2560으로 열까?",
         "1024가 2.5배 빠르니 충분하다는 전제는 멀티턴 코드 디버깅과 `<thought>` 블록의 후반부 답변·EOS를 잘라내 학습을 망친다.",
         "Stage C는 `--seq-len 2560`으로 고정해 2~3턴 코드 협업과 `<thought>` 전체가 절단 없이 EOS까지 들어가게 한다.",
         "단발 1줄 분류/요약 전용 미세조정에서만 1024로 줄여 처리량을 높인다."),
        ("lr_warmup_200_vs_0", "수술 직후 Stage A 학습 시작 시 워밍업 없이 목표 LR로 바로 시작할까, 워밍업을 둘까?",
         "이미 사전학습된 가중치니 워밍업이 불필요하다는 전제는 새로 초기화된 GLA `decay_proj`, FFN 라우터, PKM 키가 초기 대형 스텝에서 폭주하는 문제를 놓친다.",
         "선형 워밍업(전체 스텝의 3~5% 또는 100~200스텝)을 필수로 둔다. 신규 모듈 기울기가 안정화된 뒤 본 학습률로 진입한다.",
         "옵티마이저 상태까지 그대로 이어받는 `--resume` 재개 시에만 기존 스케줄 시점부터 이어간다."),
        ("pkm_wd_zero_vs_005", "Tier 2 PKM 262,144개 값 테이블에 일반 가중치 감쇠(`weight_decay=0.05`)를 적용할까, `0.0`으로 격리할까?",
         "모든 파라미터에 같은 WD를 거는 게 정규화에 좋다는 전제는 수천 스텝 동안 선택되지 않은 희소 PKM 슬롯의 기억을 0으로 지워버린다.",
         "`pkm_memory.values` 파라미터 그룹은 반드시 `weight_decay=0.0` 및 `lr * pkm_lr_mult`로 격리한다.",
         "PKM을 쓰지 않는 밀집 제어 모델에서만 해당 그룹을 생략한다."),
    ]

    # Add 40 more concise software/systems/infra architecture decisions so arch_decision has 105+ distinct seeds
    more_pairs: list[tuple[str, str, str, str, str]] = [
        ("wal_fsync_group", "고처리량 KV 저장소 쓰기 내구성에 요청당 `fsync`를 쓸까, 2ms 그룹 커밋을 쓸까?", "요청당 fsync는 NVMe IOPS 천장에 즉시 막힌다.", "2ms 윈도우 그룹 커밋 WAL로 확정한다.", "금융 단일 트랜잭션이 2ms 지연조차 허용 못 하는 특수 모드에서만 개별 fsync를 쓴다."),
        ("http2_vs_http3_mobile", "모바일 앱 API 게이트웨이에 HTTP/2를 유지할까, HTTP/3(QUIC)를 활성화할까?", "TCP가 보편적이니 충분하다는 전제는 셀룰러 패킷 손실 시 HOL 블로킹 지연을 방치한다.", "게이트웨이 엣지에서 HTTP/3(QUIC)를 우선 활성화하고 HTTP/2 폴백을 둔다.", "UDP 443이 차단된 기업 사설망 클라이언트 구간에서만 자동으로 HTTP/2로 내려간다."),
        ("sharding_hash_vs_range", "시계열 로그 DB 파티셔닝을 해시 샤딩으로 할까, 시간 범위(Range) 파티셔닝으로 할까?", "해시가 쓰기를 고르게 분산한다는 전제는 30일 지난 데이터 삭제(`DROP PARTITION`)를 전체 스캔 지옥으로 만든다.", "일간/주간 시간 범위 파티셔닝 + 내부 테넌트 해시 버킷으로 확정한다.", "시간 범위 조회 없이 오직 단일 키 점조회만 일어나는 사용자 프로필 스토어에서만 순수 해시 샤딩을 쓴다."),
        ("sync_vs_async_thumb", "이미지 업로드 API에서 썸네일을 동기 생성할까, 오브젝트 스토리지 이벤트 비동기 워커로 뺄까?", "업로드 직후 바로 보여야 하니 동기가 낫다는 전제는 CPU 바운드 리사이징으로 웹 워커 풀을 고갈시킨다.", "Pre-signed URL 직접 업로드 + 비동기 워커 썸네일 생성으로 확정한다.", "100KB 미만 아이콘을 분당 5회 이하로 올리는 사내 어드민에서만 동기 처리를 허용한다."),
        ("redis_cluster_vs_sentinel", "메모리 8GB 규모 캐시에 Redis Cluster를 쓸까, Sentinel HA(1 Primary + 2 Replica)를 쓸까?", "Cluster가 현대적이라는 전제는 8GB 데이터에 멀티키 트랜잭션 제약과 슬롯 리밸런싱 복잡도만 얹는다.", "Redis Sentinel HA 구성으로 확정한다. 운영 단순성과 Lua/멀티키 호환성을 모두 유지한다.", "단일 노드 메모리 한계(32~64GB) 또는 단일 코어 QPS 한계(10만+)를 초과할 때 Cluster로 전환한다."),
        ("graphql_vs_rest_b2b", "공개 B2B 파트너 API로 GraphQL을 열까, 버전이 명시된 OpenAPI REST를 열까?", "GraphQL이 유연하다는 전제는 외부 파트너의 악의적 중첩 쿼리 방어와 HTTP 캐싱 포기를 강요한다.", "명확한 OpenAPI 3.1 REST + 레이트 리밋으로 확정한다.", "단일 사내 프론트엔드 팀이 복잡한 화면 조합을 빠르게 실험하는 BFF 계층에서만 GraphQL을 쓴다."),
        ("orm_vs_sql_analytics", "복잡한 윈도우 함수·CTE가 들어간 정산 리포트 쿼리에 ORM을 쓸까, 파라미터화 Raw SQL을 쓸까?", "ORM으로 통일해야 유지보수가 쉽다는 전제는 비효율적 서브쿼리와 실행계획 추적을 어렵게 만든다.", "복잡한 집계/정산 쿼리는 SQL 파일(또는 sqlc) 기반 파라미터화 Raw SQL로 확정한다.", "단순 단건 CRUD와 엔티티 생명주기 관리에서만 ORM을 유지한다."),
        ("pull_queue_vs_webhook", "외부 파트너에게 상태 변화를 알릴 때 Webhook만 쓸까, Webhook + 상태 조회 Polling API를 같이 둘까?", "Webhook이면 실시간이라 충분하다는 전제는 파트너 서버 10분 다운 시 이벤트 누락 복구 수단을 없앤다.", "재시도 가능한 Webhook을 기본으로 제공하되 멱등 조회/동기화 API를 반드시 함께 연다.", "실시간성이 전혀 필요 없는 일 1회 배치 정산에서는 S3/SFTP 파일 드롭으로 단순화한다."),
        ("k8s_vs_systemd_single", "단일 GPU 머신 1대에 추론 서버 2개를 올릴 때 Kubernetes를 깔까, `systemd` + Docker Compose를 쓸까?", "표준이니 K8s를 써야 한다는 전제는 단일 노드에서 컨트롤 플레인 운영 부담만 키운다.", "Docker Compose + `systemd` 유닛으로 확정한다. GPU 패스스루와 로그·재시작이 5분 내 끝난다.", "GPU 노드가 4대 이상으로 늘어나고 다중 팀 멀티테넌트 스케줄링이 필요할 때 K8s로 전환한다."),
        ("lsm_vs_btree_iot", "초당 5만 건 센서 쓰기가 들어오는 IoT 수집 노드에 B-Tree 엔진을 쓸까, LSM-Tree(RocksDB)를 쓸까?", "B-Tree가 범용적이라는 전제는 랜덤 쓰기 증폭(Write Amplification)으로 SSD 수명과 처리량을 급감시킨다.", "LSM-Tree 기반 스토리지로 순차 쓰기를 극대화한다.", "쓰기보다 단건 랜덤 범위 스캔과 낮은 읽기 테일 지연이 최우선인 OLTP 원장에서는 B-Tree를 쓴다."),
        ("zstd_vs_gzip_rpc", "내부 대용량 배치 JSON/바이너리 전송 압축에 gzip을 쓸까, Zstd(레벨 3)를 쓸까?", "gzip이 기본 탑재라는 전제는 압축 속도 4배, 해제 속도 3배 손해를 매일 치르게 한다.", "Zstd 레벨 3으로 통일한다. CPU 비용은 줄이면서 압축률은 더 높다.", "Zstd를 지원하지 않는 구형 외부 브라우저/레거시 클라이언트 구간에서만 gzip을 폴백한다."),
        ("static_link_vs_so", "리눅스 배포용 C++ CLI 추론 도구에 공유 라이브러리(`.so`)를 둘까, 핵심 로직을 정적 링크할까?", "공유 라이브러리가 용량을 아낀다는 전제는 배포 대상 배포판 간 `glibc`/라이브러리 버전 충돌을 부른다.", "자체 코어를 정적 링크한 단일 실행 파일로 배포한다.", "외부 벤더가 동적 플러그인으로 교체 로드해야 하는 SDK 환경에서만 안정 C ABI `.so`를 제공한다."),
        ("canary_metric_p99_vs_avg", "추론 서버 성능 회귀 게이트 지표로 평균 지연(mean)을 쓸까, p95/p99 + 열쓰로틀 Steady 상태를 쓸까?", "평균만 보면 된다는 전제는 GC/캐시 미스/발열 쓰로틀 스파이크를 완벽히 은폐한다.", "p95/p99 지연과 PL1/PL2 열안정 구간 처리량을 함께 게이트로 삼는다.", "순수 연산량 이론치 비교용 마이크로커널 단위 테스트에서만 중앙값/최소값을 보조 지표로 본다."),
        ("int8_vs_fp8_kv_a100", "A100 80GB 학습/추론 환경에서 FP8 커널을 강제할까, BF16 + INT8/Ternary STE로 갈까?", "최신 포맷인 FP8이 빠르다는 전제는 A100(Ampere, sm_80)에 네이티브 FP8 텐서코어가 없다는 하드웨어 사실을 무시한다.", "A100에서는 BF16 텐서코어 + 1.58-bit/INT8 STE로 확정한다.", "H100(Hopper, sm_90) 이상으로 GPU를 업그레이드할 때만 FP8 텐서코어 경로를 활성화한다."),
        ("explicit_schema_vs_dict", "파이썬 파이프라인 단계 간 데이터 전달에 자유 `dict`를 쓸까, `dataclass` 스키마를 쓸까?", "`dict`가 빠르고 유연하다는 전제는 오타 키가 런타임 후반부에 조용히 실패하는 버그를 키운다.", "단계 경계마다 `@dataclass(frozen=True)` 계약을 명시한다.", "구조가 고정되지 않은 외부 원시 JSON 파싱 직후의 1차 정규화 함수 내부에서만 `dict`를 허용한다."),
        ("async_io_vs_mp_cpu", "파이썬으로 10GB 텍스트를 CPU 정규식 전처리할 때 `asyncio`를 쓸까, `ProcessPoolExecutor`를 쓸까?", "비동기가 빠르다는 전제는 GIL에 묶인 CPU 바운드 작업에서 단일 코어보다 오히려 느려진다.", "청크 단위 `ProcessPoolExecutor` 멀티프로세싱으로 코어를 선형 활용한다.", "네트워크 API 호출 대기 시간이 95% 이상인 I/O 바운드 추출기에서만 `asyncio`를 쓴다."),
        ("env_var_vs_file_secret", "서버 API 키를 Git 설정 파일에 암호화해 넣을까, 런타임 환경변수/시크릿 볼트로 주입할까?", "암호화했으니 Git에 올려도 된다는 전제는 키 로테이션과 유출 감사 범위를 영구히 저장소 히스토리에 묶는다.", "시크릿은 런타임 환경변수/시크릿 매니저로만 주입하고 `.gitignore`로 로컬 `.env`를 차단한다.", "에어갭 오프라인 배포 패키지처럼 외부 볼트가 없을 때만 KMS 봉투 암호화 아티팩트를 배포 시점에 복호화한다."),
        ("strict_version_trit", "`.trit` 바이너리 포맷 확장 시 기존 v2 헤더 크기를 256B로 늘릴까, 128B 내 미사용 `arch_flags` 비트를 쓸까?", "새 버전에선 헤더를 키우는 게 깔끔하다는 전제는 기존 v2 파서와 회귀 호환성을 불필요하게 깨뜨린다.", "128B 고정 헤더 내 `arch_flags` 비트마스크 확장으로 확정해 v2/v3 단일 로더 제로 회귀를 유지한다.", "헤더에 64바이트 이상의 가변 메타데이터가 반드시 필요해지는 v4 메이저 세대에서만 확장 섹션을 추가한다."),
        ("hot_recal_vs_orig_id", "48K 가지치기 후 `lm_head` Hot-4K를 원본 BPE 병합 순위로 둘까, 목표 도메인(한/영/코드) 빈도로 재정렬할까?", "원본 BPE 순위가 최적이라는 전제는 영어/중국어 중심 토크나이저(Qwen3)에서 한글 Hot-4K 적중률을 39%로 추락시킨다.", "동일 49,152 어휘 집합과 병합 규칙을 100% 보존한 채 목표 도메인 빈도로 Hot-4K를 재정렬한다(한글 적중률 95%).", "2-Stage Hot/Cold 분리 없이 항상 전체 보캡 GEMV만 수행하는 GPU 서빙에서는 재정렬을 생략한다."),
        ("per_token_vs_static_act", "1.58-bit BitLinear 활성화 양자화에 오프라인 정적 스케일을 쓸까, 토큰별 동적 AbsMax INT8을 쓸까?", "정적 스케일이 계산이 적다는 전제는 LLM 활성화 아웃라이어 채널 때문에 PPL이 치명적으로 악화된다.", "토큰별 동적 대칭 INT8(`absmax/127`)로 확정한다. 벡터 1회 스캔 비용은 GEMV 대비 1% 미만이다.", "초저전력 DSP에서 동적 최대값 스캔조차 불가능한 고정 센서 신호 모델에서만 정적 스케일을 쓴다."),
        ("zero_center_bias_vs_raw", "Loss-Free 라우터 동적 편향 업데이트에서 단순 누적+클램프를 쓸까, 평균 0 중심화(zero-centering)를 넣을까?", "클램프만 두면 발산을 막는다는 전제는 모든 블록 편향이 상한 `+5.0`에 포화되어 분별력을 잃는 공통모드 드리프트를 놓친다.", "매 업데이트마다 `router_bias -= router_bias.mean()` 중심화 후 클램핑한다.", "편향의 절대 임계값이 게이트 개폐 기준(sigmoid routing)으로 직접 쓰이는 구조에서만 중심화를 제외한다."),
        ("sorted_blocks_vs_router_order", "C++ Sparse FFN 실행 시 활성 Top-8 블록을 라우터 점수 순으로 읽을까, 블록 ID 오름차순으로 정렬해 읽을까?", "점수 순이 자연스럽다는 전제는 DRAM 뱅크와 하드웨어 프리페처에 역방향 점프를 일으킨다.", "활성 8개 블록 ID를 오름차순 정렬해 순차 주소 스트리밍으로 실행한다(덧셈 교환법칙으로 수학적 동치).", "블록 수가 1개(`top_k=1`)일 때만 정렬 단계를 건너뛴다."),
        ("fp64_norm_vs_fp32_norm", "C++ RMSNorm과 Softmax 합산을 FP32로 누적할까, FP64 레지스터로 누적할까?", "FP32가 빠르다는 전제는 `d=2048` 합산에서 스칼라 vs AVX2 덧셈 순서 차이를 키워 패리티 검증 오차를 키운다.", "제곱합과 Softmax 분모 누적만 FP64 레지스터로 수행해 스칼라/AVX2/PyTorch 간 1e-6 정밀도와 제로 오버헤드를 동시에 얻는다.", "FP64 유닛이 아예 없는 임베디드 Cortex-M MCU 타깃에서만 FP32 Kahan 합산으로 대체한다."),
        ("local_mock_vs_live_ci", "오프라인 환경에서도 추출기·코퍼스 빌더를 검증할 수 있게 `--mock`/`--synthetic` 모드를 넣을까, 실서버 테스트만 둘까?", "실서버에서만 테스트하면 충분하다는 전제는 GPU 서버 임대 전 스크립트 버그로 고가의 A100 시간을 허비하게 만든다.", "모든 파이프라인 스크립트에 결정적 `--mock`/`--synthetic` CPU 검증 경로를 내장해 사전 완결한다.", "실제 선생 모델의 문체 품질 평가와 실데이터 PPL 측정 단계에서만 라이브 서버를 사용한다."),
        ("separate_val_split_vs_train", "기반 코퍼스 빌더에서 `train.bin`만 뽑을까, 스트리밍 단계에서 `val.bin`(2%)을 분리해 뽑을까?", "학습 손실만 보면 된다는 전제는 QAT 어닐링 중 과적합과 일반화 붕괴를 제때 감지하지 못하게 한다.", "문서 단위로 결정적 해시/시드 분할해 `train.bin`(98%)과 `val.bin`(2%)을 처음부터 분리 생성한다.", "단위 테스트용 100토큰 초미니 스모크 픽스처에서만 단일 파일로 축약한다."),
        ("utf8_stream_vs_batch_decode", "C++ `main_chat` 스트리밍 출력에서 토큰마다 즉시 `cout`할까, `Utf8StreamDecoder` 버퍼를 거칠까?", "토큰 단위로 찍으면 가장 빠르다는 전제는 3바이트 한글·4바이트 이모지가 2개 BBPE 토큰으로 쪼개질 때 터미널에 깨진 문자를 출력한다.", "RFC 3629 상태 머신 `Utf8StreamDecoder`로 완성된 코드포인트만 즉시 플러시한다.", "터미널 출력이 아닌 원시 토큰 ID 배열만 반환하는 배치 평가 API에서만 UTF-8 버퍼링을 생략한다."),
        ("trie_added_vs_regex_added", "C++ BBPE 토크나이저의 특수/추가 토큰 매칭을 정규식으로 할까, 바이트 Trie 최장 일치로 할까?", "표준 `<regex>`가 편하다는 전제는 C++ `std::regex`의 극심한 성능 저하와 스택 오버플로우 위험을 끌어안는다.", "컴팩트 바이트 Trie + 첫 바이트 256-bool 테이블로 O(N) LeftmostLongest 매칭을 구현한다.", "추가 토큰이 0개인 순수 원시 바이트 BPE 모델에서만 Trie 매칭 단계를 건너뛴다."),
        ("heap_bpe_long_chunk", "C++ BBPE 병합을 모든 청크에 O(L²) 스캔으로 할까, `<=256B` L1 스캔 + `>256B` 최소 힙 O(L log L)로 이원화할까?", "일반 단어는 짧으니 O(L²)면 된다는 전제는 10KB 연속 공백/로그 덤프 입력에서 지연 폭탄(DoS)을 맞는다.", "`<=256B`는 스택 배열 L1 스캔, `>256B`는 이중 연결 리스트 + 최소 힙 O(L log L)로 이원화한다.", "입력 청크 길이가 프로토콜 단에서 64바이트 이하로 하드 캡된 임베디드 파서에서만 단순 스캔을 쓴다."),
        ("sharded_stream_vs_full_load", "2-샤드 `Qwen3-1.7B` 수술 시 전체 `state_dict`를 RAM에 올릴까, `ShardedSafeTensorsReader`로 텐서별 스트리밍할까?", "3.4GB는 RAM에 다 올라간다는 전제는 학생 FP32 모델과 임시 텐서가 겹칠 때 피크 메모리를 2~3배로 부풀린다.", "인덱스 기반 텐서별 스트리밍 리더로 1개 샤드·1개 레이어씩 변환 후 즉시 해제한다.", "100MB 이하 초소형 합성 단위 테스트에서만 인메모리 `state_dict` 딕셔너리를 직접 넘긴다."),
        ("flush_every_row_vs_batch", "SFT 추출기 JSONL 기록을 100건 버퍼 후 일괄 쓸까, 1건 완료 즉시 `flush()`할까?", "배치 쓰기가 I/O가 적다는 전제는 2,200건 규모에서 I/O 비용은 무시 가능한 반면 네트워크/GPU 중단 시 최대 100건의 추론 비용을 날린다.", "1건 완료마다 락 보호 하에 즉시 `write + flush()`한다.", "초당 10만 건 이상 로컬 로그를 쏟아내는 고속 텔레메트리 수집기에서만 1,000건 배치 버퍼링을 쓴다."),
        ("pre_ln_match_vs_convert", "Qwen3-1.7B(Pre-LN+QK-Norm)를 수술할 때 EXAONE식 QK-Reorder-LN으로 바꿀까, Pre-LN+QK-Norm을 1:1 유지할까?", "기존 EXAONE 설정을 재사용하면 편하다는 전제는 28층 전체 잔차 경로의 정규화 위치를 뒤집어 사전학습 지식을 초기에 파괴한다.", "Qwen3 원본과 1:1 정합하는 `pre_ln` + `qk_norm=True` + `gqa_sub_ln=False`로 유지한다.", "모체 모델 자체가 OLMo-2/EXAONE-4.0 같은 Post-LN 계열일 때만 `qk_reorder_ln`을 사용한다."),
        ("exact_6144_split_vs_pad64", "Qwen3-1.7B FFN(`6144`)을 억지로 `n_blocks=64`로 타일링할까, `128 + 47×128 = 6144`로 정확 분할할까?", "64블록이 2의 거듭제곱이라 좋다는 전제는 원본 뉴런을 중복 복제해 쌍둥이 전문가와 불필요한 파라미터를 만든다.", "동적 `n_blocks=47`로 `128 + 47×128 = 6144` 무중복 정확 분할을 확정한다.", "원본 FFN 크기가 64의 배수가 아닌 비정렬 모델에서만 최소한의 패딩/타일링을 허용한다."),
        ("mean_fold_qk_norm_vs_trunc", "Qwen3 GQA(`head_dim=128`)의 `q_norm/k_norm`을 GLA(`head_dim=64`)로 옮길 때 앞 64개만 자를까, 두 절반을 평균 폴딩할까?", "앞 64개만 취해도 비슷하다는 전제는 뒤쪽 64개 채널에 할당된 스케일 분포를 완전히 버려 짝수/홀수 서브헤드 분산을 깨뜨린다.", "분할되는 두 64차원 절반의 최소제곱 대표값인 `view(2, 64).mean(dim=0)` 평균 폴딩으로 확정한다.", "GLA `head_dim`이 원본 GQA `head_dim`과 동일한 아키텍처에서는 1:1 직접 복사를 사용한다."),
        ("apache2_single_line_vs_dual", "상용/공개 배포 예정 모델에 비상업 라이선스 선생 데이터를 섞을까, 100% Apache 2.0 단일 라인으로 통일할까?", "품질이 조금 높으니 섞어도 된다는 전제는 배포 시점에 전체 모델의 법적 재배포를 차단하는 치명적 리스크를 남긴다.", "모체(`Qwen3-1.7B`)와 선생(`Qwen4-35B-A3B`), 코퍼스까지 100% Apache 2.0/허용적 라이선스 단일 라인으로 통일한다.", "외부 배포 없이 순수 사내 학술 논문 벤치마크 비교용 내부 실험에서만 비상업 모델을 대조군으로 쓴다."),
        ("concurrency_12_vs_1", "vLLM/llama-server 선생 추출 시 순차 1요청으로 돌릴까, `--concurrency 12` 비동기 병렬로 돌릴까?", "순차 요청이 코드가 간단하다는 전제는 35B MoE 서버의 연속 배칭을 전혀 못 써 A100 임대 시간을 6~10배 낭비한다.", "`--concurrency 12`(8~16 튜닝 가능) 비동기 세마포어 풀로 GPU 처리량을 포화시킨다.", "단일 슬롯만 열어둔 초저메모리 디버그 서버에서만 `--concurrency 1`로 낮춘다."),
        ("sft_thought_adaptive_vs_always", "일상/단순 질문에도 무조건 `<thought>`를 강제할까, 단순 질문은 즉답하고 복잡 질문만 `<thought>`를 쓸까?", "모든 응답에 사고 과정을 넣으면 똑똑해진다는 전제는 '안녕?'이나 단순 명령어 질문에 불필요한 지연과 토큰을 낭비한다.", "`collab_multiturn`에서 단순 질문은 `<thought>` 생략 즉답, 복잡 분석·디버깅만 `<thought>...</thought>`를 쓰도록 혼합 학습한다.", "수학 경시대회 전용 채점기처럼 모든 입력이 고난도 증명 문제인 단일 도메인 모델에서만 상시 `<thought>`를 켠다."),
        ("cjk_block_outside_code", "한국어 SFT 정제에서 응답 전체의 한자를 막을까, 코드블록 외부의 한국어 설명·`<thought>`만 막을까?", "전체에서 막으면 간단하다는 전제는 다국어 인코딩 테스트 코드나 정상적인 주석/유니코드 예제까지 오탐으로 버린다.", "펜스 코드블록(```...```) 내부는 제외하고 설명 및 `<thought>` 영역의 한자·일본어·베트남어 오염만 엄격 차단한다.", "코드가 전혀 없는 순수 한국어 산문 데이터셋에서만 전체 문자열 검사를 적용한다."),
        ("short_retry_feedback_vs_blind", "가드(한자/양비론/포맷) 실패 시 동일 프롬프트로 맹목 재시도할까, 위반 사유를 1줄 교정 지시로 덧붙여 재시도할까?", "온도 랜덤성만으로 재시도하면 된다는 전제는 같은 모델 습관이 반복 실패해 재시도 횟수만 소진한다.", "실패 사유에 맞춘 1줄 명시적 교정 피드백(예: '한자를 절대 쓰지 말고 순수 한글로만 답하라')을 추가해 재시도한다.", "단순 네트워크 타임아웃이나 HTTP 503 오류에서만 원문 그대로 재시도한다."),
        ("dynamic_p_threshold_sweep", "255H에서 런타임 성능 튜닝 시 직관으로 스레드 수를 고정할까, `main_bench` 실측 스윕으로 결정할까?", "이론 코어 수로 최적 설정을 예측할 수 있다는 전제는 Arrow Lake-H P/E 클럭 레일과 L3 공유 특성을 빗나간다.", "반드시 타깃 실리콘에서 `main_bench`로 `static6p`/`static14`/`dynamic`과 `lm_head` 모드를 실측해 기본값을 확정한다.", "실기 접근이 불가능한 교차 컴파일 CI 빌드 단계에서만 기존 실측 프로파일을 기본값으로 유지한다."),
        ("explicit_seed_everywhere", "코퍼스 빌더·추출기·수술 스크립트에 기본 랜덤 시드를 고정할까, 매번 무작위로 둘까?", "학습 데이터 순서는 랜덤이면 된다는 전제는 회귀 버그 발생 시 문제 배치를 재현 불가능하게 만든다.", "모든 스크립트에 `--seed 42` 결정적 시드를 기본 고정하고 메타 JSON에 시드를 기록한다.", "동일 프롬프트에서 다양한 후보 답변을 Best-of-N 샘플링할 때만 요청 인덱스별 파생 시드(`seed + idx`)를 쓴다."),
        ("pg_bouncer_vs_app_pool", "서버리스 워커 200개가 PostgreSQL에 동시 접속할 때 앱 커넥션 풀만 쓸까, PgBouncer 트랜잭션 풀링을 앞단에 둘까?", "ORM 풀 크기를 키우면 된다는 전제는 PostgreSQL 프로세스 컨텍스트 스위치로 CPU를 포화시킨다.", "PgBouncer 트랜잭션 풀링(`pool_mode=transaction`)을 앞단에 두고 DB `max_connections`를 200 이하로 묶는다.", "세션 단위 `LISTEN/NOTIFY`나 임시 테이블이 필수인 소수 장기 백그라운드 워커만 직접 연결한다."),
        ("l1_cache_tile_vs_naive", "C++ 행렬 곱셈 타일 크기를 16x16으로 고정할까, 타깃 CPU L1d(48 KiB) 기준으로 계산할까?", "고정 타일이 단순하다는 전제는 L1d 캐시 용량 변화에 따라 L1 미스율을 급증시킨다.", "L1d 48 KiB의 75% 안에 A/B/C 작업 블록이 들어가도록 타일 크기(예: 16행 × 64그룹 LUT)를 설계한다.", "메모리 대역폭이 압도적 병목인 batch=1 GEMV에서는 행 타일 16 + LUT 재사용 구조에 집중한다."),
        ("numa_local_alloc", "듀얼 소켓 NUMA 서버에서 추론 프로세스 1개를 2소켓에 걸쳐 띄울까, 소켓당 1인스턴스로 고정할까?", "코어를 다 합쳐야 빠르다는 전제는 소켓 간 UPI/Infinity Fabric 원격 메모리 지연으로 스레드 스케일링을 꺾는다.", "`numactl --cpunodebind=0 --membind=0`으로 소켓당 독립 인스턴스를 띄운다.", "단일 모델 가중치가 단일 소켓 물리 RAM 용량을 초과할 때만 인터리브 멀티소켓을 허용한다."),
        ("io_uring_vs_epoll_disk", "NVMe에서 수천 개 소형 청크 파일을 비동기 읽을 때 `epoll`을 쓸까, `io_uring`을 쓸까?", "`epoll`이 만능이라는 전제는 리눅스에서 일반 파일 FD가 `epoll`에서 항상 ready로 반환되어 실제로 블로킹되는 사실을 놓친다.", "고동시성 디스크 비동기 I/O는 `io_uring`(또는 커널 지원 불가 시 고정 스레드풀 `pread`)으로 확정한다.", "네트워크 소켓 이벤트 다중화 전용 서버에서는 호환성이 검증된 `epoll`을 유지한다."),
        ("simd_runtime_dispatch", "배포용 x86 C++ 추론 바이너리를 `-march=native`로 묶을까, 기본 AVX2+FMA 타깃 + 런타임 CPUID 분기로 빌드할까?", "`-march=native`가 제일 빠르다는 전제는 빌드 머신에 없는 명령어를 쓰는 다른 노트북에서 즉시 `SIGILL` 크래시를 낸다.", "`-mavx2 -mfma`를 기본 타깃으로 고정하고 AVX-512/VNNI 확장은 런타임 CPUID 디스패치로 분리한다.", "동일 실리콘 1대(예: 본인 255H 로컬 벤치) 전용 빌드에서만 `-march=native`를 허용한다."),
        ("canary_shadow_vs_ab", "새 양자화 추론 엔진 검증을 프로덕션 사용자 5% A/B로 바로 보낼까, 미러링(Shadow Traffic)으로 먼저 비교할까?", "A/B가 실제 지표를 본다는 전제는 신규 런타임의 수치 오차나 크래시를 실제 고객에게 노출한다.", "Shadow 트래픽으로 응답 일치율과 p99 지연을 먼저 24시간 검증한 뒤 Canary로 넘긴다.", "추천 클릭률처럼 사용자 상호작용 자체가 지표인 순위 모델 실험에서만 A/B 테스트를 쓴다."),
        ("dedup_bloom_vs_hashset", "수억 건 URL 크롤링 중복 제거에 파이썬 `set[str]`을 쓸까, 고정 메모리 블룸 필터/RocksDB를 쓸까?", "`set`이 정확하다는 전제는 1억 문자열 기준 15 GiB 이상 RAM을 먹어 OOM으로 죽는다.", "오탐률 0.1% 고정 크기 블룸 필터(약 180 MB)로 1차 필터링한다.", "단 0.1%의 오탐도 허용 불가능한 금융 거래 ID 중복 검사에서는 디스크 기반 KV/DB 유니크 인덱스를 쓴다."),
        ("monorepo_vs_polyrepo_ml", "모델 학습 파이썬 코드와 C++ 추론 런타임을 별도 저장소로 나눌까, 단일 모노레포로 둘까?", "언어별로 레포를 나누면 깔끔하다는 전제는 `.trit` 바이너리 포맷과 `vocab.bin` 변경 시 Python-C++ 패리티 동기화를 깨뜨린다.", "단일 모노레포에 `src/minicore/`와 `runtime/`을 함께 두고 단일 커밋으로 포맷 변경과 패리티 테스트를 원자적 검증한다.", "C++ 런타임이 독립 SDK 제품으로 별도 릴리스 팀과 버전 주기를 갖게 될 때만 서브모듈/패키지로 분리한다."),
        ("otel_trace_sampling", "초당 1만 요청 API 분산 트레이싱을 100% 전수 수집할까, 정상 1% + 에러/느린 요청 100% 테일 샘플링할까?", "전수 수집해야 놓치는 게 없다는 전제는 트레이싱 스토리지 비용이 본 서비스 인프라 비용을 역전시킨다.", "정상 트래픽 1% + 오류(5xx)/p99 초과 요청 100% 테일 샘플링으로 확정한다.", "초당 10건 미만의 저트래픽 결제 핵심 경로에서만 100% 전수 트레이싱을 유지한다."),
        ("s3_lifecycle_vs_manual", "학습 중간 체크포인트(수십 GB) 정리를 사람이 수동 삭제할까, 스토리지 수명주기 정책 + Top-K 자동 보존으로 둘까?", "나중에 지우면 된다는 전제는 A100 스토리지 쿼터 초과로 본 학습 마지막 에폭 저장을 실패시킨다.", "최근 2개 + 최고 검증 손실 1개만 자동 보존하고 7일 지난 임시 체크포인트는 정책으로 자동 만료한다.", "논문 재현용 최종 릴리스 체크포인트만 별도 불변 버킷/태그로 영구 보관한다."),
        ("tls_terminate_edge", "내부 VPC 마이크로서비스 간 암호화를 L4 로드밸런서에서 끝내고 평문 전송할까, mTLS로 종단 간 유지할까?", "VPC 내부는 안전하다는 전제는 측면 이동(lateral movement) 사고 시 모든 내부 트래픽을 무방비 노출한다.", "외부 엣지 TLS 종단 후 내부도 자동 인증서 갱신 mTLS를 유지한다.", "단일 머신 로컬호스트 루프백(`127.0.0.1`) 통신에서만 평문 HTTP를 허용한다."),
        ("strict_json_vs_regex_sft", "텍스트 증류에서 선생 모델에게 JSON 래핑을 강제할까, 자연스러운 마크다운 + `<thought>` 태그를 직접 뽑을까?", "JSON으로 감싸면 파싱이 쉽다는 전제는 코드블록 이스케이프 깨짐(`\\n`, `\\\"`)으로 정상 코드 샘플을 30% 탈락시킨다.", "자연스러운 마크다운 + `reasoning_content`/`<thought>` 직접 출력으로 뽑고, 스크립트가 JSONL 레코드로 감싼다.", "객관식 문제/정답 키/유의어 배열처럼 기계 채점이 필수인 구조화 데이터셋에서만 JSON 스키마를 강제한다."),
        ("token_cap_adaptive", "추출기 `max_tokens`를 모든 트랙에 4096으로 통일할까, 단순 협업 640 / 복잡 트랙 1400으로 차등 상한을 둘까?", "넉넉히 4096을 주면 안 잘린다는 전제는 추론 루프에 빠진 1% 샘플이 전체 병렬 워커 처리량을 반토막 낸다.", "단순 즉답 640, 복잡/디버깅/설계 1400으로 차등 `max_tokens`와 문자 길이 가드를 건다.", "장문 리팩토링(300라인 이상 단일 파일 변환) 전용 트랙을 별도로 열 때만 해당 트랙 상한을 2560으로 올린다."),
        ("grad_norm_clip_1_vs_none", "QAT 어닐링 중 Gradient Clipping을 끌까, `max_norm=1.0`으로 상시 켤까?", "학습률이 낮으면 클리핑이 필요 없다는 전제는 STE 경계 교차 스텝에서 간헐적으로 튀는 기울기 스파이크를 방치한다.", "`clip_grad_norm_(1.0)`을 Stage A/B/C 전 구간에 상시 활성화한다.", "기울기 크기 분포 자체를 진단하는 10스텝 디버그 계측 실행에서만 클리핑 전 노름을 별도 기록한다."),
        ("int8_vs_fp16_pkm_values", "Tier 2 PKM 262,144개 값 테이블을 RAM에 FP16(1 GiB)으로 둘까, 행별 대칭 INT8(512 MiB)로 둘까?", "FP16이 정밀하다는 전제는 메모리 점유와 캐시 미스 대역폭을 정확히 2배 늘린다.", "행별 대칭 INT8 + FP32 행 스케일(512 MiB RAM, 64 KiB/tok)로 확정한다.", "PKM 슬롯 수가 65K 이하로 작아 FP16도 128 MiB 미만인 소형 프로토타입에서만 FP16을 허용한다."),
        ("ro_mmap_vs_rw_weight", "C++ 런타임이 `.trit` 파일을 `PROT_READ` 읽기 전용 `mmap`으로 열까, `PROT_READ|PROT_WRITE`로 열까?", "쓰기 권한이 있으면 제자리 수정이 편하다는 전제는 런타임 버그가 가중치 페이지를 조용히 오염시키고 커널 페이지 공유를 깨뜨린다.", "`PROT_READ, MAP_PRIVATE` 읽기 전용 매핑을 강제해 가중치 불변성을 하드웨어 페이지 보호로 보장한다.", "오프라인 체크포인트 변환기가 파일을 직접 생성할 때만 일반 쓰기 파일 핸들을 쓴다."),
        ("exact_int_eval_py", "PyTorch eval 모드에서 `BitLinear`를 부동소수 `F.linear(x_q, w_q)`로 둘까, 정수 선행 곱 + 단일 후스케일(`F.linear(x_int, q_w) * (sx * sw)`)로 맞출까?", "수학적으로 같다는 전제는 FP32 누적 반올림 차이로 C++ INT32 LUT와의 검증 오차를 불필요하게 키운다.", "`no_grad` FP32 평가 경로는 C++ Track A INT32 LUT와 동일한 정수 선행 곱 + 단일 후스케일로 정합한다.", "역전파가 필요한 학습 모드에서만 STE 미분 경로를 실행한다."),
        ("pkm_subkey_split_2d", "262,144개 메모리 슬롯 검색에 단일 262K 선형 스캔을 쓸까, 512×512 Product Key 2D 분해를 쓸까?", "선형 스캔이 정확하다는 전제는 토큰당 262K 내적 연산으로 CPU 추론을 마비시킨다.", "512 + 512 서브키 조합 후 Top-32×32 후보에서 글로벌 Top-32를 뽑는 Product Key 2D 분해로 확정한다(연산량 256배 절감).", "메모리 슬롯 수가 1,024개 이하인 초소형 어댑터에서만 단순 선형 스캔을 쓴다."),
        ("two_stage_conf_softmax", "2-Stage `lm_head` 조기 탈출 기준을 Top-1 로짓 절대값 임계치로 할까, Hot-4K Softmax 최대 확률(`>= 0.85`)로 할까?", "로짓 절대값이 계산이 싸다는 전제는 토큰/레이어별 로짓 스케일 변동 때문에 일관된 오차율을 보장할 수 없다.", "AVX2 벡터화 `hot_softmax_confidence_avx2`(~2µs) 기반 확률 임계값 `>= 0.85`로 확정한다.", "출력 헤드가 온도 보정된 고정 범위 코사인 로짓으로 강제 정규화된 특수 분류기에서만 마진 임계치를 고려한다."),
        ("vocab_48k_align64", "가지치기 목표 어휘 크기를 50,000으로 잡을까, 64B/AVX2/INT4 블록 정렬되는 `49,152 (48×1024)`로 잡을까?", "50,000이 딱 떨어지는 숫자라는 전제는 `50000 % 64 = 16` 잔여 행 처리와 타일 패딩 복잡도만 남긴다.", "`49,152 (3 × 2^14)`와 `hot_vocab_size = 4,096 (2^12)`로 확정해 16행/64행 SIMD 타일과 정확히 나누어떨어지게 한다.", "외부 표준 벤치마크 고정 보캡과 1:1 토큰 ID 호환이 법적/규격상 강제될 때만 비정렬 크기를 수용한다."),
        ("sync_fifo_power2", "합성 가능 동기 FIFO 깊이 `DEPTH`를 임의 정수(예: 10)로 열까, 2의 거듭제곱(`2^k`)으로 제한할까?", "임의 깊이가 유연하다는 전제는 포인터 래핑에 모듈로/비교기 회로를 추가해 Fmax를 깎는다.", "깊이를 2의 거듭제곱으로 고정하고 `static_assert`로 강제해 단순 1비트 확장 이진 카운터 래핑을 유지한다.", "특수 통신 프레임 규격이 정확히 비-2의 거듭제곱 깊이를 강제하고 면적이 극도로 빠듯할 때만 비교기 래핑을 쓴다."),
        ("axi_skid_vs_comb_ready", "긴 파이프라인 체인에서 `ready` 신호를 10단 조합 와이어로 직결할까, 2~3단마다 Skid Buffer로 끊을까?", "조합 직결이 레이턴시 0이라는 전제는 `ready` 팬아웃 경로가 전체 칩의 크리티컬 패스가 되어 클럭 주파수를 반토막 낸다.", "타이밍 경계마다 2-엔트리 Skid Buffer로 `valid`와 `ready` 양쪽 조합 경로를 모두 레지스터링한다.", "20MHz 이하 초저속 주변장치 제어 버스에서만 조합 직결을 허용한다."),
        ("sft_val_holdout_leak", "Hot-4K 빈도 재보정 코퍼스에 평가용 벤치마크 문장을 넣을까, 엄격히 제외(zero overlap)할까?", "어차피 토큰 빈도만 세니 괜찮다는 전제는 Hot-4K 적중률 지표를 과대 포장해 실사용 일반화 성능을 가린다.", "평가 도메인(`BENCHMARK_DOMAINS`, `build_parity_cases`)과 보정 코퍼스를 엄격 분리하고 별도 Unseen Held-Out 지표까지 함께 보고한다.", "배포 직전 실제 고객사 실트래픽 로그로 최종 1회 프로덕션 재보정할 때만 운영 로그를 입력으로 쓴다."),
        ("git_track_48k_tok", "48K `pruned_tokenizer.json`, `vocab_map.json`, `vocab.bin`(합계 4.2MB)을 매번 A100에서 다시 만들까, Git에 올려 바로 쓸까?", "생성 산출물은 전부 Git에서 빼야 한다는 전제는 A100 인스턴스마다 토크나이저 버전 드리프트와 초기 준비 시간을 낭비한다.", "4.2MB 경량 고정 토크나이저 산출물 3종은 `.gitignore` 예외로 Git에 추적해 A100에서 즉시 동일 ID로 학습한다.", "수백 MB 이상인 모델 가중치(`.safetensors`, `.trit`, `.pt`)와 코퍼스(`.bin`)는 절대 Git에 올리지 않는다."),
        ("single_script_a100_run", "A100에서 Stage A/B/C 파라미터를 매번 수동 CLI로 칠까, 검증된 Config YAML + `--base-arch qwen3` 표준 플래그로 고정할까?", "수동 입력이 유연하다는 전제는 `norm_eps`, `rope_theta`, `seq_len` 오타 한 글자로 수 시간 GPU 학습을 망친다.", "`configs/tritline_v03_qwen3_17b.yaml`을 단일 진실 원천(SSOT)으로 두고 CLI는 단계·경로·컴파일 옵션만 넘긴다.", "초기 LR 스윕 같은 일회성 50스텝 탐색 실험에서만 `--lr` 오버라이드를 사용한다."),
        ("zero_regression_gate", "새 Qwen3 브랜치에서 기존 EXAONE/v0.2 코드와 테스트를 지워버릴까, 제로 회귀로 100% 공존시킬까?", "안 쓸 거니 지우는 게 깔끔하다는 전제는 기존 실측 벤치마크 기준선과 C++ 커널 검증 게이트를 잃게 만든다.", "`v0.1`/`v0.2`/`v0.3(EXAONE)` 설정·테스트·C++ `main_verify`를 단 하나도 깨뜨리지 않고 Qwen3 B3를 깔끔한 확장으로 공존시킨다.", "v1.0 정식 릴리스 후 모든 레거시 포맷 지원 종료(EOL)가 공식 결정되었을 때만 별도 정리 PR로 제거한다."),
    ]

    all_items = topics + extra_domains + matrix_cases + pair_specs + more_pairs
    # Ensure >= 100 distinct arch_decision seeds
    seeds: list[SeedTask] = []
    for slug, q, premise, decision, switch_cond in all_items:
        prompt = (
            f"[아키텍처 의사결정] {q}\n"
            "전제를 먼저 점검하고, 양비론 없이 명확한 1안과 마지막에 전환 조건 1줄을 제시해줘."
        )
        thought = (
            f"먼저 질문의 숨은 전제를 점검한다: {premise} "
            "애매하게 양쪽을 다 칭찬하지 말고 실측/구조적 근거로 단일안을 확정하고, 전환 조건을 1줄로 못 박자."
        )
        answer = (
            f"### 전제 점검\n{premise}\n\n"
            f"### 최종 결정\n{decision}\n\n"
            f"전환 조건: {switch_cond}"
        )
        seeds.append(
            SeedTask(
                track="arch_decision",
                subtask=slug,
                require_thought=True,
                system_prompt=SYSTEM_PROMPTS["arch_decision"],
                user_turns=(prompt,),
                mock_thoughts=(thought,),
                mock_answers=(answer,),
            )
        )
    return seeds


def _build_collab_multiturn_seeds() -> list[SeedTask]:
    """105+ distinct Korean engineering colleague 2-3 turn seeds (mix of simple no-thought & complex thought)."""
    simple_pairs: list[tuple[str, str, str, str, str]] = [
        ("git_cherry_pick", "특정 커밋 하나만 현재 브랜치로 가져오는 git 명령어가 뭐였지?",
         "`git cherry-pick <커밋해시>` 쓰면 돼요. 충돌 나면 해결하고 `git cherry-pick --continue` 하면 끝납니다.",
         "충돌 났는데 그냥 취소하고 싶으면?",
         "`git cherry-pick --abort` 치면 깨끗하게 원복돼요."),
        ("df_disk_check", "리눅스에서 현재 디렉토리 디스크 남은 용량 사람 읽기 좋게 보는 명령어?",
         "`df -h .` 치면 현재 마운트 파티션의 전체·사용·가용 용량이 바로 나와요.",
         "폴더별로 용량 제일 큰 상위 10개도 같이 보려면?",
         "`du -h --max-depth=1 . | sort -hr | head -n 10` 쓰면 제일 큰 폴더부터 바로 보입니다."),
        ("tmux_detach", "tmux 세션 안에서 작업 안 죽이고 잠깐 빠져나오는 단축키가 뭐였더라?",
         "`Ctrl+b` 누르고 뗀 다음 `d` 누르면 detach돼요. 다시 붙을 땐 `tmux attach -t <세션명>` 쓰면 됩니다.",
         "현재 떠 있는 세션 목록 확인은?",
         "`tmux ls` 치면 목록이 바로 나와요."),
        ("pytest_single", "pytest에서 특정 테스트 함수 하나만 로그 출력 보면서 돌리려면?",
         "`pytest -v -s tests/파일명.py -k 함수이름`으로 돌리면 `print` 출력까지 실시간으로 다 보여요.",
         "첫 실패에서 바로 멈추게 하려면?",
         "`-x` 옵션만 붙여서 `pytest -v -s -x ...`로 실행하면 됩니다."),
        ("cmake_release", "CMake 빌드할 때 릴리스 최적화 켜고 코어 수만큼 병렬 빌드하는 명령어 알려줘.",
         "`cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j$(nproc)`로 한 번에 됩니다.",
         "기존 빌드 캐시 싹 밀고 다시 하려면?",
         "`rm -rf build` 후 위 명령어를 그대로 다시 돌리면 깔끔해요."),
        ("nvidia_smi_watch", "GPU 메모리랑 온도 1초마다 실시간 모니터링하는 간단한 명령어?",
         "`nvidia-smi -l 1` 쓰면 1초 간격으로 계속 갱신돼요. 더 깔끔하게 보려면 `watch -n 1 nvidia-smi`도 좋습니다.",
         "VRAM 사용량이랑 사용률만 한 줄로 뽑고 싶을 땐?",
         "`nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv -l 1` 쓰면 됩니다."),
        ("venv_activate", "파이썬 가상환경 새로 만들고 `requirements.txt` 까는 커맨드 한 줄로 줘.",
         "`python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`로 바로 준비돼요.",
         "현재 어떤 파이썬이 잡혔는지 확인은?",
         "`which python`이나 `.venv/bin/python --version`으로 확인하면 됩니다."),
        ("jsonl_count", "JSONL 파일 줄 수랑 마지막 2줄만 빠르게 확인하려면?",
         "`wc -l 파일.jsonl && tail -n 2 파일.jsonl` 치면 건수랑 최근 레코드 2개가 바로 보여요.",
         "특정 트랙(`arch_decision`) 건수만 세려면?",
         "`grep -c '\"track\": \"arch_decision\"' 파일.jsonl`로 바로 셀 수 있어요."),
        ("ssh_port_forward", "원격 A100 서버 8000번 포트를 내 노트북 8000번으로 터널링하는 ssh 명령어?",
         "`ssh -N -L 8000:127.0.0.1:8000 유저@서버주소` 실행해 두면 로컬 `http://127.0.0.1:8000`으로 바로 붙어요.",
         "백그라운드로 띄우려면?",
         "`-f` 옵션을 추가해서 `ssh -fN -L 8000:127.0.0.1:8000 유저@서버주소`로 띄우면 됩니다."),
        ("git_stage_ignored", "`.gitignore`에 걸려 있는 특정 작은 파일 하나만 강제로 Git에 추가하는 법?",
         "`git add -f 경로/파일명` 쓰면 강제로 스테이징돼요. 반복 쓸 거면 `.gitignore`에 `!경로/파일명` 예외를 넣는 게 더 안전합니다.",
         "이미 올라간 상태 확인은?",
         "`git status -sb`로 바로 확인할 수 있어요."),
        ("rg_search_ext", "프로젝트에서 `.cpp`랑 `.hpp` 파일만 대상으로 `head_dim` 검색하는 grep 명령어?",
         "`grep -rn --include='*.cpp' --include='*.hpp' 'head_dim' runtime/` 쓰면 정확히 C++ 파일만 뒤져줘요.",
         "매칭된 파일 이름만 보고 싶을 땐?",
         "`-l` 옵션을 추가해서 `grep -rl --include='*.cpp' 'head_dim' runtime/` 하면 됩니다."),
        ("python_http_serve", "현재 폴더 파일을 임시 웹서버로 잠깐 공유하는 파이썬 원라이너?",
         "`python3 -m http.server 8080 --bind 127.0.0.1` 치면 로컬 8080 포트로 바로 열립니다.",
         "끝낼 때는?",
         "터미널에서 `Ctrl+C` 누르면 즉시 종료돼요."),
        ("tar_zstd", "폴더를 Zstd로 빠르게 압축하고 푸는 tar 명령어 알려줘.",
         "압축은 `tar --zstd -cf out.tar.zst 대상폴더`, 해제는 `tar --zstd -xf out.tar.zst`입니다.",
         "내용물만 미리 보려면?",
         "`tar --zstd -tf out.tar.zst | head` 치면 풀지 않고 목록만 확인할 수 있어요."),
        ("lscpu_cache", "리눅스에서 CPU 코어 수랑 L3 캐시 크기 확인하는 제일 간단한 명령어?",
         "`lscpu | grep -E 'Model name|CPU\\(s\\)|L1d|L2|L3'` 치면 핵심 스펙만 딱 모여 나옵니다.",
         "코어별 L3 공유 도메인까지 보려면?",
         "`cat /sys/devices/system/cpu/cpu*/cache/index3/shared_cpu_list`로 코어별 L3 소속을 바로 볼 수 있어요."),
        ("curl_openai_models", "로컬 vLLM 서버 `/v1/models` 살아 있는지 curl로 확인하는 명령어?",
         "`curl -s http://127.0.0.1:8000/v1/models | python3 -m json.tool` 치면 모델 목록이 예쁘게 출력돼요.",
         "타임아웃 3초만 걸고 싶으면?",
         "`curl -s --max-time 3 http://127.0.0.1:8000/v1/models`처럼 `--max-time 3`을 붙이면 됩니다."),
        ("chmod_exec", "새로 만든 파이썬 스크립트에 실행 권한 주는 명령어?",
         "`chmod +x scripts/파일명.py` 하면 바로 `./scripts/파일명.py`로 실행할 수 있어요.",
         "권한 제대로 들어갔는지 확인은?",
         "`ls -l scripts/파일명.py`에서 `-rwxr-xr-x`의 `x`를 확인하면 됩니다."),
        ("git_branch_new", "현재 커밋 기준으로 새 브랜치 만들고 바로 이동하는 git 명령어?",
         "`git switch -c 새브랜치명` 쓰면 생성과 전환이 한 번에 끝나요.",
         "지금 어떤 브랜치인지 확인은?",
         "`git branch --show-current` 치면 현재 브랜치 이름만 깔끔하게 나옵니다."),
        ("ps_rss_check", "특정 PID의 현재 메모리(RSS)랑 피크 메모리(VmHWM) 확인하는 명령어?",
         "`grep -E 'VmRSS|VmHWM' /proc/<PID>/status` 치면 현재와 피크 RAM이 KB 단위로 바로 나와요.",
         "실행 중인 파이썬 프로세스 PID 찾는 건?",
         "`pgrep -af python` 치면 명령줄이랑 PID가 같이 뜹니다."),
        ("sed_line_slice", "긴 파일에서 120번 줄부터 160번 줄까지만 출력하는 리눅스 명령어?",
         "`sed -n '120,160p' 파일명` 쓰면 정확히 그 구간만 깔끔하게 출력돼요.",
         "줄 번호도 같이 붙여서 보려면?",
         "`nl -ba 파일명 | sed -n '120,160p'` 하면 줄 번호까지 함께 보입니다."),
        ("diff_two_files", "두 설정 파일 차이만 통합 diff 형식으로 보기 좋게 출력하려면?",
         "`diff -u a.yaml b.yaml` 쓰면 바뀐 줄 앞뒤 문맥까지 깔끔하게 보여줘요.",
         "차이 여부만 종료 코드로 체크할 땐?",
         "`diff -q a.yaml b.yaml` 쓰면 같을 때 0, 다를 때 1을 돌려줍니다."),
        ("sha256_verify", "다운로드한 모델 파일 무결성 해시 확인하는 명령어가 뭐지?",
         "`sha256sum 파일명` 치면 64자리 SHA-256 해시가 바로 계산돼요.",
         "체크섬 파일이랑 자동 대조하려면?",
         "`sha256sum -c checksums.sha256` 실행하면 OK/FAILED로 자동 판정해 줍니다."),
        ("git_diff_stat", "지금 수정한 파일 목록이랑 추가·삭제 줄 수만 요약해서 보고 싶어.",
         "`git diff --stat` 치면 파일별 변경량과 합계만 한눈에 정리돼요.",
         "스테이징된 변경만 보려면?",
         "`git diff --cached --stat` 치면 됩니다."),
        ("python_json_fmt", "한 줄로 뭉쳐진 JSON 파일을 보기 좋게 들여쓰기해서 확인하는 법?",
         "`python3 -m json.tool input.json | head -n 40` 치면 별도 툴 설치 없이 바로 예쁘게 포맷돼요.",
         "한글이 `\\uXXXX`로 안 깨지게 보려면?",
         "`jq . input.json`을 쓰거나 파이썬에서 `json.dumps(obj, indent=2, ensure_ascii=False)`를 쓰면 한글이 그대로 보입니다."),
        ("kill_port_proc", "8000번 포트를 잡고 있는 프로세스가 뭔지 찾는 명령어?",
         "`ss -tlnp | grep :8000` 치면 리스닝 중인 PID와 프로세스 이름이 바로 떠요.",
         "정상 종료 시그널 보내는 건?",
         "`kill -TERM <PID>` 먼저 보내고, 안 내려갈 때만 `kill -9 <PID>` 쓰면 됩니다."),
        ("env_hf_offline", "HuggingFace 라이브러리가 네트워크 요청 안 하고 로컬 캐시만 쓰게 하는 환경변수가 뭐였지?",
         "`HF_HUB_OFFLINE=1` 붙여 실행하면 로컬 캐시만 조회하고 네트워크는 아예 안 탑니다.",
         "타임아웃만 짧게 제한하고 싶을 땐?",
         "`HF_HUB_DOWNLOAD_TIMEOUT=10`으로 초 단위 타임아웃을 걸 수 있어요."),
        ("num_tokens_calc", "uint16 `.bin` 파일 크기가 120,000,000 바이트면 토큰 수가 몇 개야?",
         "토큰당 2바이트니까 정확히 `60,000,000`(6천만) 토큰이에요.",
         "val 2% 떼면 train은 몇 개지?",
         "train `58,800,000` 토큰, val `1,200,000` 토큰입니다."),
        ("l3_gla_calc", "GLA 24층, 32헤드, head_dim 64, FP16(2B)이면 상태 크기가 정확히 몇 MiB야?",
         "`24 × 32 × 64 × 64 × 2 = 6,291,456 B`, 정확히 `6.00 MiB`예요.",
         "GQA 4층, 8 KV헤드, 윈도우 1024, head_dim 128, INT8이면?",
         "K·V 두 개라 `4 × 2 × 8 × 1024 × 128 × 1 = 8,388,608 B`, 정확히 `8.00 MiB`입니다. 합계 14.00 MiB예요."),
        ("ffn_split_calc", "Qwen3-1.7B `intermediate_size=6144`에서 `d_shared=128` 빼고 `block_size=128`로 나누면 블록 몇 개야?",
         "`(6144 - 128) / 128 = 6016 / 128 = 47`개예요. 나머지 0으로 딱 떨어집니다.",
         "Top-8이면 토큰당 활성 FFN 차원은?",
         "`128 + 8 × 128 = 1,152` 차원(전체의 18.75%)만 활성화돼요."),
        ("int4_hot4k_calc", "Hot-4K(4096) × d_model(2048)을 INT4(0.5B) + 행별 FP32 스케일로 저장하면 몇 MiB야?",
         "데이터 `4096 × 1024 = 4.00 MiB`에 스케일 `4096 × 4B = 16 KiB`를 더해 약 `4.016 MiB`예요.",
         "INT8 대비 얼마나 줄어드는 거지?",
         "INT8이 `8.016 MiB`니까 정확히 절반(`-4.00 MiB`)이 줄어서 L3 24 MiB 여유가 확 살아나요."),
        ("pkm_slots_calc", "PKM `n_keys=512`, `d_model=2048`, INT8이면 전체 RAM과 토큰당(top_k=32) 읽기량이 얼마야?",
         "슬롯이 `512² = 262,144`개라 전체 RAM은 `512.00 MiB`, 토큰당 읽기는 `32 × 2048 × 1B = 64 KiB`예요.",
         "메모리 대역폭 부담은 거의 없겠네?",
         "맞아요, 토큰당 0.0625 MiB라 코어 DRAM 스트리밍 대비 0.1% 미만입니다."),
        ("git_log_oneline", "최근 커밋 10개만 한 줄 그래프로 깔끔하게 보는 git 명령어?",
         "`git log --oneline --graph -n 10` 치면 브랜치 흐름과 메시지가 한눈에 나와요.",
         "특정 파일 변경 이력만 보려면?",
         "`git log --oneline -n 10 -- 경로/파일명` 하면 됩니다."),
        ("c_alignof_check", "C++20에서 구조체가 정확히 128바이트인지 컴파일 타임에 강제하는 문법?",
         "`static_assert(sizeof(TritHeader) == 128, \"must be 128 bytes\");` 한 줄 넣으면 어긋나는 순간 빌드가 바로 막아줘요.",
         "정렬 조건도 같이 검증하려면?",
         "`static_assert(alignof(TritHeader) == 8);`을 바로 아래에 같이 두면 됩니다."),
        ("torch_dtype_check", "PyTorch 모델 안에서 FP32가 아닌 1D 파라미터가 있는지 한 줄로 검사하는 법?",
         "`[n for n, p in model.named_parameters() if p.ndim == 1 and p.dtype != torch.float32]`가 빈 리스트인지 확인하면 돼요.",
         "Norm 가중치까지 같이 체크하려면?",
         "Norm 가중치도 전부 1D(`ndim == 1`)라서 위 한 줄로 RMSNorm과 1D 스케일이 다 걸립니다."),
        ("wc_code_lines", "특정 폴더의 파이썬 파일 총 라인 수 빠르게 세는 명령어?",
         "`wc -l src/minicore/*.py` 치면 파일별 줄 수랑 합계가 바로 나와요.",
         "빈 줄 빼고 대략 보려면?",
         "`grep -cve '^\\s*$' src/minicore/*.py`로 비어있지 않은 줄만 셀 수 있어요."),
        ("yaml_1e6_tip", "YAML에 `norm_eps: 1e-6` 썼더니 파이썬에서 문자열로 읽히는데 왜 그래?",
         "PyYAML이 YAML 1.1 규칙이라 소수점 없는 `1e-6`을 문자열로 봐요. `1.0e-6`으로 쓰면 float으로 바로 파싱됩니다.",
         "코드 쪽 방어도 넣는 게 좋겠지?",
         "네, `float(cfg['norm_eps'])`로 한 번 더 감싸두면 실수를 원천 차단할 수 있어요."),
        ("bash_set_euo", "배치 실행 쉘 스크립트 맨 위에 항상 넣어두는 안전 헤더 1줄?",
         "`set -euo pipefail` 넣어두면 중간 명령 실패·미정의 변수·파이프 오류에서 즉시 멈춰서 사고를 막아줘요.",
         "실행되는 명령어까지 로그로 찍으려면?",
         "`set -euxo pipefail`처럼 `x`만 추가하면 됩니다."),
        ("python_time_perf", "파이썬에서 구간 실행 시간 정밀하게 재려면 `time.time()` 대신 뭘 써야 해?",
         "단조 시계인 `time.perf_counter()`를 쓰세요. 시스템 시간 보정에 흔들리지 않고 나노초 해상도로 잽니다.",
         "밀리초로 출력하려면?",
         "`(time.perf_counter() - t0) * 1000.0`으로 변환해서 찍으면 돼요."),
        ("hf_snapshot_cfg_only", "HuggingFace에서 모델 가중치 빼고 `config.json`이랑 토크나이저만 가볍게 받는 법?",
         "`hf_hub_download('Qwen/Qwen3-1.7B', 'config.json', local_dir=...)`처럼 파일명을 명시해서 받으면 `.safetensors`는 아예 안 건드려요.",
         "디스크 보호용으로 안전하겠네.",
         "맞아요, 몇 MB만 내려받아서 255H 로컬 디스크를 전혀 안 채웁니다."),
        ("cpp_asan_flags", "C++ 런타임 메모리 오류 잡을 때 컴파일러에 붙이는 Sanitizer 플래그가 뭐였지?",
         "`-fsanitize=address,undefined -fno-omit-frame-pointer -g` 붙여서 빌드하고 테스트 돌리면 OOB랑 UB가 바로 잡혀요.",
         "벤치마크할 땐 꼭 빼야지?",
         "당연하죠, 벤치마크는 `-O3 -mavx2 -mfma` 순정 릴리스 빌드로 재야 합니다."),
        ("git_stash_pop", "작업하던 변경사항 잠깐 치워두고 다른 브랜치 확인한 뒤 다시 복구하는 법?",
         "`git stash push -m 'wip'`로 치우고, 돌아와서 `git stash pop` 하면 그대로 복원돼요.",
         "추적 안 된 새 파일까지 같이 치우려면?",
         "`git stash push -u -m 'wip'`처럼 `-u` 옵션을 붙이면 됩니다."),
    ]

    complex_dialogues: list[tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = [
        (
            "qwen3_head_dim_migration",
            (
                "Qwen3-1.7B를 B3(24 GLA + 4 GQA)로 이식하려는데, GQA는 head_dim=128이고 GLA는 L3 때문에 head_dim=64로 가야 해. 가중치 매핑할 때 어디가 제일 위험해?",
                "좋아, 그럼 C++ 런타임 쪽 `.trit` 헤더는 기존 v2 파일 안 깨고 어떻게 확장하는 게 깔끔할까?",
                "검증 테스트는 어떤 최소 구성으로 짜야 3가지 함정을 한 방에 잡을 수 있을까?",
            ),
            (
                "Qwen3-1.7B는 16Q/8KV × 128 구조다. 이걸 32H × 64 GLA로 변환할 때 핵심 위험은 세 가지다: K/V 타일링 채널 정렬, q_norm/k_norm 길이 128→64 불일치, 그리고 `decay_proj` 출력 차원이 16이 아니라 32라는 점이다.",
                "`.trit` 헤더는 `static_assert(sizeof(TritHeader) == 128)`으로 고정되어 있다. 미사용 `arch_flags` 상위 비트(bit 4 + bits 16..23)에 `gla_n_heads`를 넣고, 로더에서 `decay_proj.bias` shape[0]으로도 자동 추론하게 하면 v2/v3 100% 하위 호환이 유지된다.",
                "합성 미니 모델에서 `gla_hd=32 != gqa_hd=64`, `n_blocks=7`, `pre_ln`+`qk_norm`, tied→untied `lm_head`를 동시에 켜서 수술→Stage A→Stage B→`.trit`→C++ `main_verify`까지 원샷으로 통과시키면 3대 함정이 전부 검증된다.",
            ),
            (
                "가장 위험한 지점은 세 군데예요.\n1. **K/V 확장 채널 정렬**: 원본 `[8×128, 2048]`을 먼저 Q 헤드 쌍에 맞게 `repeat_interleave(2)`로 `[16×128, 2048]`을 만든 뒤 `[32×64, 2048]`로 봐야 각 64차원 Q 서브헤드가 정확한 대응 KV 서브헤드와 짝지어집니다.\n2. **`q_norm`/`k_norm` 길이 차(128→64)**: 앞 64개만 자르면 뒤쪽 절반 스케일이 날아가므로 `view(2, 64).mean(dim=0)` 평균 폴딩으로 이식해야 분산이 안정됩니다.\n3. **`decay_proj` 및 예산 계산**: GLA `decay_proj`와 `gla_state`가 `n_heads=16`이 아닌 `gla_n_heads=32`를 쓰도록 `config.py`, `mixers.py`, `model.cpp`를 모두 분리해야 합니다.",
                "128바이트 `TritHeader` 크기는 그대로 두고, `arch_flags`의 여유 비트(`bit 4 = MIXED_HEAD_DIM`, `bits 16..23 = gla_n_heads`)를 쓰면 됩니다. 여기에 로더가 첫 GLA 층 `decay_proj.bias`의 `shape[0]`까지 교차 확인하게 두면 기존 v2/EXAONE v3 파일은 단 1바이트도 안 바뀌고 100% 하위 호환됩니다.",
                "`d_model=256`, `gqa: 4H/2KV×64`, `gla: 8H×32`, `n_blocks=7`, `d_shared=64`, `pre_ln+qk_norm`, tied→untied `lm_head` 조합으로 합성 미니 Qwen3를 만들어 수술 → Stage A(3스텝) → Stage B QAT(3스텝) → `.trit` Export → C++ `main_verify` (`< 1e-3`, argmax 100%)를 돌리면 3대 함정과 Python-C++ 패리티를 한 번에 증명할 수 있어요.",
            ),
        ),
        (
            "a100_stage_abc_schedule",
            (
                "엘리스클라우드 A100 80GB에서 Stage A, B, C를 순서대로 돌릴 건데 메모리랑 속도 최적화 포인트 좀 짚어줘.",
                "BF16 학습할 때 QAT 1.58-bit 스케일이 깨지지 않으려면 코드에서 꼭 확인해야 할 부분은?",
            ),
            (
                "A100 80GB는 1.7B 모델에 여유가 크므로 `--no-grad-ckpt`로 30% 재연산 오버헤드를 없애고, Stage B에서는 동적 라우팅 FFN 그래프 브레이크를 피해 `--compile mixers_only`를 쓰는 게 핵심이다.",
                "BF16 가수부는 7비트뿐이라 RMSNorm 제곱합, AbsMean 삼진 스케일, 동적 INT8 활성화 스케일을 BF16으로 계산하면 언더플로우/오차가 생긴다. 1D 파라미터 마스터 FP32 유지 + 스케일 연산 `.float()` 승격이 필수다.",
            ),
            (
                "A100 80GB 기준 핵심 최적화 4가지입니다.\n1. **`--no-grad-ckpt`**: 1.7B 모델은 80GB 안에 충분히 들어가므로 체크포인팅을 꺼서 역전파 속도를 ~30% 당기세요.\n2. **`--compile mixers_only`**: Sparse FFN과 PKM은 동적 인덱스 때문에 재컴파일이 잦으니, 28개 GLA/GQA 믹서만 선택 컴파일하는 게 가장 안정적으로 빠릅니다.\n3. **Stage A 온라인 증류**: BF16 원본 `Qwen3-1.7B` 선생을 Frozen으로 띄워 `vocab_map`으로 로짓을 48K 슬라이싱한 뒤 KL + 레이어별 MSE를 바로 먹이세요.\n4. **Stage C SFT**: `--seq-len 2560`, assistant 토큰만 마스킹하고 끝나면 바로 `.trit` v3 자동 Export까지 연결해 두면 실수할 여지가 없습니다.",
                "세 군데를 반드시 FP32로 고정해야 합니다.\n- `RMSNorm`: 분산 제곱합과 `rsqrt`, 가중치 곱까지 FP32 계산 후 출력만 BF16 복귀\n- `ternary_quantize` / `int8_act_quant`: `abs().mean()`과 `abs().amax() / 127` 스케일 산출을 `.float()`에서 수행\n- `router_bias`, `pkm.gate`, `pkm.log_temp` 등 모든 1D 파라미터를 FP32 마스터 가중치로 유지하고, `pkm.values`는 `weight_decay=0.0` 그룹으로 격리하세요.",
            ),
        ),
        (
            "verilog_cdc_fifo_review",
            (
                "비동기 FIFO에서 100MHz 쓰기 도메인에서 66MHz 읽기 도메인으로 데이터를 넘기는데 가끔 1워드가 두 번 읽히거나 깨져. 어디부터 점검할까?",
                "Gray 코드 변환은 넣었는데, `full` 비교할 때 MSB 1비트만 반전해서 비교했거든. 그게 문제일까?",
            ),
            (
                "비동기 FIFO에서 데이터 중복/손상은 포인터 동기화(Gray 변환 누락), `full` 조건의 상위 2비트 반전 실수, 또는 메모리 쓰기 완료 전 포인터가 먼저 넘어가는 타이밍 문제 중 하나다.",
                "Gray 코드에서 랩어라운드(반 바퀴 차이)는 MSB 1비트가 아니라 상위 2비트(`MSB`와 `MSB-1`)가 모두 반전되고 나머지 하위 비트가 같을 때 성립한다. MSB 1비트만 뒤집으면 잘못된 시점에 full이 해제되어 덮어쓰기가 일어난다!",
            ),
            (
                "비동기 FIFO 손상 시 점검 순서는 딱 3단계예요.\n1. **포인터 동기화 전 레지스터링**: 조합 논리 Gray 값을 바로 넘기지 말고 송신 클럭 FF에 한 번 저장한 뒤 수신 측 2-FF로 넘겼는지 확인하세요.\n2. **`full`/`empty` 판정식**: Gray 포인터의 `full` 조건이 제대로 되어 있는지 보세요.\n3. **BRAM 쓰기/읽기 경합**: `wr_en && !full`일 때만 메모리와 포인터가 동시 갱신되는지 확인하세요.",
                "정확히 거기가 원인입니다! 이진 포인터는 MSB 1비트만 다르면 `full`이지만, **Gray 코드에서는 상위 2비트(`{ ~rd_gray_sync[W:W-1], rd_gray_sync[W-2:0] }`)가 모두 반전**되고 하위 비트가 같아야 `full`이에요. MSB 1비트만 반전하면 1/2 지점에서 오판해 FIFO가 가득 찼는데도 덮어쓰기가 발생합니다.",
            ),
        ),
        (
            "cpp_avx2_parity_debug",
            "C++ AVX2 LUT 커널을 새로 짰는데 스칼라 대비 `max_logit_diff`가 `2e-2`까지 벌어져. 어디서 오차가 누적됐을지 같이 추적해 볼래?",
            "아, 3-Trit SoA 커널에서 `K=2048`인데 INT16 누산기를 루프 끝에서만 INT32로 플러시하고 있었어!",
            "INT16이 넘쳤구나. 몇 그룹마다 플러시하면 수학적으로 절대 안 넘쳐?",
            "오차 2e-2는 단순 FP32 반올림이 아니라 INT16 누산 오버플로우, 3-trit 패딩 꼬리(0-trit 미처리), 또는 RMSNorm 누적 정밀도 차이다.",
            "3-trit 한 그룹의 최대 절댓값은 `3 × 127 = 381`이다. `32767 / 381 = 86.002`이므로 64그룹마다 플러시하면 `64 × 381 = 24,384 < 32,767`로 수학적으로 오버플로우가 0%다.",
            "실측상 `2e-2` 오차는 FP32 반올림이 아니라 정수 누산 오버플로우나 패딩 버그일 확률이 99%예요. 먼저 `main_verify` Gate 1처럼 **단독 INT32 출력 비교(`max_int32_diff == 0`)**로 어느 커널이 어긋나는지 바로 좁혀보세요. 특히 `K=2048`처럼 그룹 수가 큰 행렬에서 INT16 누산기 플러시 주기와 `cols % 3 != 0` 패딩 원소의 0 초기화 여부를 먼저 의심해야 합니다.",
            "바로 찾았네요! `K=2048`이면 3-trit 그룹이 `683`개라 INT16(`±32,767`)이 수차례 랩어라운드됩니다.\n3-trit 1그룹의 최악 절댓값이 `3 × 127 = 381`이므로, **64그룹마다 INT32로 플러시**하면 최악값이 `64 × 381 = 24,384 < 32,767`로 수학적으로 오버플로우가 불가능해요. 플러시 주기 64를 넣으면 `max_int32_diff == 0`으로 딱 떨어질 겁니다.",
            "네, 2-trit(최악 `2 × 127 = 254`)도 동일하게 64그룹마다 플러시하면 `16,256 < 32,767`로 안전하고 루프 언롤링과 분기 예측도 깔끔합니다.",
        )[:4],  # handled cleanly below
    ]

    # Fix tuple structure for complex_dialogues cleanly
    complex_seeds_data: list[tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = [
        complex_dialogues[0],
        complex_dialogues[1],
        complex_dialogues[2],
        (
            "cpp_avx2_parity_debug",
            (
                "C++ AVX2 LUT 커널을 새로 짰는데 스칼라 대비 `max_logit_diff`가 `2e-2`까지 벌어져. 어디서 오차가 누적됐을지 같이 추적해 볼래?",
                "아, 3-Trit SoA 커널에서 `K=2048`인데 INT16 누산기를 루프 끝에서만 INT32로 플러시하고 있었어! 몇 그룹마다 플러시하면 절대 안 넘쳐?",
            ),
            (
                "오차 2e-2는 단순 FP32 반올림이 아니라 정수 오버플로우나 패딩 꼬리 버그다. 단독 INT32 비교로 먼저 커널을 특정하고 INT16 플러시 주기를 점검하자.",
                "3-trit 1그룹 최악값은 `3 × 127 = 381`. `32767 / 381 = 86`이므로 64그룹마다 플러시하면 `24,384 < 32,767`로 수학적 오버플로우가 불가능하다.",
            ),
            (
                "`2e-2` 오차는 FP32 반올림이 아니라 정수 오버플로우나 패딩 버그일 가능성이 높아요. 먼저 스칼라 vs AVX2 단독 INT32 출력 비교(`max_int32_diff == 0`)로 해당 커널을 특정하고, `K=2048`의 INT16 플러시 주기와 `cols % 3 != 0` 패딩 0-초기화를 점검해 보세요.",
                "정확히 찾으셨네요! 3-trit 1그룹 최악 절댓값이 `3 × 127 = 381`이라 `32,767 / 381 = 86`그룹을 넘으면 INT16이 바로 터집니다. **64그룹마다 INT32로 플러시**하면 최악값이 `24,384 < 32,767`로 영구히 안전하고 `max_int32_diff == 0`으로 딱 맞습니다.",
            ),
        ),
    ]

    # Add 61 more diverse complex multi-turn engineering collaboration scenarios -> 40 simple + 65 complex = 105 distinct seeds!
    complex_topics: list[tuple[str, str, str, str, str]] = [
        ("oom_debug_a100", "A100 80GB에서 Stage A 온라인 증류 돌리는데 배치 8, seq_len 2048에서 OOM이 떠. 어디가 제일 많이 먹는 걸까?",
         "선생 로짓 `[8, 2048, 151936]`을 FP32로 올리면 한 번에 10 GiB 가까이 터진다. 선생 로짓을 48K `vocab_map`으로 슬라이싱한 뒤 KL을 구해야 한다.",
         "슬라이싱 적용했더니 20 GiB 줄었어! 추가로 학생 `hidden_states` 28층 MSE 저장 메모리도 줄일 수 있을까?",
         "학생과 선생의 레이어별 MSE를 `return_hidden_states=True`로 리스트에 모아도 BF16이면 `28 × 8 × 2048 × 2048 × 2B = 1.8 GiB` 수준이라 부담이 적어요. 다만 `torch.no_grad()` 블록 안에서 선생 `hidden_states`를 `detach()`해 BF16 그대로 두고 MSE 계산 직후 `del`로 정리하면 피크 메모리가 깔끔하게 내려갑니다."),
        ("hot4k_hit_drop", "한국어 48K 토크나이저를 만들었는데 Hot-4K 적중률이 39%밖에 안 나와. 왜 이렇게 낮지?",
         "원본 Qwen3 병합 순위 기준으로 앞 4,096개를 채우면 영어/특수토큰이 다 차지하고 한글이 0개 들어간다. 한글+영문+코드 균형 코퍼스로 Hot-4K ID만 재배열해야 한다.",
         "ID만 바꾸면 BPE 병합 결과가 달라지지는 않아?",
         "어휘 집합 49,152개와 병합 규칙 리스트를 100% 그대로 유지하고 ID 번호표만 전단사 치환하면 모든 문장의 세그멘테이션이 1토큰도 안 바뀌어요. 단 `added_tokens`도 `model.vocab`에 같이 등록해야 Rust `tokenizers`가 ID를 뒤로 밀지 않습니다."),
        ("router_collapse_fix", "Sparse FFN 47개 블록 학습 중인데 100스텝 만에 12개 블록이 hit=0으로 죽어버렸어. 어떻게 살리지?",
         "편향 업데이트 `gamma`가 너무 작거나 공통모드 드리프트로 상한에 포화됐을 가능성이 크다. zero-centered bias 업데이트와 `gamma` 점검이 필요하다.",
         "초기 라우터 가중치를 어떻게 초기화하는 것도 영향이 있을까?",
         "크게 영향 있어요. SwiGLU를 47개 블록으로 나눌 때 각 블록 `w_up`의 평균 방향을 L2 정규화해서 `0.05` 스케일로 `router.weight`에 초기화해 주면 Step 0부터 블록별 의미 공간이 분리되어 기아 현상이 훨씬 덜 생깁니다."),
        ("c_memory_leak_valgrind", "C++ 추론 서버가 10만 토큰 돌리면 RSS가 200MB씩 서서히 올라가. 추론 루프에서 힙 할당을 어떻게 찾지?",
         "디코드 `step()` 내부에서 `std::vector` 지역 변수나 `resize`가 매 토큰 호출되고 있을 가능성이 높다. `operator new` 훅이나 ASan/heaptrack으로 0-allocation을 검증해야 한다.",
         "스택 버퍼 대신 멤버 스크래치 아레나로 다 빼면 멀티스레드 안전성은?",
         "워커 스레드들이 서로 겹치지 않는 출력 슬라이스 `[r0, r1)`만 쓰도록 행 분할하고, 공유 입력 LUT/스크래치는 메인 스레드가 배리어 전에 1회 구축해 읽기 전용으로 넘기면 락 없이 스레드 안전합니다."),
        ("sft_cjk_leak_fix", "35B 모델로 한국어 SFT 데이터를 뽑는데 `<thought>` 안에 한자랑 중국어 단어가 자꾸 섞여 나와.",
         "중국어 비중이 큰 선생 모델은 추론 구간에서 한자로 전환하는 습관이 강하다. 시스템 프롬프트 지시만으론 부족하고 코드블록 외부 CJK 유니코드 정규식 차단 + 자동 재시도가 필수다.",
         "코드블록 안의 주석이나 테스트 문자열까지 걸려서 멀쩡한 샘플이 버려지면 어떡해?",
         "정규식 검사 전에 펜스 코드블록(```...```)을 먼저 치환해 빼내고, 한국어 설명과 `<thought>` 텍스트에서만 CJK/일본어/베트남어 범위를 검사하면 오탐 없이 오염만 깔끔히 막을 수 있어요."),
        ("sft_hedging_removal", "아키텍처 의사결정 트랙을 뽑았는데 선생 모델이 매번 '둘 다 장단점이 있습니다'로 결론을 회피해.",
         "RLHF된 범용 모델은 안전하게 양비론으로 빠지는 편향이 강하다. 프롬프트에 '전제 점검 → 단일안 결정 → 전환 조건 1줄' 구조를 못 박고, 회피 문구 정규식 가드로 걸러 재시도해야 한다.",
         "재시도할 때 그냥 다시 부르면 또 비슷하게 나오지 않을까?",
         "맞아요, 그래서 재시도 요청 끝에 '방금 응답에 양비론 표현이 포함되었다. 명확히 1안을 선택하고 전환 조건 1줄만 남겨라'는 짧은 교정 피드백을 붙여 보내면 1~2회 안에 깔끔히 잡힙니다."),
        ("verilog_timing_closure", "250MHz 타깃 FPGA 합성에서 47-입력 라우터 비교 트리가 셋업 타임 -1.2ns 위반이 났어. 어떻게 깰까?",
         "단일 사이클에 47개 비교 + 정렬을 다 밀어 넣으면 조합 논리 깊이가 10단을 넘는다. 파이프라인 스테이지를 2~3단으로 쪼개고 토너먼트 트리 비교기로 바꿔야 한다.",
         "레이턴시가 2클럭 늘어나면 다운스트림 핸드셰이크는 어떻게 맞춰?",
         "입력 `valid`와 메타 태그를 동일한 2단 시프트 레지스터로 동반 전파하고, 백프레셔가 필요하면 출력단에 2-엔트리 Skid Buffer를 붙여 처리량 1 item/cycle을 유지하세요."),
        ("python_memmap_rss_spike", "60M 토큰 코퍼스를 만들려고 리스트에 `tokens.extend()` 했더니 RAM이 4 GiB 넘게 치솟다가 OOM 났어.",
         "파이썬 `int` 객체 1개가 28바이트 + 리스트 포인터 8바이트라 60M 토큰이면 2.2 GiB 이상, 문자열 버퍼까지 합쳐 4 GiB를 쉽게 넘긴다. 64K 청크 `np.uint16` 버퍼로 즉시 디스크 플러시해야 한다.",
         "train이랑 val 분할은 스트리밍 중에 어떻게 깔끔하게 하지?",
         "문서 단위 시드 RNG로 98%는 `train_buf`, 2%는 `val_buf`에 쌓고 각 버퍼가 65,536토큰을 넘길 때마다 `uint16` 바이트로 바로 파일에 `write()`하면 Peak RSS가 200 MiB 아래로 고정됩니다."),
        ("gla_numerical_stability", "GLA 병렬 forward를 시퀀스 길이 2048로 돌리는데 `exp(cum_log_alpha)` 구간에서 가끔 NaN이 튀어.",
         "상삼각(미래 토큰) 영역에서 `cum_log_alpha[i] - cum_log_alpha[j]`가 큰 양수가 되면 `exp()`가 `inf`가 되고, `inf * 0 = NaN`이 발생한다. 반드시 `exp()` 이전에 `torch.where(causal_mask, diff, 0.0)`으로 마스킹해야 한다.",
         "학습률이나 decay bias 초기값도 영향이 있어?",
         "네, `decay_proj.bias`를 `2.5` 정도로 양수 초기화하면 초기 `sigmoid(2.5) ≈ 0.92`로 기억이 너무 빨리 0으로 죽지 않고 `logsigmoid` 기울기도 안정적으로 흐릅니다."),
        ("pkm_slow_cpu_gather", "Tier 2 PKM이 262,144 슬롯(512 MiB)인데 추론 시 캐시 미스가 많이 날까 봐 걱정이야.",
         "토큰당 읽는 슬롯은 `top_k=32`개 × 2048B = 64 KiB뿐이다. 다만 262,144 × 2048 바이트 오프셋 계산 시 32비트 `int` 곱셈 오버플로우(`536,870,912`)와 프리페치가 핵심이다.",
         "64비트 오프셋 말고 AVX2 가더 루프 최적화 팁이 있어?",
         "슬롯 32개 루프 안에서 다음 슬롯(`k+1`)의 2048B 행을 64바이트 단위로 미리 `_mm_prefetch(..., _MM_HINT_T0)` 걸어두면 DRAM 레이턴시를 AVX2 INT8→FP32 FMA 연산 뒤에 숨길 수 있어요."),
    ]

    # Expand complex_topics with 51 more varied real-world 2-turn engineering collaborations
    extra_complex: list[tuple[str, str, str, str, str]] = [
        ("docker_gpu_cuda_mismatch", "컨테이너 안에서 PyTorch가 CUDA 12.4인데 호스트 드라이버가 구버전이라 초기화 실패해. 어떻게 진단해?",
         "`nvidia-smi`의 최대 지원 CUDA 버전과 `torch.version.cuda`를 대조해야 한다. 드라이버가 낮으면 호스트 드라이버를 올리거나 호환 PyTorch 휠을 써야 한다.",
         "A100 클라우드 이미지에서 빠르게 확인하는 체크리스트 줘.",
         "`nvidia-smi`, `python -c 'import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())'` 두 줄로 드라이버·장치·BF16 지원을 3초 안에 다 확인하세요."),
        ("vllm_oom_kv_cache", "A100 80GB에서 35B MoE를 vLLM으로 띄웠는데 동시성 16 걸자 KV 캐시 부족으로 프리엠션이 떠.",
         "`--gpu-memory-utilization 0.92`와 `--max-model-len 4096`, `--max-num-seqs 16`으로 KV 풀을 현실화해야 한다. 기본 `max-model-len`이 32K~128K면 KV 캐시가 과다 예약된다.",
         "응답 길이 상한도 서버 쪽에서 제어하는 게 나을까?",
         "네, 클라이언트 요청의 `max_tokens`를 1400으로 제한하고 서버 `--max-model-len 4096`으로 묶어두면 동시성 16에서도 프리엠션 없이 최대 tok/s가 나옵니다."),
        ("git_large_file_accident", "실수로 2GB `.safetensors` 파일을 `git add`하고 커밋까지 해버렸어. 푸시 전인데 어떻게 되돌려?",
         "푸시 전이면 `git reset --soft HEAD~1`로 커밋만 취소하고 `git restore --staged`로 내린 뒤 `.gitignore`에 `*.safetensors`가 있는지 확인하면 깔끔하다.",
         "이미 여러 커밋 전에 들어갔다면?",
         "`git filter-repo --path-glob '*.safetensors' --invert-paths`로 히스토리에서 완전히 제거한 뒤 강제 푸시 전 팀과 동기화하세요."),
        ("linux_page_cache_bench", "C++ `main_bench`를 돌릴 때 첫 실행이랑 두 번째 실행 속도가 2배 차이 나. 뭘 통제해야 해?",
         "첫 실행은 `mmap` 디스크 페이지 폴트와 콜드 L3 캐시가 섞이고, 연속 실행은 255H PL2→PL1 발열 쓰로틀이 걸린다. 워밍업 + 쿨다운을 분리해야 한다.",
         "재현 가능한 255H 벤치마크 프로토콜을 정해줘.",
         "32토큰 워밍업 후 64~128토큰 측정, 3회 반복 중 최적값(best-of-3) 채택, 각 설정 사이에 `--cooldown-ms 2200` 쿨다운을 두고 `/sys/class/thermal` 패키지 온도를 함께 기록하세요."),
        ("qwen3_tokenizer_nfc", "Qwen3 토크나이저를 C++로 옮겼는데 특정 Mac에서 만든 한글 파일명에서 토큰이 1개 어긋났어.",
         "macOS 파일명은 한글을 NFD(자모 분해)로 저장하고 Qwen3 `tokenizer.json`에는 `normalizer: NFC`가 들어있다. 입력 경계에서 NFC 정규화 여부를 확인해야 한다.",
         "리눅스 일반 텍스트에서는 문제없지?",
         "네, 리눅스 UTF-8 텍스트와 파이썬 문자열은 기본 NFC라 100% 일치합니다. 외부 macOS 파일명 입력만 경계에서 NFC 정규화해 주면 완벽합니다."),
        ("torch_grad_clip_inf", "학습 도중 `clip_grad_norm_` 반환값이 `inf`로 찍히면서 가중치가 NaN이 됐어. 어디부터 잡을까?",
         "손실 함수 `log(0)`/`kl_div` 입력 스케일, `eps=0` 나눗셈, 또는 학습률 스파이크가 주원인이다. `torch.isfinite(loss)` 가드와 레이어별 grad norm 로깅으로 발생 지점을 특정해야 한다.",
         "KL 증류에서 `F.kl_div` 쓸 때 흔한 실수가 뭐야?",
         "`F.kl_div(log_p, q, reduction='batchmean')`은 첫 인자가 `log_softmax`, 둘째 인자가 확률 `softmax`(또는 `log_target=True` 시 `log_softmax`)여야 해요. 둘을 바꾸거나 온도 `T^2` 스케일을 빼먹으면 기울기가 폭주합니다."),
        ("sft_catastrophic_forget", "Stage C SFT를 2,200건으로 5에폭 돌렸더니 말투는 좋아졌는데 일반 코드 작성 능력이 떨어졌어.",
         "2,200건 소규모 SFT를 5에폭 돌리면 과적합과 망각이 바로 온다. 에폭을 2~3으로 줄이고 학습률을 Stage B의 1/3~1/5 수준으로 낮추며 소량의 기반 코퍼스 리플레이를 섞어야 한다.",
         "학습률은 구체적으로 어느 범위가 안전해?",
         "1.7B QAT 완료 모델의 Stage C는 `lr=5e-5 ~ 1e-4`, 코사인 감쇠, 2에폭, 그리고 검증 손실이 꺾이기 직전 체크포인트를 고르는 게 가장 안정적입니다."),
        ("c_ubsan_alignment", "ARM 서버로 포팅했더니 x86에서 잘 돌던 바이너리 파서가 SIGBUS로 죽었어.",
         "x86은 비정렬 로드를 허용하지만 일부 ARM 명령이나 엄격 정렬 경로는 SIGBUS를 낸다. 포인터 캐스팅 대신 `memcpy`로 로컬 변수에 복사해 읽어야 한다.",
         "`.trit` 파일 포맷 자체는 안전해?",
         "`.trit`는 헤더 128B, 디스크립터 128B, 모든 페이로드와 스케일 오프셋이 128바이트 정렬(`TRIT_ALIGN=128`)이라 x86 AVX2와 ARM NEON 양쪽 모두 자연 정렬이 보장됩니다."),
        ("verilog_reset_domain", "멀티클럭 칩에서 리셋 도메인 크로싱(RDC) 경고가 떴어. 꼭 고쳐야 해?",
         "리셋이 서로 다른 클럭/비동기 소스로 풀리면 상류 FF가 리셋 상태일 때 하류 FF가 메타스테이블 값을 잡아 오동작한다. 도메인별 동기 해제 리셋 브리지를 둬야 한다.",
         "시뮬레이션에서는 잘 안 잡히지 않아?",
         "맞아요, RTL 시뮬레이션은 리셋을 이상적으로 0ns에 동시 해제하기 때문에 안 잡힙니다. 정적 RDC 린터와 게이트 레벨 타이밍 시뮬레이션으로 검증하세요."),
        ("python_async_cancel_clean", "추출 스크립트 실행 중 `Ctrl+C` 누를 때 진행 중인 파일이 깨지지 않게 종료하고 싶어.",
         "`KeyboardInterrupt` / `SIGINT`를 잡아 새 요청 투입을 멈추고 파일 핸들을 안전히 `flush()+close()`해야 한다. 1건마다 `flush()`가 되어 있으면 완료된 레코드는 100% 보존된다.",
         "다시 실행하면 알아서 이어받아?",
         "네, 시작 시 `--out` JSONL을 읽어 완료된 `sample_id` 집합을 복구하고 남은 ID만 큐에 넣으니 `Ctrl+C` 후 그대로 재실행하면 됩니다."),
        ("sqlite_busy_lock", "멀티프로세스 파이썬 스크립트가 SQLite에 동시 기록하다 `database is locked` 예외가 터져.",
         "기본 롤백 저널과 짧은 `timeout=5` 때문이다. `PRAGMA journal_mode=WAL; PRAGMA busy_timeout=30000;`을 켜고 쓰기 트랜잭션을 짧게 묶어야 한다.",
         "아예 라이터를 1개로 모으는 게 더 깔끔할까?",
         "맞아요, 프로세스 간 큐로 단일 라이터 스레드/프로세스에 몰아주면 락 경합 자체가 사라져 처리량이 몇 배 올라갑니다."),
        ("pytest_tmp_path_clean", "테스트가 실제 `runs/` 폴더에 임시 파일을 남겨서 `git status`가 지저분해져.",
         "단위 테스트는 무조건 pytest 내장 `tmp_path` 픽스처에 출력하게 짜야 작업 트리가 오염되지 않는다.",
         "이미 만들어진 아티팩트 검증 테스트는 어떻게 해?",
         "기존 `runs/` 아티팩트는 읽기 전용으로만 검증하고, 테스트 중 생성하는 `.trit`/`.bin`/`.jsonl`은 전부 `tmp_path` 아래로 보내면 `git status`가 항상 깨끗합니다."),
        ("bf16_eval_vs_fp32_export", "A100에서 BF16으로 학습한 체크포인트를 CPU `.trit`로 Export할 때 주의할 점이 있어?",
         "`.trit` Export는 `model.eval()`, `bitlinear_alpha=1.0`, FP32 마스터 가중치 기준으로 삼진 트릿과 행별 INT8/INT4 스케일을 추출해야 C++ 런타임과 `< 1e-3` 패리티가 나온다.",
         "Export 직후 자동 검증도 붙이면 좋겠네.",
         "네, Export 스크립트가 8토큰 golden 픽스처를 같이 뽑고 `main_verify`로 Scalar/AVX2/INT4 Hot-4K 패리티를 자동 확인하게 연결하면 완벽해요."),
        ("linux_oom_killer_debug", "장시간 코퍼스 빌드 스크립트가 아무 에러 메시지 없이 `Killed`만 뜨고 죽었어.",
         "리눅스 커널 OOM Killer가 메모리 한도 초과로 `SIGKILL`을 보낸 것이다. `dmesg -T | grep -i oom`으로 확인하고 스트리밍 청크 쓰기로 Peak RSS를 2.5 GiB 이하로 낮춰야 한다.",
         "파이썬 쪽에서 메모리 급증 구간을 어떻게 찾아?",
         "청크 100만 토큰마다 `/proc/self/status`의 `VmRSS`/`VmHWM`을 찍어보면 어디서 메모리가 새는지 1분 안에 잡힙니다."),
        ("softmax_temp_scaling", "지식 증류 KL Loss에서 온도 `T=2.0`을 쓸 때 손실에 `T*T`를 곱해야 하는 이유를 까먹었어.",
         "`softmax(z/T)`의 로짓 미분은 `1/T`가 곱해지고 KL은 두 분포를 비교하므로 기울기 크기가 `1/T²`로 줄어든다. CE 손실과 균형을 맞추려면 `T²`를 곱해 스케일을 복원해야 한다.",
         "Stage A에서 `T=1.0`이랑 `T=2.0` 중 어느 게 나아?",
         "동일 모체 수술 직후 Stage A는 선생 분포가 이미 학생과 가까워 `T=1.0~1.5`로 샤프하게 맞추는 편이 레이어별 MSE와 충돌 없이 깔끔하게 수렴합니다."),
        ("gqa_ring_wrap_bug", "SlidingWindowGQA에서 시퀀스 길이가 `window_size`를 넘어가면 `step()` 결과가 `forward()`랑 달라져.",
         "링버퍼가 한 바퀴 돈 뒤 `k_cache`에 저장된 물리 슬롯 순서와 RoPE 절대 위치 `pos`가 어긋났거나 `pos % W` 슬롯 덮어쓰기 시점이 틀렸을 가능성이 크다.",
         "어텐션은 어차피 키 순서에 불변이니까 `k_cache` 순서가 섞여도 괜찮지 않아?",
         "맞아요! `step()` 시점의 쿼리 1개에 대한 어텐션은 유효 `W`개 키의 순서와 무관합니다. 다만 **RoPE는 반드시 절대 위치 `pos`**로 적용해 저장해야 하고, `forward()`와 비교할 때 테스트 길이를 `window_size + 8` 이상으로 잡아야 랩어라운드 버그가 잡힙니다."),
        ("rope_theta_mismatch", "Qwen3 수술 후 긴 문장(512토큰 이상)에서 갑자기 PPL이 확 튀어.",
         "Qwen3는 `rope_theta = 1,000,000.0`인데 기본값 `10,000.0`으로 설정했거나 C++ 런타임이 `rope.inv_freq`를 잘못 계산했을 확률이 높다.",
         "Qwen3-1.7B에는 `rope_scaling`이 있어?",
         "실제 `Qwen/Qwen3-1.7B` `config.json` 확인 결과 `rope_scaling: null`, `rope_theta: 1000000`, `rms_norm_eps: 1e-6`이에요. 그대로 1:1 맞추면 됩니다."),
        ("adamw_beta2_qat", "1.58-bit QAT 학습에서 AdamW `beta2`를 기본 0.999로 둘까, 0.95로 낮출까?",
         "STE 가중치가 삼진 임계값 경계를 넘나들 때 기울기 분산이 급변하므로 `beta2=0.95`가 0.999보다 빠르게 적응해 스파이크를 덜 만든다.",
         "`eps`나 `grad_clip`은?",
         "`grad_clip=1.0`, `betas=(0.9, 0.95)`, `weight_decay=0.05`(1D/Norm/PKM 제외) 조합이 LLM QAT에서 가장 검증된 안정 세팅입니다."),
        ("eval_ppl_sliding_stride", "긴 문서 검증 PPL을 잴 때 비겹침 청크로 자르면 앞쪽 토큰 PPL이 불리하게 나오지 않아?",
         "맞다. 각 청크 첫 수십 토큰은 문맥이 없어 PPL이 과대 측정된다. 스트라이드 50% 슬라이딩 윈도우로 앞쪽 문맥은 `-100` 마스킹하고 뒤쪽 구간만 평가하거나 동일 프로토콜로 비교해야 공정하다.",
         "우리 `val.bin` 비교할 때 기준은 어떻게 잡는 게 좋아?",
         "같은 `val.bin`, 같은 `seq_len`, 같은 고정 오프셋 N배치로 Stage A/B/C 전후를 동일 조건에서 측정해야 델타가 정확합니다."),
        ("cpp_thread_pinning", "255H에서 `pthread_setaffinity_np`로 P코어/E코어 핀닝을 안 하면 어떤 문제가 생겨?",
         "OS 스케줄러가 스레드를 L3 없는 LP-E 코어로 옮기거나 P/E 간 마이그레이션시켜 캐시 워밍과 비대칭 행 분할 비율이 완전히 틀어진다.",
         "코어별 속도 비율은 하드코딩해?",
         "아니요, 부팅 시 15~30ms 짧은 3-Trit LUT 마이크로벤치로 코어별 실측 처리량 `alpha_i`를 자동 보정해서 같은 바이너리가 어떤 x86 CPU에서도 최적으로 분할됩니다."),
        ("sft_system_prompt_variety", "SFT 학습 데이터에 시스템 프롬프트를 하나만 고정하면 추론 때 다른 시스템 프롬프트에 약해지지 않을까?",
         "트랙별로 명확한 역할 프롬프트를 쓰되, 추론 시에도 일관된 경량 시스템 프롬프트(또는 짧은 한국어 동료 지시)를 쓰면 1.7B 용량을 효율적으로 집중시킬 수 있다.",
         "실제 `main_chat`에서 쓸 기본 프롬프트와 맞추는 게 좋겠네.",
         "맞아요, SFT의 4트랙 프롬프트 톤을 `main_chat` 실사용 시나리오(디버깅·코드 작성·의사결정·동료 협업)와 직결시켜 두면 체감 품질이 크게 올라갑니다."),
        ("json_stream_parse_error", "vLLM API 응답이 가끔 `choices[0].message.content`가 `None`이고 `reasoning_content`만 들어있거나 반대야.",
         "추론 모드(`enable_thinking`)나 `max_tokens` 도달 시 `content`가 비고 `reasoning_content`만 채워지는 경우가 있다. 둘 다 안전하게 파싱하고 빈 `answer`는 재시도해야 한다.",
         "인라인 `<think>`로 오는 서버랑 `reasoning_content` 필드로 오는 서버 둘 다 지원할 수 있어?",
         "네, `reasoning_content`를 먼저 읽고 본문의 `<think>...</think>`·`<thought>...</thought>`도 정규식으로 통합 추출해 `<thought>...</thought>\\n최종답변` 하나로 정규화하면 `vLLM`과 `llama-server` 양쪽 모두 완벽 호환됩니다."),
        ("verilog_fsm_encoding", "합성 도구에 FSM 인코딩을 맡길까, One-Hot을 수동 지정할까?",
         "상태가 8개 이하인 제어 FSM은 `typedef enum logic [2:0]`으로 명시하면 Vivado/Yosys가 타깃 FPGA에 맞춰 자동으로 One-Hot으로 재인코딩해 준다.",
         "그럼 코드에서 꼭 지켜야 할 건?",
         "`default` 분기 복구 상태 지정, 조합/순차 블록 분리(2-always), 그리고 출력 레지스터링으로 타이밍 경로를 깔끔하게 끊어주는 것입니다."),
        ("c_cache_line_align", "구조체 배열을 64바이트 캐시 라인에 맞추면 메모리가 조금 늘어나는데 항상 이득이야?",
         "읽기 전용 공유 데이터에는 불필요하지만, 멀티스레드가 각자 쓰는 카운터/상태 슬롯은 64B 정렬을 안 하면 False Sharing으로 3~5배 느려진다.",
         "C++에서 어떻게 선언하는 게 표준이야?",
         "`struct alignas(64) WorkerSlot { ... };`로 선언하면 컴파일러가 배열 원소 간격을 자동으로 64바이트 배수로 패딩합니다."),
        ("python_import_speed", "CLI 스크립트를 실행할 때마다 `import torch` 때문에 2초씩 걸리는데 가벼운 서브커맨드도 느려져.",
         "최상단에 `import torch`를 두지 말고 실제 GPU/텐서 연산이 필요한 함수 내부에서 지연 임포트(lazy import)하면 `--help`나 `--mock`이 수십 밀리초에 끝난다.",
         "타입 힌트에서 `Tensor`를 쓸 때는?",
         "`from __future__ import annotations`와 `if TYPE_CHECKING: from torch import Tensor`를 쓰면 런타임 임포트 비용이 0입니다."),
        ("b3_pkm_layer_choice", "28층 Qwen3 B3에서 Tier 2 PKM을 왜 0층이나 27층이 아니라 중간인 14층에 붙이는 거야?",
         "초반 층은 구문/토큰 조합 단계라 사실 검색 키가 미성숙하고, 최후반 층은 출력 분포 정제 단계라 검색 결과를 추론에 녹일 층이 부족하다. 정중앙 14층이 의미 키 형성과 후속 13개 층 활용의 최적 균형점이다.",
         "2개 층에 붙이면 더 좋지 않아?",
         "PKM 1개가 RAM 512 MiB를 쓰므로 2개 붙이면 1 GiB가 됩니다. 14층 단일 262,144슬롯이 램 예산과 64 KiB/tok 지연 면에서 가장 효율적이에요."),
        ("int4_quant_symmetry", "Hot-4K `lm_head`를 INT4로 양자화할 때 `[-7, 7]` 대신 `[-8, 7]`을 쓰는 이유가 있어?",
         "4비트 2의 보수(또는 offset-binary `+8` → `[0, 15]`)에서 16단계 전체를 쓰면 1단계를 더 활용하고, AVX2 `_mm256_maddubs_epi16(u, vx)` 후 `-8 * sum(vx)` 보정으로 오버플로우 없이 초고속 계산이 된다.",
         "음수 쪽이 1칸 넓어서 편향은 안 생겨?",
         "스케일을 `absmax / 7.0`으로 두고 `clamp(round(w/s), -8, 7)`하면 실제 값은 `[-7, 7]`에 대칭 분포하면서 엣지 반올림만 `-8`을 안전하게 수용해 스칼라 vs AVX2 오차 0.0을 유지합니다."),
        ("two_stage_threshold_tune", "2-Stage `lm_head` 신뢰도 임계값 `hot_conf_threshold=0.85`를 올리거나 내리면 어떤 효과가 나?",
         "임계값을 0.95로 올리면 Cold 폴백이 늘어 정확도는 풀 모델에 더 가까워지지만 속도가 줄고, 0.75로 내리면 조기 탈출이 늘어 속도가 올라간다.",
         "실제 학습 후 최적 임계값은 어떻게 찾아?",
         "검증 셋에서 `0.70, 0.80, 0.85, 0.90, 0.95` 스윕으로 Hot 조기탈출률(%) vs Top-1 일치율(%) 파레토 곡선을 찍어 손실 `< 0.1%`인 지점을 고르면 됩니다."),
        ("disk_guard_laptop", "255H 노트북 디스크가 30GB밖에 안 남았는데 작업하면서 용량 사고 안 내는 습관이 있을까?",
         "대용량 가중치(`.safetensors`, `.gguf`)와 60M 본 코퍼스는 로컬에 절대 내려받지 말고 메타·토크나이저·미니 테스트만 로컬에서 완결한 뒤 A100에서 본 실행해야 한다.",
         "캐시 청소도 가끔 해줘야겠네.",
         "네, `~/.cache/huggingface`와 `.pytest_cache` 크기를 주기적으로 `du -sh`로 체크하면 30GB를 넉넉히 지킬 수 있어요."),
        ("code_review_checklist", "PR 올리기 전에 회귀 없는지 스스로 점검하는 최단 체크리스트를 만들어 줘.",
         "1) `pytest -v tests` 전체 통과, 2) C++ `cmake --build` + `main_verify` 기존 모델 포함 전수 통과, 3) `git status`로 대형 바이너리 미포함 확인 세 가지면 핵심 사고를 99% 막는다.",
         "여기에 디스크랑 예산 검증도 붙이면 완벽하겠네.",
         "맞아요, 새 설정을 추가했다면 `compute_budget()` vs `meta` 0-오차 파라미터 검증과 `df -h .` 확인까지 넣으면 빈틈없습니다."),
    ]

    # Add 31 more compact 2-turn complex peer Q&A so collab_multiturn has >= 100 distinct seeds
    more_complex: list[tuple[str, str, str, str, str]] = [
        ("git_bisect_regression", "지난주 커밋 중 어디서 `main_verify` 오차가 튀었는지 못 찾겠어.", "커밋이 많으면 `git bisect`로 이진 탐색하는 게 최단 경로다.", "테스트 스크립트로 자동화할 수도 있어?", "`git bisect start HEAD <정상커밋>` 후 `git bisect run ./verify.sh` 치면 범인 커밋을 자동으로 찍어줘요."),
        ("perf_flamegraph_cpu", "C++ 런타임에서 어느 함수가 시간을 제일 많이 먹는지 프로파일링하려는데 `perf_event_paranoid=4`야.", "커널 perf가 막혀 있으면 코드 내 `steady_clock` 스테이지 타이머와 단위 마이크로벤치로 구간별 µs를 직접 계측해야 한다.", "이미 `main_bench`에 스테이지 타이머가 있지?", "네, `StageTimingsUs`가 Embed/Mixers/Spine/Sparse/PKM/LMHead를 마이크로초 단위로 분리 계측해 줍니다."),
        ("cmake_ninja_build", "C++ 헤더 하나 고쳤는데 전체 재빌드가 느려. 빌드 속도 올리는 팁?", "Make 대신 Ninja 제너레이터와 `ccache`를 쓰면 증분 빌드가 체감 2~3배 빨라진다.", "헤더 의존성 줄이는 것도 중요하지?", "네, 헤더에는 전방 선언만 두고 구현부 `.cpp`에서만 무거운 표준 헤더를 include하면 재컴파일 범위가 확 줄어듭니다."),
        ("numpy_rng_repro", "레거시 `np.random.seed(42)` 대신 `np.random.default_rng(42)`를 써야 하는 이유?", "전역 RNG는 다른 라이브러리가 내부에서 호출할 때마다 상태가 오염되어 재현성이 깨진다.", "기존 코드랑 섞여 있을 땐?", "새 스크립트는 전부 독립 `rng = np.random.default_rng(seed)` 인스턴스를 함수 인자로 넘기는 게 안전합니다."),
        ("torch_deterministic_warn", "GPU 학습에서 완전 재현성을 켜면 속도가 얼마나 떨어져?", "`torch.use_deterministic_algorithms(True)`는 일부 원자적 커널을 느린 경로로 바꿔 10~20% 느려질 수 있다.", "그럼 보통 어떻게 타협해?", "단위 테스트와 데이터 셔플링 시드는 엄격 고정하고, 본 A100 학습은 TF32/BF16 고속 커널을 켜되 데이터 순서와 체크포인트 시드를 기록합니다."),
        ("api_retry_429", "병렬 추출기 돌리다 429 Too Many Requests가 간헐적으로 떠.", "즉시 재시도하면 서버를 더 때린다. 지수 백오프 + 랜덤 지터(jitter)를 넣어야 스파이크가 분산된다.", "`Retry-After` 헤더가 오면?", "헤더에 지정된 초를 우선 존중하고, 없을 때만 `min(30, 1.5 ** attempt + random.uniform(0, 0.5))`로 대기하면 됩니다."),
        ("sft_duplicate_prompt", "2,200건 뽑을 때 시드가 420개면 나머지는 똑같은 질문이 반복되는 거 아니야?", "같은 프롬프트를 그대로 재전송하면 출력 다양성이 떨어진다. 결정적 시나리오 변주(제약 조건·스케일·환경·관점)를 조합해야 매 `sample_id`가 고유해진다.", "재개할 때도 같은 `sample_id`가 같은 프롬프트를 가리켜야겠네?", "맞아요, `seed` 기반으로 전체 작업 목록을 결정적으로 먼저 생성해 두면 중간에 끊고 이어받아도 인덱스-프롬프트 매핑이 100% 일치합니다."),
        ("verilog_synth_keep", "FPGA 디버깅용 신호가 합성 시 최적화로 사라져서 ILA에 안 잡혀.", "사용되지 않는 내부 와이어는 합성기가 자동 제거한다. `(* mark_debug = \"true\" *)` 또는 `(* keep = \"true\" *)` 속성을 붙여야 한다.", "릴리스 빌드 땐 빼는 게 좋겠지?", "네, 디버그 매크로(`ifdef DEBUG_ILA`)로 감싸서 양산 합성 시 타이밍과 LUT 오버헤드를 남기지 마세요."),
        ("c_valgrind_vs_asan", "메모리 버그 잡을 때 Valgrind랑 AddressSanitizer 중 뭘 먼저 돌려?", "ASan은 2배 느림에 불과하고 스택·전역 OOB까지 잡아서 개발 중 1순위다. 미초기화 메모리 추적은 MSan/Valgrind로 보완한다.", "AVX2 코드에서도 ASan 잘 돌아?", "네, 최신 GCC/Clang ASan은 AVX2 인트린식과 128B 정렬 할당까지 깔끔하게 검사해 줍니다."),
        ("python_typing_protocol", "PyTorch `SafeTensorsReader`랑 일반 `dict`를 둘 다 받는 함수 타입 힌트를 깔끔히 쓰고 싶어.", "`typing.Protocol`로 `__contains__`와 `get_tensor` 인터페이스를 정의하거나 `Union`으로 명시하면 정적 검사기가 깔끔히 이해한다.", "런타임 `isinstance` 체크도 가능해?", "`@runtime_checkable`을 붙이거나 구체 클래스 튜플 `isinstance(x, (SafeTensorsReader, ShardedSafeTensorsReader))`로 분기하면 안전합니다."),
        ("linux_swap_oom_thrash", "로컬에서 큰 모델 변환하다 스왑을 타기 시작하면 시스템 전체가 10분간 얼어버려.", "스왑 스래싱은 RAM 부족 신호다. 프로세스 시작 시 텐서 스트리밍과 레이어별 `gc.collect()`로 `VmHWM`을 물리 RAM의 60% 아래로 묶어야 한다.", "테스트로 메모리 상한을 강제할 수도 있어?", "`ulimit -v`나 cgroup `memory.max` 안에서 변환 스크립트를 한 번 돌려보면 메모리 누수를 즉시 잡을 수 있어요."),
        ("bpe_byte_fallback_why", "48K 가지치기를 했는데 왜 단 한 글자도 `<UNK>`가 안 나오고 100% 복원되는 거야?", "256개 원시 바이트 토큰을 Tier 0에 무조건 보존하고 모든 병합의 부모 토큰을 재귀적으로 닫아(closure) 두었기 때문이다.", "그러면 희귀 이모지나 일본어가 들어오면 어떻게 돼?", "병합 토큰이 없어도 256개 바이트 토큰으로 쪼개져 인코딩되고 디코딩 시 원시 UTF-8 바이트가 그대로 복원되어 100% 무손실이 유지됩니다."),
        ("qwen3_chat_template", "Qwen3 ChatML 포맷에서 멀티턴 어시스턴트와 유저 경계 태그 정확히 어떻게 써?", "`<|im_start|>system\\n...<|im_end|>\\n<|im_start|>user\\n...<|im_end|>\\n<|im_start|>assistant\\n...<|im_end|>\\n` 구조다.", "SFT 마스킹할 때 `<|im_start|>assistant\\n` 헤더도 학습에 넣어?", "아니요, 헤더 `<|im_start|>assistant\\n`까지는 `-100`으로 마스킹하고 실제 응답 본문부터 `<|im_end|>`까지만 손실을 계산해야 프롬프트 암기를 막습니다."),
        ("trit_packing_5vs4", "왜 Tier 0 Spine은 4-trit/byte(2.0 bpw)이고 Tier 1 Sparse는 5-trit/byte(1.6 bpw)야?", "Tier 0은 L3 캐시 안에 상주해 연산 지연을 줄여야 하므로 2비트 니블 직접 인덱싱이 유리하고, Tier 1은 DRAM 대역폭이 병목이라 저장 밀도가 높은 5-trit 디스크/3-trit SoA가 유리하다.", "런타임 로드할 때 5-trit은 바로 쓰나?", "부팅 시 1회 3-Trit Sign-Sym SoA(1.67 bpw)로 리팩해서 AVX2 `pshufb` LUT로 0-언팩 고속 실행합니다."),
        ("kv_scale_memory", "INT8 KV 캐시의 FP16 스케일 용량이 생각보다 크진 않아?", "GQA 4층 × 2(KV) × 8헤드 × 1024윈도우 × 2B = `131,072 B`(0.125 MiB)뿐이라 L3 24 MiB의 0.5% 수준이다.", "그래도 예산표에 꼭 포함해야겠네?", "맞아요, `compute_budget()`가 `l3_total_with_scales_mb`로 스케일까지 정직하게 합산해서 `<= 22.0 MiB`를 검증합니다."),
        ("gradient_accum_bsz", "A100에서 유효 배치 크기를 65,536토큰으로 맞추려면 `seq_len=2048`일 때 배치랑 grad_accum을 어떻게 잡아?", "시퀀스당 2048토큰이니 총 32시퀀스가 필요하다. `batch_size=8, grad_accum_steps=4` 조합이 A100 80GB에서 처리량과 메모리 균형이 좋다.", "Stage C에서 `seq_len=2560`이면?", "`batch_size=4, grad_accum_steps=4`(40,960토큰) 정도로 잡으면 2,200건 SFT에서 업데이트 스텝 수를 충분히 확보할 수 있어요."),
        ("compile_warmup_time", "`torch.compile` 켰더니 첫 스텝에서 90초 동안 멈춘 것처럼 보여. 죽은 거야?", "아니다. Inductor가 CUDA Triton 커널을 JIT 컴파일하고 오토튜닝하는 워밍업 구간이다. 2스텝부터 속도가 확 붙는다.", "캐시해 두면 재실행 때 빨라져?", "`TORCHINDUCTOR_CACHE_DIR`을 영속 디스크에 지정해 두면 재시작 시 컴파일 시간을 대부분 건너뜁니다."),
        ("checkpoint_resume_rng", "학습 중간에 스팟 인스턴스가 끊겼을 때 `--resume`하면 모델이랑 옵티마이저만 복구하면 돼?", "최소한 `step`, `bitlinear_alpha`, `model_state_dict`, `optimizer_state_dict`, `rng_state`를 함께 저장해 복원해야 스케줄러와 QAT 어닐링이 매끄럽게 이어진다.", "컴파일된 모듈의 `_orig_mod.` 키 접두사 충돌은?", "저장·로드 헬퍼에서 `_orig_mod.` 접두사를 자동 정규화하면 컴파일 유무와 관계없이 체크포인트가 호환됩니다."),
        ("verilog_signed_mul_dsp", "FPGA에서 18x25 곱셈이 DSP48 1개에 매핑 안 되고 LUT로 풀려버렸어.", "리셋이 곱셈 결과 파이프라인 레지스터에 비동기로 걸렸거나 비트 폭이 18x25를 1비트 넘겼을 가능성이 크다.", "어떻게 고쳐?", "곱셈기 내부 파이프라인 레지스터에서 리셋을 제거하고 입력/출력 레지스터를 1단씩 추가하면 DSP48E2 1개에 깔끔하게 패킹됩니다."),
        ("c_restrict_keyword", "C 커널 함수 포인터 인자에 `restrict` 붙이면 컴파일러 최적화가 진짜 달라져?", "입력 `x`와 출력 `y`가 메모리상 겹치지 않음을 보장해 컴파일러가 불필요한 재로드를 없애고 자동 벡터화를 활성화한다.", "C++에서는 표준 키워드가 아니지?", "C++에서는 `__restrict__`(GCC/Clang)를 쓰되, 호출자가 실제로 겹치는 포인터를 넘기지 않는다는 계약을 반드시 지켜야 합니다."),
        ("python_gc_pause", "실시간 벤치마크 스크립트 중간에 파이썬 GC가 돌아서 지연 스파이크가 튀어.", "대량 임시 객체 생성 루프에서 세대별 GC가 멈춤을 일으킨다. 벤치마크 측정 구간 직전에 `gc.collect()`를 1회 돌리고 측정 중에는 `gc.disable()` 후 `finally: gc.enable()`하면 깔끔하다.", "메모리 누수는 안 생겨?", "참조 카운팅은 그대로 동작하므로 순환 참조가 없는 측정 루프에서는 안전하고, 끝난 직후 바로 다시 켜면 됩니다."),
        ("hf_dataset_auth_free", "A100에서 기반 코퍼스 60M 토큰 뽑을 때 `HF_TOKEN` 없이도 막힘없이 스트리밍할 수 있어?", "게이트된 데이터셋(StarCoder, CulturaX 등)을 피하고 `wikimedia/wikipedia`, `HuggingFaceFW/fineweb-edu`, `nampdn-ai/tiny-codes`, `bigcode/the-stack-smol` 같은 공개 무인증 데이터셋 + 다중 폴백 리스트를 쓰면 토큰 없이도 안정적으로 스트리밍된다.", "코드와 텍스트 비율은 어떻게 맞춰?", "코드/시스템 38%, 한국어 31%, 영어 31% 가중치로 라운드로빈 샘플링해서 목표 60M 토큰을 정확히 채우면 됩니다."),
        ("teacher_prompt_injection", "SFT 추출 시 선생 모델이 시스템 프롬프트 내용을 답변에 그대로 읊어버리는 경우가 가끔 있어.", "시스템 프롬프트에 '규칙을 반복하지 말고 바로 답변하라'고 명시하고, 출력에 메타 지시 문구가 들어가면 필터링해야 한다.", "온도는 어느 정도가 적당해?", "코드 디버깅/생성은 `0.4~0.6`, 아키텍처/협업은 `0.6~0.7`이 정확도와 표현 다양성의 균형이 가장 좋습니다."),
        ("router_entropy_monitor", "훈련 로그에서 `router_entropy_norm`이 얼마면 건강한 거고 얼마면 경고 신호야?", "1.0이 완전 균등이고 보통 0.75~0.95 사이가 건강하다. 0.50 아래로 꺾이거나 `starved_blocks`가 증가하면 라우터 붕괴 조짐이다.", "그때 바로 확인할 파라미터는?", "`router_bias_min/max`와 `router_bias_gamma`를 보고 편향이 클램프에 닿지 않았는지 확인하세요."),
        ("pkm_coverage_monitor", "PKM 262,144 슬롯 중 초기 100스텝에서 커버리지가 5%만 올라오는데 정상인가?", "배치당 방문 슬롯이 한정되어 있으므로 초반 수백 스텝에서 점진 상승하는 건 자연스럽다. 중요한 건 `pkm_gate`와 `pkm_slot_coverage_pct`가 단조롭게 넓어지고 있는지다.", "만약 0.1%에 멈춰 있으면?", "`keys1`/`keys2` 온도가 너무 크거나 `pkm_lr_mult`가 너무 낮아 키가 움직이지 않는 것이므로 `log_temp`와 `values.grad` 노름을 점검하세요."),
        ("sft_eval_qualitative", "Stage C SFT 끝난 모델은 PPL 말고 뭘로 최종 통과 여부를 봐야 해?", "4개 트랙별 고정 프롬프트(버그 수정 5건, RTL/C/Py 작성 5건, 양비론 유도 의사결정 5건, 단순/복잡 멀티턴 5건)로 한자 오염 0건, `<thought>` 선택적 발동, 결론 단호함을 직접 확인해야 한다.", "C++ `main_chat`에서도 돌려봐야지?", "당연하죠! `.trit` + `vocab.bin`을 `main_chat`에 올려 한글 UTF-8 스트리밍과 Hot-4K 조기탈출률까지 최종 확인합니다."),
        ("git_worktree_parallel", "브랜치 두 개를 동시에 비교 테스트하고 싶은데 매번 `git checkout`하기 번거로워.", "`git worktree add ../TritLine-main main` 쓰면 저장소 복제 없이 별도 디렉토리에 `main` 브랜치를 동시에 체크아웃할 수 있다.", "다 쓰고 정리할 때는?", "`git worktree remove ../TritLine-main` 한 줄로 깔끔하게 정리됩니다."),
        ("linux_tmpfs_fast", "임시 테스트 파일 I/O를 줄이려면 pytest 임시 디렉토리를 메모리 디스크로 돌릴 수 있어?", "`pytest --basetemp=/dev/shm/pytest_tritline`처럼 tmpfs를 쓰면 SSD 쓰기를 아끼고 파일 I/O 테스트가 빨라진다.", "테스트 끝나면 공간 회수해야지?", "네, 대형 파일을 쓰는 게 아니라면 몇 MB 수준이지만 완료 후 `/dev/shm/pytest_tritline`을 정리하는 습관이 좋아요."),
        ("trit_int8_vs_fp32_diff", "`main_verify`에서 FP32 `lm_head`는 `1e-6`인데 INT8/INT4 `lm_head`는 왜 별도로 스칼라 vs AVX2 `0.0`만 비교해?", "INT8/INT4 `lm_head`는 의도된 사후 양자화 경로라 FP32 로짓과 양자화 격자 차이가 존재한다. 따라서 C++ 구현 정확성은 스칼라 INT4/INT8 참조 대비 AVX2 0-오차 및 Cold 폴백 일치로 검증하는 게 맞다.", "Cold 쪽은 INT8 기준이랑 일치하는지 보지?", "네, `main_verify`가 `cold_vs_i8 < 1e-4`와 `live_match` 100%까지 자동으로 검증합니다."),
        ("a100_cost_plan", "엘리스클라우드 A100 80GB 시간당 비용을 아끼려면 작업 순서를 어떻게 잡는 게 제일 효율적이야?", "CPU에서 끝낼 수 있는 토크나이저·코드·테스트·코퍼스 스트리밍 준비를 100% 마친 뒤 GPU를 켜고, Stage A→B→C→`.trit` Export를 단일 스크립트로 끊김 없이 돌려 완료 즉시 인스턴스를 내려야 한다.", "중간 체크포인트 백업은?", "각 Stage 완료 직후 체크포인트와 로그를 영속 스토리지에 동기화해 두면 혹시 끊겨도 `--resume`으로 바로 복구됩니다."),
        ("end_to_end_readiness", "지금 `track/qwen3-a100` 준비 상태 최종 점검할 때 빠뜨리기 쉬운 게 뭐야?", "1) `vocab.bin`과 `pruned_tokenizer.json`이 Git에 추적되는지, 2) `tritline_v03_qwen3_17b.yaml` L3 예산이 `<= 22 MiB`인지, 3) 기존 `v0.1`/`v0.2`/`EXAONE` 테스트가 단 하나도 안 깨졌는지 세 가지를 꼭 확인해야 한다.", "좋아, 그 세 개까지 전부 검증하고 넘어가자!", "네, 전체 `pytest`와 C++ `main_verify` 회귀 게이트까지 한 번에 녹색 확인하고 마무리하면 A100에 바로 투입할 수 있습니다."),
        ("a100_vllm_launch", "A100에서 Qwen4-35B-A3B vLLM 서버 띄울 때 기본 플래그 조합 추천해줘.", "35B-A3B MoE는 활성화 파라미터가 작아 BF16/FP8으로 단일 80GB에 넉넉히 올라간다. `--max-model-len 4096 --gpu-memory-utilization 0.90 --enable-reasoning` 조합이 추출 속도와 안정성의 최적점이다.", "추출 스크립트 동시성은 몇으로 걸면 돼?", "`--concurrency 12`로 시작해서 `nvidia-smi` GPU 사용률이 95% 미만이면 16까지 올려보면 됩니다."),
        ("stage_a_step_count", "60M 토큰 코퍼스로 Stage A(GLA 정렬)는 몇 스텝 정도 돌리는 게 적당해?", "배치 8 × grad_accum 4 × seq_len 2048 = 스텝당 65,536토큰이다. 150~300스텝(약 10M~20M 토큰)이면 GLA 24층 표현 정렬이 빠르게 안정화된다.", "그다음 Stage B QAT는?", "나머지 40M~50M 토큰(약 600~800스텝) 동안 `bitlinear_alpha`를 0→1로 부드럽게 어닐링하면 삼진 전환 충격이 최소화됩니다."),
        ("sft_lr_collapse", "Stage C SFT에서 첫 50스텝 만에 손실이 0.2까지 떨어지는데 괜찮은 거야?", "손실이 너무 빨리 0에 가까워지면 암기 과적합 신호다. 검증 손실이 반등하기 시작하는 에폭 2 전후 체크포인트에서 멈춰야 한다.", "체크포인트 저장 주기는?", "`--save-every 50`으로 중간 체크포인트를 남기고 검증 PPL과 정성 프롬프트 10개로 최종본을 고르세요."),
        ("c_header_guard_pragma", "새 C++20 헤더 만들 때 `#ifndef` 인클루드 가드 쓸까 `#pragma once` 쓸까?", "우리 `runtime/include/`는 이미 전부 `#pragma once`로 통일되어 있고 GCC/Clang/MSVC 모두 완벽 지원한다.", "매크로 충돌 걱정도 없지?", "네, 경로 변경 시 가드 이름 고칠 일도 없어서 `#pragma once`로 통일하는 게 깔끔합니다."),
        ("verilog_lint_verilator", "합성 전에 빠르게 RTL 문법이랑 비트폭 경고 잡는 커맨드 뭐 써?", "`verilator --lint-only -Wall 모듈.sv` 돌리면 래치·폭 잘림·미사용 신호가 1초 만에 다 잡힌다.", "경고가 너무 많으면?", "신규 모듈은 `-Wall` 클린을 원칙으로 두고 의도적 비트 절삭만 명시적 슬라이싱으로 처리하면 경고가 0건이 됩니다."),
        ("python_venv_broken_path", "폴더 이름을 바꿨더니 `.venv/bin/pytest`가 옛날 경로 파이썬을 찾아서 깨졌어.", "venv 스크립트 첫 줄 셰뱅(`#!`)이 절대 경로라 디렉토리를 옮기면 깨진다. `.venv/bin/python -m pytest`로 실행하거나 venv를 재생성해야 한다.", "재생성이 더 깔끔하겠네.", "네, `rm -rf .venv && python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`가 1분이면 끝납니다."),
        ("trit_file_size_check", "1.7B Qwen3 B3 모델 `.trit` 최종 파일 크기가 대략 몇 GiB 나올지 미리 계산해 볼 수 있어?", "5-trit 코어/FFN(~250 MiB) + 4-trit Spine(3.5 MiB) + INT8 PKM(512 MiB) + FP32 임베딩+untied lm_head(768 MiB) + INT8/INT4 lm_head(100 MiB) 합쳐 약 1.6~1.7 GiB 수준이다.", "255H 32GB RAM에 아주 넉넉하네!", "네, `mmap`으로 올려도 물리 메모리의 6% 미만이고 L3 작업 세트도 21.6 MiB로 24 MiB 안에 쏙 들어갑니다."),
        ("hot_vocab_id_stability", "한 번 학습 시작한 뒤에 `pruned_qwen3_48k` 토크나이저를 다시 돌리면 ID가 바뀔 수 있어?", "시드와 코퍼스를 고정했더라도 실수로 재실행해 덮어쓰면 임베딩 행 인덱스가 달라질 수 있으므로 Git에 커밋된 3개 파일을 학습 전 구간에 동결(freeze)해 써야 한다.", "체크섬으로 확인하는 습관이 좋겠네.", "맞아요, `sha256sum runs/qwen3_b3/pruned_qwen3_48k/vocab_map.json`을 학습 로그 첫 줄에 남겨두면 절대 혼동되지 않습니다."),
        ("bf16_cpu_vs_cuda", "255H CPU에서 `--dtype bf16` 테스트해도 괜찮아?", "최신 PyTorch CPU 백엔드는 BF16 autocast를 지원하지만 AVX-512 BF16이 없는 CPU에서는 에뮬레이션으로 느릴 수 있어, CPU 미니 테스트는 FP32/짧은 스텝으로 돌리고 본 BF16 학습은 A100에서 돌리는 게 맞다.", "1D 파라미터 FP32 유지는 CPU에서도 검증 가능하지?", "네, `ensure_fp32_scales_and_norms()`와 `autocast(dtype=bfloat16)` 1스텝 단위 테스트로 CPU에서도 정확히 검증할 수 있습니다."),
        ("eval_multiturn_chat_ctx", "C++ `main_chat`에서 3턴 이상 대화할 때 이전 턴을 어떻게 유지해?", "`MiniCoreEngine`의 GLA 상태와 SlidingGQA 링버퍼가 턴을 넘겨도 유지되므로 새 유저 턴 문자열만 `prefill()`로 이어 먹이면 처음부터 재계산할 필요가 없다.", "대화 초기화하고 싶으면?", "`engine.reset_state()` 한 번 호출하면 GLA 24층 상태와 GQA 4층 KV 캐시가 즉시 0으로 리셋됩니다."),
        ("sliding_window_1024_why", "GQA 윈도우를 2048이 아니라 1024로 잡은 이유가 뭐야?", "GQA 4층 × 2(KV) × 8헤드 × 128차원 × INT8 기준으로 W=1024일 때 정확히 8.00 MiB가 되어 GLA 6.00 + Spine 3.50 + INT4 Hot-4K 4.02 = 21.52 MiB <= 22 MiB L3 예산에 딱 맞기 때문이다.", "1024 넘는 문맥은 누가 기억해?", "24개 GLA 층이 O(1) 고정 상태(6.00 MiB)로 4096+ 장문 문맥 요약을 끌고 가고, 4개 GQA 층이 최근 1024토큰 정밀 복사를 맡는 역할 분담입니다."),
        ("c_fp32_subnormal_perf", "C++ GLA 상태 업데이트에서 아주 작은 감쇠 값이 쌓일 때 갑자기 느려질 수 있어?", "x86에서 비정규 부동소수(subnormal/denormal) 연산은 마이크로코드 트랩으로 10~100배 느려질 수 있다. 필요 시 `_MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON)`과 DAZ를 고려하되 패리티 테스트와 함께 확인해야 한다.", "보통 GLA decay가 0.9 이상이라 괜찮지 않아?", "네, 학습된 감쇠와 매 토큰 `k*v` 유입 덕분에 정상 추론 중엔 잘 안 생기지만, 아주 긴 0-입력 벤치에서는 체크해 볼 만한 포인트예요."),
        ("python_argparse_testing", "CLI 스크립트 단위 테스트할 때 매번 `subprocess.run`으로 띄우면 느리지 않아?", "`parse_args(argv)`와 `main(argv)`가 인자 리스트를 받게 설계하면 단위 테스트에서 프로세스 생성 없이 인프로세스로 밀리초 만에 검증하고, 핵심 1~2건만 `subprocess`로 스모크 체크하면 된다.", "우리 새 스크립트들도 그렇게 돼 있어?", "네, `extract_qwen4_fast.py`, `prepare_base_corpus.py`, `train_surgery.py` 모두 `parse_args(argv)`/`main(argv)` 인자 주입을 지원합니다."),
        ("mock_defect_ci", "추출기 가드(한자/양비론)가 실제로 동작하는지 매번 실서버 없이는 못 보잖아?", "`--mock --mock-inject-defects` 모드를 두어 첫 시도(attempt 0)에 일부러 한자와 양비론을 주입하고 자동 재시도(attempt 1)로 복구되는지 오프라인에서 100% 결정적으로 검증한다.", "CI에서도 0.1초 만에 돌겠네!", "맞아요, 가드 정규식을 수정하다 회귀가 나면 pytest가 즉시 잡아줍니다."),
        ("sft_thought_strip_infer", "C++ `main_chat`에서 모델이 `<thought>...</thought>`를 출력할 때 사용자 화면에 깔끔히 구분해서 보여줄 수 있어?", "추론 스트리밍 중 `<thought>` 진입 시 회색 ANSI 코드나 접힘 마커로 표시하고 `</thought>`에서 본문 색으로 복원하면 UX가 아주 깔끔해진다.", "단순 질문엔 아예 안 나오게 학습시켰지?", "네, `collab_multiturn` 단순 트랙이 `<thought>` 생략 즉답이라 간단한 질문엔 바로 본문부터 스트리밍됩니다."),
        ("elice_a100_checklist", "엘리스클라우드 A100 들어가자마자 실행할 명령 순서를 딱 4줄로 요약해 줘.", "1) `prepare_base_corpus.py`로 60M `uint16` 코퍼스 생성, 2) `extract_qwen4_fast.py`로 Qwen4-35B-A3B 2,200건 병렬 추출, 3) `train_surgery.py --base-arch qwen3`로 Stage A→B→C 순차 실행, 4) 자동 Export된 `.trit`를 `main_verify`/`main_chat`으로 최종 검증하는 4단계다.", "각 단계 중간에 끊겨도 괜찮지?", "네, 추출기는 `--out` 기준 자동 resume, 학습기는 `--resume` 체크포인트 이어받기, 코퍼스는 60M 스트리밍으로 10분 내 끝납니다."),
        ("revisions_ledger_style", "`REVISIONS.md`에 이번 Qwen3 B3 작업 기록할 때 어떤 표와 수치를 꼭 남겨야 해?", "1) `Qwen3-1.7B` 실제 `config.json`과 B3 L3 예산표(17.50 MiB / +INT4 Hot-4K 21.52 MiB), 2) 48K 가지치기 무손실·Hot-4K 재보정 결과(한글 95%), 3) `pytest` 전체 및 C++ `main_verify` 패리티 수치를 일관된 마크다운 표로 남겨야 한다.", "기존 v0.1~M4 기록은 절대 건드리면 안 되지?", "당연하죠, 상단 하드웨어 예산 비교표에 `v0.3-qwen3-17b` 행을 추가하고 하단에 새 섹션으로 누적 기록합니다."),
        ("apache2_license_audit", "이번 단일 라인 구성요소 라이선스 전부 Apache 2.0 맞는지 한 번만 더 확인해 줘.", "모체 `Qwen/Qwen3-1.7B`(Apache 2.0), 선생 `Qwen4-35B-A3B`(Apache 2.0), 자체 TritLine PyTorch/C++20 런타임 및 스크립트, 공개 허용 코퍼스까지 100% 상용 배포 가능 단일 라인이다.", "비상업 모델 가중치나 데이터는 전혀 안 섞였네.", "네, EXAONE 코드는 기존 회귀 보존용으로만 남아있고 Qwen3 B3 학습/추출 경로에는 단 한 바이트도 섞이지 않습니다."),
    ]

    seeds: list[SeedTask] = []
    # 40 simple (no <thought>) 2-turn colleague seeds
    for slug, u1, a1, u2, a2 in simple_pairs:
        seeds.append(
            SeedTask(
                track="collab_multiturn",
                subtask=f"simple_{slug}",
                require_thought=False,
                system_prompt=SYSTEM_PROMPTS["collab_multiturn_simple"],
                user_turns=(u1, u2),
                mock_thoughts=("", ""),
                mock_answers=(a1, a2),
            )
        )

    # 4 explicit 2-3 turn complex seeds
    for slug, u_turns, m_thoughts, m_answers in complex_seeds_data:
        seeds.append(
            SeedTask(
                track="collab_multiturn",
                subtask=f"complex_{slug}",
                require_thought=True,
                system_prompt=SYSTEM_PROMPTS["collab_multiturn_complex"],
                user_turns=u_turns,
                mock_thoughts=m_thoughts,
                mock_answers=m_answers,
            )
        )

    # Complex two-turn seeds
    for slug, u1, th1, u2, a2 in complex_topics + extra_complex + more_complex:
        a1 = (
            f"핵심부터 짚어볼게요.\n\n- **진단**: {th1}\n"
            "- **우선 조치**: 관련 경계 조건과 수치/메모리 불변식을 먼저 고정한 뒤 단계적으로 검증하는 게 가장 빠릅니다."
        )
        th2 = f"후속 질문('{u2[:32]}')에 대해 바로 적용 가능한 실무 조치와 검증 기준을 간결히 정리하자."
        seeds.append(
            SeedTask(
                track="collab_multiturn",
                subtask=f"complex_{slug}",
                require_thought=True,
                system_prompt=SYSTEM_PROMPTS["collab_multiturn_complex"],
                user_turns=(u1, u2),
                mock_thoughts=(th1, th2),
                mock_answers=(a1, a2),
            )
        )
    return seeds


def build_all_seed_banks() -> dict[str, list[SeedTask]]:
    return {
        "code_debug": _build_code_debug_seeds(),
        "code_gen": _build_code_gen_seeds(),
        "arch_decision": _build_arch_decision_seeds(),
        "collab_multiturn": _build_collab_multiturn_seeds(),
    }


_VARIATION_CONSTRAINTS: dict[str, tuple[str, ...]] = {
    "code_debug": (
        "추가 제약: 릴리스 빌드(`-O2`/합성) 환경에서 간헐적으로만 재현되는 상황도 함께 짚어줘.",
        "추가 제약: 회귀 방지를 위한 최소 단위 테스트 시나리오 1개도 덧붙여줘.",
        "추가 제약: 프로덕션 핫픽스 기준 최소 변경 패치 형태로 정리해줘.",
        "추가 제약: 메모리/타이밍 오버헤드 없이 고치는 방향으로 설명해줘.",
        "추가 제약: 경계값(0, 최댓값, 빈 입력)에서 안전성까지 확인해줘.",
        "추가 제약: 멀티스레드/멀티클럭 동시성 관점에서 부작용이 없는지도 짚어줘.",
    ),
    "code_gen": (
        "추가 조건: 외부 라이브러리 의존성 없이 표준 기능만 사용해 작성해줘.",
        "추가 조건: 입력 경계값 검증과 명확한 에러 반환 규약을 포함해줘.",
        "추가 조건: 캐시/타이밍 효율을 고려한 깔끔한 구조로 리팩토링해줘.",
        "추가 조건: 간단한 사용 예시 또는 테스트 호출 3~5줄을 끝에 붙여줘.",
        "추가 조건: 재진입 가능(thread-safe/stateless 또는 명시적 컨텍스트 구조체)하게 설계해줘.",
    ),
    "arch_decision": (
        "팀 맥락: 엔지니어 3명 소규모 팀이고 2주 안에 안정 배포해야 해.",
        "팀 맥락: 온디바이스 노트북(RAM 32GB, L3 24 MiB) 실사용 지연이 최우선이야.",
        "팀 맥락: 클라우드 GPU 비용을 최소화하면서 유지보수 단순성을 지켜야 해.",
        "팀 맥락: 향후 6개월간 트래픽/데이터가 5배 커질 것을 염두에 두고 결정해줘.",
        "팀 맥락: 장애 시 빠른 롤백과 결정적 재현성이 최우선 기준이야.",
    ),
    "collab_multiturn": (
        "실무에서 바로 복붙해 쓸 수 있게 핵심만 짚어줘.",
        "방금 세팅하다 막혀서 그런데, 제일 흔한 실수 1가지만 같이 짚어줘.",
        "팀 위키에 짧게 공유할 거라 군더더기 없이 정리해줘.",
        "온디바이스 CPU + A100 학습 워크플로우 기준으로 답해줘.",
        "초보자 말고 같이 일하는 시니어 동료한테 말하듯 자연스럽게 답해줘.",
    ),
}


def compute_track_quotas(total_target: int, selected_tracks: list[str] | None = None) -> dict[str, int]:
    tracks = selected_tracks or list(DEFAULT_TRACK_WEIGHTS.keys())
    weights = {t: DEFAULT_TRACK_WEIGHTS[t] for t in tracks}
    w_sum = sum(weights.values())
    raw = {t: (total_target * w) / w_sum for t, w in weights.items()}
    quotas = {t: int(raw[t]) for t in tracks}
    rem = total_target - sum(quotas.values())
    order = sorted(tracks, key=lambda t: (raw[t] - quotas[t]), reverse=True)
    for idx in range(rem):
        quotas[order[idx % len(order)]] += 1
    return quotas


@dataclass(frozen=True)
class ExtractionJob:
    sample_id: str
    track: str
    subtask: str
    require_thought: bool
    system_prompt: str
    user_turns: tuple[str, ...]
    mock_thoughts: tuple[str, ...]
    mock_answers: tuple[str, ...]


def build_extraction_jobs(
    total_target: int,
    seed: int = 42,
    selected_tracks: list[str] | None = None,
) -> list[ExtractionJob]:
    """Deterministically expand the 400+ seed bank into `total_target` unique jobs."""
    banks = build_all_seed_banks()
    quotas = compute_track_quotas(total_target, selected_tracks)
    rng = random.Random(seed)
    jobs: list[ExtractionJob] = []

    for track, count in quotas.items():
        bank = list(banks[track])
        rng.shuffle(bank)
        variations = _VARIATION_CONSTRAINTS[track]
        for idx in range(count):
            base = bank[idx % len(bank)]
            cycle = idx // len(bank)
            u_turns = list(base.user_turns)
            if cycle > 0:
                mod = variations[(cycle - 1 + idx) % len(variations)]
                u_turns[0] = f"{u_turns[0]}\n{mod}"
            sample_id = f"{track}_{idx:05d}"
            jobs.append(
                ExtractionJob(
                    sample_id=sample_id,
                    track=track,
                    subtask=base.subtask,
                    require_thought=base.require_thought,
                    system_prompt=base.system_prompt,
                    user_turns=tuple(u_turns),
                    mock_thoughts=base.mock_thoughts,
                    mock_answers=base.mock_answers,
                )
            )
    return jobs


# ---------------------------------------------------------------------------
# OpenAI-Compatible Client (Zero Extra Async Deps) + Resume + Immediate Flush
# ---------------------------------------------------------------------------

_THREAD_LOCAL = threading.local()


def _get_http_session():
    if _requests is None:
        return None
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = _requests.Session()
        adapter = _requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=32)
        sess.mount("http://", adapter)
        sess.mount("https://", adapter)
        _THREAD_LOCAL.session = sess
    return sess


def _post_chat_completion_sync(
    base_url: str,
    model: str,
    api_key: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
    enable_thinking: bool,
    timeout: float,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.9,
        # Works with vLLM / llama-server Qwen3/Qwen4 thinking toggle
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }

    sess = _get_http_session()
    if sess is not None:
        resp = sess.post(url, headers=headers, json=payload, timeout=timeout)
        if resp.status_code == 400 and "chat_template_kwargs" in resp.text:
            payload.pop("chat_template_kwargs", None)
            resp = sess.post(url, headers=headers, json=payload, timeout=timeout)
        resp.raise_for_status()
        return resp.json()

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="ignore")
        if exc.code == 400 and "chat_template_kwargs" in body:
            payload.pop("chat_template_kwargs", None)
            req2 = urllib.request.Request(
                url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
            )
            with urllib.request.urlopen(req2, timeout=timeout) as r2:
                return json.loads(r2.read().decode("utf-8"))
        raise


def _mock_chat_completion(
    job: ExtractionJob,
    turn_idx: int,
    attempt: int,
    inject_defects: bool,
) -> dict[str, Any]:
    """Offline deterministic mock response exercising all 4 guards."""
    th = job.mock_thoughts[min(turn_idx, len(job.mock_thoughts) - 1)]
    ans = job.mock_answers[min(turn_idx, len(job.mock_answers) - 1)]

    # Optionally inject defects on attempt 0 to prove guard + auto-retry works!
    if inject_defects and attempt == 0:
        idx_num = int(job.sample_id.rsplit("_", 1)[-1])
        if job.track == "code_debug" and idx_num % 3 == 0:
            # CJK Hanja pollution outside code block -> must be rejected and retried!
            return {
                "choices": [{
                    "message": {"reasoning_content": th + " 核心 원인", "content": ans},
                    "finish_reason": "stop",
                }],
                "usage": {"completion_tokens": 90},
            }
        if job.track == "arch_decision" and idx_num % 3 == 0:
            # Fence-sitting hedging -> must be rejected and retried!
            return {
                "choices": [{
                    "message": {
                        "reasoning_content": th,
                        "content": "두 가지 방식 모두 각각의 장단점이 있습니다. 결국 상황에 따라 다릅니다. 팀에서 편한 쪽을 고르시면 됩니다.",
                    },
                    "finish_reason": "stop",
                }],
                "usage": {"completion_tokens": 45},
            }

    # Mix `reasoning_content` (vLLM style) and inline `<think>` (llama-server style)
    if job.require_thought:
        if turn_idx % 2 == 0:
            msg = {"reasoning_content": th, "content": ans}
        else:
            msg = {"content": f"<think>\n{th}\n</think>\n{ans}"}
    else:
        msg = {"content": ans}

    return {
        "choices": [{"message": msg, "finish_reason": "stop"}],
        "usage": {"completion_tokens": max(24, len(ans) // 3)},
    }


def load_completed_sample_ids(out_path: Path) -> set[str]:
    """Scan existing JSONL safely (ignoring truncated tail lines) for exact auto-resume."""
    done: set[str] = set()
    if not out_path.exists():
        return done
    with open(out_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            sid = obj.get("sample_id")
            if isinstance(sid, str):
                done.add(sid)
    return done


def _retry_feedback(reason: str) -> str:
    if reason.startswith("foreign_script_pollution"):
        return "이전 응답에 한자·일본어·베트남어가 섞였습니다. 코드블록 밖 모든 설명과 추론을 순수 한글(기술 영문 용어 제외)로만 다시 작성하세요."
    if reason.startswith("arch_hedging"):
        return "이전 응답에 양비론 회피 표현이 포함되었습니다. 전제 점검 후 단 하나의 선택을 명확히 결정하고 마지막에 '전환 조건:' 1줄만 작성하세요."
    if reason == "invalid_or_missing_thought_format":
        return "포맷을 정확히 지켜 사고 과정과 최종 답변을 완결된 형태로 다시 작성하세요."
    if reason.startswith("thought_too_long") or reason.startswith("answer_too_long") or reason == "truncated_by_max_tokens":
        return "응답이 너무 길어졌습니다. 핵심 근거와 코드만 간결하게 압축해 완결된 답변을 작성하세요."
    return "요구 형식을 지켜 간결하고 정확하게 다시 답변하세요."


async def run_extraction(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    selected_tracks = [t.strip() for t in args.tracks.split(",") if t.strip()] if args.tracks else None
    jobs = build_extraction_jobs(
        total_target=args.target,
        seed=args.seed,
        selected_tracks=selected_tracks,
    )
    completed_ids = load_completed_sample_ids(args.out)
    pending_jobs = [j for j in jobs if j.sample_id not in completed_ids]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_lock = threading.Lock()
    stats_lock = threading.Lock()
    stats: dict[str, Any] = {
        "total_target": len(jobs),
        "resumed_existing": len(completed_ids),
        "written_new": 0,
        "failed": 0,
        "retries": 0,
        "reject_reasons": {},
        "total_completion_tokens": 0,
        "per_track_written": {t: 0 for t in DEFAULT_TRACK_WEIGHTS},
    }

    sem = asyncio.Semaphore(max(1, args.concurrency))
    fh = open(args.out, "a", encoding="utf-8")

    async def _execute_job(job: ExtractionJob) -> None:
        async with sem:
            messages: list[dict[str, str]] = [{"role": "system", "content": job.system_prompt}]
            turn_tokens = 0
            turn_retries = 0
            turn_max_tokens = min(args.max_tokens, 640) if not job.require_thought else args.max_tokens
            temp = args.temperature if args.temperature is not None else (
                0.45 if job.track in {"code_debug", "code_gen"} else 0.65
            )

            for t_idx, user_text in enumerate(job.user_turns):
                messages.append({"role": "user", "content": user_text})
                accepted: str | None = None
                last_reason = "unknown"
                feedback_note: str | None = None

                for attempt in range(args.max_retries + 1):
                    req_messages = list(messages)
                    sys_suffix = getattr(args, "system_suffix", "")
                    if sys_suffix and req_messages and req_messages[0].get("role") == "system":
                        req_messages[0] = {
                            "role": "system",
                            "content": f"{req_messages[0]['content']}\n{sys_suffix}",
                        }
                    if feedback_note is not None:
                        req_messages = list(req_messages[:-1]) + [
                            {"role": "user", "content": f"{user_text}\n\n[주의] {feedback_note}"}
                        ]
                    try:
                        if args.mock:
                            resp = _mock_chat_completion(
                                job, t_idx, attempt, inject_defects=args.mock_inject_defects
                            )
                        else:
                            resp = await asyncio.to_thread(
                                _post_chat_completion_sync,
                                args.base_url,
                                args.model,
                                args.api_key,
                                req_messages,
                                turn_max_tokens,
                                temp,
                                job.require_thought,
                                args.timeout,
                            )
                    except Exception as exc:
                        last_reason = f"http_error({type(exc).__name__})"
                        turn_retries += 1
                        with stats_lock:
                            stats["retries"] += 1
                            stats["reject_reasons"][last_reason] = stats["reject_reasons"].get(last_reason, 0) + 1
                        if not args.mock:
                            await asyncio.sleep(min(10.0, (1.5 ** attempt) + random.uniform(0.1, 0.5)))
                        continue

                    choice = (resp.get("choices") or [{}])[0]
                    msg = choice.get("message") or {}
                    content = msg.get("content") or ""
                    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or None
                    finish_reason = choice.get("finish_reason", "stop")
                    turn_tokens += int((resp.get("usage") or {}).get("completion_tokens", 0))

                    ok, formatted, reason = validate_assistant_response(
                        content=content,
                        reasoning_content=reasoning,
                        track=job.track,
                        require_thought=job.require_thought,
                        finish_reason=finish_reason,
                        max_thought_chars=args.max_thought_chars,
                        max_answer_chars=args.max_answer_chars,
                    )
                    if ok:
                        accepted = formatted
                        break

                    last_reason = reason
                    feedback_note = _retry_feedback(reason)
                    turn_retries += 1
                    with stats_lock:
                        stats["retries"] += 1
                        stats["reject_reasons"][reason] = stats["reject_reasons"].get(reason, 0) + 1

                if accepted is None:
                    with stats_lock:
                        stats["failed"] += 1
                    return

                messages.append({"role": "assistant", "content": accepted})

            record = {
                "sample_id": job.sample_id,
                "track": job.track,
                "subtask": job.subtask,
                "require_thought": job.require_thought,
                "n_turns": len(job.user_turns),
                "messages": messages,
                "meta": {
                    "teacher_model": "mock-qwen4-35b-a3b" if args.mock else args.model,
                    "retries": turn_retries,
                    "completion_tokens": turn_tokens,
                },
            }
            line = json.dumps(record, ensure_ascii=False) + "\n"
            with write_lock:
                fh.write(line)
                fh.flush()  # Immediate per-record flush for crash-safe resume!

            with stats_lock:
                stats["written_new"] += 1
                stats["total_completion_tokens"] += turn_tokens
                stats["per_track_written"][job.track] = stats["per_track_written"].get(job.track, 0) + 1
                done_now = stats["resumed_existing"] + stats["written_new"]
                if (
                    stats["written_new"] == 1
                    or stats["written_new"] % max(1, args.log_every) == 0
                    or done_now == stats["total_target"]
                ):
                    elapsed = max(time.perf_counter() - t0, 1e-6)
                    tok_s = stats["total_completion_tokens"] / elapsed
                    print(
                        f"[extract_qwen4_fast] {done_now}/{stats['total_target']} "
                        f"(+{stats['written_new']} new, fail={stats['failed']}, retry={stats['retries']}) "
                        f"| {tok_s:.1f} tok/s | {elapsed:.1f}s",
                        flush=True,
                    )

    try:
        tasks = [asyncio.create_task(_execute_job(j)) for j in pending_jobs]
        if tasks:
            await asyncio.gather(*tasks)
    finally:
        fh.flush()
        fh.close()

    stats["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    stats["out_path"] = str(args.out)
    stats["seed_bank_counts"] = {k: len(v) for k, v in build_all_seed_banks().items()}
    stats["seed_bank_total"] = sum(stats["seed_bank_counts"].values())
    return stats


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Fast unverified Qwen4-35B-A3B SFT extractor (4 tracks, 420+ seeds, 4 text guards)."
    )
    p.add_argument("--base-url", type=str, default="http://127.0.0.1:8000/v1")
    p.add_argument("--model", type=str, default="Qwen/Qwen4-35B-A3B")
    p.add_argument("--api-key", type=str, default="")
    p.add_argument("--out", type=Path, default=Path("runs/qwen3_b3/sft_qwen4_fast.jsonl"))
    p.add_argument("--target", type=int, default=2200, help="Total target SFT samples across 4 tracks.")
    p.add_argument(
        "--tracks",
        type=str,
        default="",
        help="Optional comma-separated subset of tracks (code_debug,code_gen,arch_decision,collab_multiturn).",
    )
    p.add_argument("--concurrency", type=int, default=12, help="Parallel API requests (recommended 8..16).")
    p.add_argument("--max-tokens", type=int, default=1400, help="Per-turn max_tokens cap.")
    p.add_argument("--max-thought-chars", type=int, default=2800)
    p.add_argument("--max-answer-chars", type=int, default=6400)
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--max-retries", type=int, default=4)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--system-suffix",
        type=str,
        default="",
        help="Optional extra instruction appended to teacher system prompt only (not saved to SFT JSONL).",
    )
    p.add_argument("--mock", action="store_true", help="Offline deterministic mock mode (zero network).")
    p.add_argument(
        "--mock-inject-defects",
        action="store_true",
        help="Inject CJK/hedging defects on attempt 0 in --mock mode to verify auto-retry guards.",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary = asyncio.run(run_extraction(args))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
