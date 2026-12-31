#!/usr/bin/env python3
"""Automated 10-Question Live Chat Evaluation Harness for TritLine C++20 `main_chat`.

Replaces legacy 256-token truncation scripts with `--max-tokens 1024` default, supports
both `--sys-prompt-mode generic` and `--sys-prompt-mode track`, and quantitatively scores
every response across 6 core quality & runtime telemetry dimensions:
  1. `eos_stopped`       : Clean EOS stop (not truncated at `--max-tokens`)
  2. `thought_closed`    : When `<thought>` starts, whether `</thought>` closed cleanly + thought tokens
  3. `has_korean_answer` : >= 20 Hangul characters of substantive Korean prose after `</thought>`
  4. `loop_collapsed`    : Repeated 5-gram occurring >= 4 times
  5. `foreign_leak`      : Count of CJK/Japanese/Vietnamese chars outside fenced code blocks
  6. `prefill_tps`, `decode_tps`, `hot_lm_hit`
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_MAIN_CHAT = ROOT / "runtime" / "build" / "main_chat"
DEFAULT_MODEL = ROOT / "runs" / "h100_qwen3_b3" / "v1_60m" / "tritline_v03_qwen3_17b.trit"
DEFAULT_VOCAB_BIN = ROOT / "runs" / "qwen3_b3" / "pruned_qwen3_48k" / "vocab.bin"
DEFAULT_TOK_JSON = ROOT / "runs" / "qwen3_b3" / "pruned_qwen3_48k" / "pruned_tokenizer.json"

GENERIC_SYSTEM_PROMPT = (
    "당신은 순수 한국어(한자·일본어·베트남어 금지)로 핵심만 정확하게 답하는 "
    "시니어 소프트웨어·하드웨어 동료 엔지니어입니다."
)

# Exact track system prompts matching `scripts/extract_qwen4_fast.py`
TRACK_SYSTEM_PROMPTS: dict[str, str] = {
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
class EvalQuestion:
    qid: str
    name: str
    track_key: str
    prompt: str


EVAL_QUESTIONS_10Q: tuple[EvalQuestion, ...] = (
    EvalQuestion(
        qid="Q1",
        name="Verilog_Debug_Step4Q1",
        track_key="code_debug",
        prompt="always @(posedge clk) begin a = b; c = a; end 코드의 문제점과 수정 방법을 핵심만 알려줘.",
    ),
    EvalQuestion(
        qid="Q2",
        name="Arch_Decision_Step4Q2",
        track_key="arch_decision",
        prompt=(
            "24 MiB L3 캐시 노트북 CPU에서 1.7B 모델을 초고속 구동할 때, "
            "전 층 GQA와 6:1 GLA 하이브리드 중 양비론 말고 1안을 결정하고 전환 조건 1줄을 붙여줘."
        ),
    ),
    EvalQuestion(
        qid="Q3",
        name="Peer_Chat_Step4Q3",
        track_key="collab_multiturn_simple",
        prompt="새벽까지 H100 학습 돌리느라 피곤한데 동료처럼 짧게 한마디 해줘.",
    ),
    EvalQuestion(
        qid="Q4",
        name="C_Systems_Debug",
        track_key="code_debug",
        prompt="C에서 for (size_t i = n - 1; i >= 0; --i) arr[i] = 0; 루프가 무한 반복되는 원인과 안전한 수정 코드를 알려줘.",
    ),
    EvalQuestion(
        qid="Q5",
        name="Python_Debug",
        track_key="code_debug",
        prompt="파이썬에서 def add_item(x, items=[]): items.append(x); return items 함수의 버그 원인과 올바른 수정 방법을 알려줘.",
    ),
    EvalQuestion(
        qid="Q6",
        name="Verilog_RTL_Gen",
        track_key="code_gen",
        prompt="동기 리셋(rst_n)과 enable(en)을 가진 8비트 업카운터 Verilog 모듈을 간결하게 작성해줘.",
    ),
    EvalQuestion(
        qid="Q7",
        name="Arch_Decision_Storage",
        track_key="arch_decision",
        prompt=(
            "초당 5만 건 로그를 적재하고 최근 7일 시계열 집계만 조회할 때, "
            "PostgreSQL 단일 테이블과 ClickHouse 중 양비론 없이 1안을 결정하고 전환 조건 1줄을 붙여줘."
        ),
    ),
    EvalQuestion(
        qid="Q8",
        name="Systems_Math_Direct",
        track_key="collab_multiturn_simple",
        prompt="4096 x 2048 가중치 행렬을 INT4(4비트)와 행별 FP32 스케일로 저장하면 몇 MiB인지 바로 계산해줘.",
    ),
    EvalQuestion(
        qid="Q9",
        name="Debugging_Strategy",
        track_key="collab_multiturn_complex",
        prompt="멀티스레드 C++ 코드에서 가끔 세그폴트가 나는데 재현이 잘 안 돼. 디버깅 절차를 3단계로 압축해서 알려줘.",
    ),
    EvalQuestion(
        qid="Q10",
        name="Peer_Concise_Direct",
        track_key="collab_multiturn_simple",
        prompt="리눅스에서 현재 디렉토리 디스크 남은 용량을 사람이 읽기 좋게 확인하는 명령어 하나만 알려줘.",
    ),
)

# Scoring regexes
_LEAD_THOUGHT_RE = re.compile(r"^\s*<thought>([\s\S]*?)</thought>\s*", re.IGNORECASE)
_FENCED_CODE_RE = re.compile(r"```[\s\S]*?```", re.MULTILINE)
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_FOREIGN_SCRIPT_RE = re.compile(
    r"[\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF"
    r"\u3040-\u309F\u30A0-\u30FF\u31F0-\u31FF"
    r"\u1EA0-\u1EF9\u0102\u0103\u0110\u0111\u0128\u0129\u0168\u0169\u01A0\u01A1\u01AF\u01B0]"
)
_HANGUL_RE = re.compile(r"[\uAC00-\uD7A3]")
_NGRAM_TOK_RE = re.compile(r"[A-Za-z0-9_가-힣]+(?:[./-][A-Za-z0-9_가-힣]+)*|[^\sA-Za-z0-9_가-힣]+")
_WORD_TOK_RE = re.compile(r"[A-Za-z0-9_가-힣]")

_TELEMETRY_RE = re.compile(
    r"\[prefill:\s*([0-9.]+)\s*tok/s\s*\((\d+)\s*tok\)\s*\|\s*"
    r"decode:\s*([0-9.]+)\s*tok/s\s*\((\d+)\s*tok\)\s*\|\s*"
    r"hot_lm_hit:\s*([0-9.]+)%\s*\|\s*l3_state:\s*([0-9.]+)\s*MiB\]"
)
_GEN_IDS_RE = re.compile(r"\[gen_ids:\s*([0-9,\s]+)\]")


@dataclass
class MainChatTelemetry:
    prefill_tps: float = 0.0
    prefill_tokens: int = 0
    decode_tps: float = 0.0
    decode_tokens: int = 0
    hot_lm_hit: float = 0.0
    l3_state_mib: float = 0.0
    gen_ids: list[int] | None = None


@dataclass
class ResponseScore:
    qid: str
    name: str
    track_key: str
    sys_prompt_mode: str
    eos_stopped: bool
    thought_started: bool
    thought_closed: bool | None
    thought_tokens: int
    has_korean_answer: bool
    korean_answer_chars: int
    loop_collapsed: bool
    max_5gram_repeats: int
    repeated_5gram: str
    foreign_leak: int
    foreign_leak_chars: list[str] = field(default_factory=list)
    prefill_tps: float = 0.0
    prefill_tokens: int = 0
    decode_tps: float = 0.0
    decode_tokens: int = 0
    hot_lm_hit: float = 0.0
    l3_state_mib: float = 0.0
    response_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_chatml_prompt(system_prompt: str, user_prompt: str) -> str:
    """Format Qwen3 ChatML single-turn prompt with generation prefix."""
    return (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def resolve_system_prompt(question: EvalQuestion, mode: str) -> str:
    if mode == "generic":
        return GENERIC_SYSTEM_PROMPT
    if mode == "track":
        return TRACK_SYSTEM_PROMPTS[question.track_key]
    raise ValueError(f"Unsupported --sys-prompt-mode: {mode!r} (expected 'generic' or 'track')")


def strip_fenced_code(text: str) -> str:
    return _FENCED_CODE_RE.sub(" ", text)


def split_thought_and_answer(response_text: str) -> tuple[bool, bool | None, str, str]:
    """Split leading `<thought>...</thought>` from answer text.

    Returns `(thought_started, thought_closed, thought_inner, answer_text)`:
    - If response starts with `<thought>` and contains `</thought>`: `(True, True, inner, answer)`
    - If response starts with `<thought>` and lacks `</thought>`: `(True, False, inner, "")`
    - If response does not start with `<thought>`: `(False, None, "", response_text)`
    """
    m = _LEAD_THOUGHT_RE.match(response_text)
    if m:
        return True, True, m.group(1).strip(), response_text[m.end() :].strip()
    stripped = response_text.lstrip()
    if stripped.lower().startswith("<thought>"):
        return True, False, stripped[len("<thought>") :].strip(), ""
    return False, None, "", response_text.strip()


def detect_5gram_loop(
    text: str,
    n: int = 5,
    min_repeats: int = 4,
    min_word_tokens: int = 2,
) -> tuple[bool, int, str]:
    """Detect repetitive collapse where any 5-gram repeats >= 4 times."""
    toks = _NGRAM_TOK_RE.findall(text.lower())
    if len(toks) < n:
        return False, 0, ""
    counts: Counter[tuple[str, ...]] = Counter()
    for i in range(len(toks) - n + 1):
        ng = tuple(toks[i : i + n])
        if sum(1 for t in ng if _WORD_TOK_RE.search(t)) < min_word_tokens:
            continue
        counts[ng] += 1
    if not counts:
        return False, 0, ""
    top_ng, top_cnt = counts.most_common(1)[0]
    return top_cnt >= min_repeats, int(top_cnt), " ".join(top_ng)


def count_foreign_leak(response_text: str) -> tuple[int, list[str]]:
    """Count CJK/Japanese/Vietnamese chars outside fenced code blocks (thought & answer split first)."""
    thought_started, _, thought_inner, answer_text = split_thought_and_answer(response_text)
    leaks: list[str] = []
    if thought_started and thought_inner:
        leaks.extend(_FOREIGN_SCRIPT_RE.findall(strip_fenced_code(thought_inner)))
    if answer_text:
        leaks.extend(_FOREIGN_SCRIPT_RE.findall(strip_fenced_code(answer_text)))
    return len(leaks), leaks


def count_korean_answer_chars(answer_text: str) -> int:
    """Count Hangul syllables in answer prose outside fenced and inline code spans."""
    if not answer_text:
        return 0
    prose = strip_fenced_code(answer_text)
    if "```" in prose:
        prose = prose.split("```", 1)[0]
    prose = _INLINE_CODE_RE.sub(" ", prose)
    return len(_HANGUL_RE.findall(prose))


def parse_main_chat_output(stdout_text: str) -> tuple[str, MainChatTelemetry]:
    """Separate generated response body from `main_chat` telemetry & `[gen_ids: ...]` trailer lines."""
    tel = MainChatTelemetry()
    lines = stdout_text.splitlines()
    body_lines: list[str] = []

    for line in lines:
        m_tel = _TELEMETRY_RE.search(line)
        if m_tel:
            tel.prefill_tps = float(m_tel.group(1))
            tel.prefill_tokens = int(m_tel.group(2))
            tel.decode_tps = float(m_tel.group(3))
            tel.decode_tokens = int(m_tel.group(4))
            tel.hot_lm_hit = float(m_tel.group(5))
            tel.l3_state_mib = float(m_tel.group(6))
            continue
        m_ids = _GEN_IDS_RE.search(line)
        if m_ids:
            raw_ids = [s.strip() for s in m_ids.group(1).split(",") if s.strip()]
            tel.gen_ids = [int(x) for x in raw_ids]
            continue
        body_lines.append(line)

    response_text = "\n".join(body_lines).strip()
    return response_text, tel


def score_response(
    response_text: str,
    *,
    qid: str = "Q?",
    name: str = "custom",
    track_key: str = "generic",
    sys_prompt_mode: str = "generic",
    telemetry: MainChatTelemetry | None = None,
    max_tokens: int = 1024,
    eos_token_ids: set[int] | None = None,
    tokenizer: Any | None = None,
    min_korean_chars: int = 20,
) -> ResponseScore:
    """Compute all 6 quantitative evaluation metrics on a single model response."""
    tel = telemetry if telemetry is not None else MainChatTelemetry()
    resolved_eos = eos_token_ids if eos_token_ids is not None else {0, 2}

    if tel.gen_ids is not None and len(tel.gen_ids) > 0:
        eos_stopped = tel.gen_ids[-1] in resolved_eos
    elif tel.decode_tokens > 0:
        eos_stopped = tel.decode_tokens < max_tokens
    else:
        eos_stopped = False

    thought_started, thought_closed, thought_inner, answer_text = split_thought_and_answer(response_text)
    if thought_started and thought_inner:
        if tokenizer is not None:
            thought_tokens = len(tokenizer.encode(thought_inner, add_special_tokens=False).ids)
        else:
            thought_tokens = len(re.findall(r"\S+", thought_inner))
    else:
        thought_tokens = 0

    korean_chars = count_korean_answer_chars(answer_text)
    has_korean_answer = korean_chars >= min_korean_chars

    loop_collapsed, max_5g, rep_5g = detect_5gram_loop(response_text, n=5, min_repeats=4, min_word_tokens=2)
    foreign_cnt, foreign_chars = count_foreign_leak(response_text)

    return ResponseScore(
        qid=qid,
        name=name,
        track_key=track_key,
        sys_prompt_mode=sys_prompt_mode,
        eos_stopped=eos_stopped,
        thought_started=thought_started,
        thought_closed=thought_closed,
        thought_tokens=thought_tokens,
        has_korean_answer=has_korean_answer,
        korean_answer_chars=korean_chars,
        loop_collapsed=loop_collapsed,
        max_5gram_repeats=max_5g,
        repeated_5gram=rep_5g,
        foreign_leak=foreign_cnt,
        foreign_leak_chars=foreign_chars[:12],
        prefill_tps=tel.prefill_tps,
        prefill_tokens=tel.prefill_tokens,
        decode_tps=tel.decode_tps,
        decode_tokens=tel.decode_tokens,
        hot_lm_hit=tel.hot_lm_hit,
        l3_state_mib=tel.l3_state_mib,
        response_text=response_text,
    )


def format_markdown_table(scores: list[ResponseScore]) -> str:
    """Render per-question metrics and aggregate summary as a GitHub-flavored Markdown table."""
    header = (
        "| QID | Task | EOS | Thought Closed (tok) | Korean >=20 (chars) | "
        "Loop (5g>=4) | Foreign | Prefill tok/s | Decode tok/s | Hot LM % |"
    )
    sep = "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: |"
    rows = [header, sep]

    for s in scores:
        eos_s = "YES" if s.eos_stopped else "NO"
        if not s.thought_started:
            th_s = "N/A (0)"
        elif s.thought_closed:
            th_s = f"YES ({s.thought_tokens})"
        else:
            th_s = f"NO ({s.thought_tokens})"
        ko_s = f"{'YES' if s.has_korean_answer else 'NO'} ({s.korean_answer_chars})"
        loop_s = f"{'YES' if s.loop_collapsed else 'NO'} ({s.max_5gram_repeats})"
        for_s = str(s.foreign_leak)
        rows.append(
            f"| {s.qid} | {s.name} | {eos_s} | {th_s} | {ko_s} | {loop_s} | {for_s} | "
            f"{s.prefill_tps:.1f} | {s.decode_tps:.1f} | {s.hot_lm_hit:.1f}% |"
        )

    n = max(len(scores), 1)
    eos_cnt = sum(1 for s in scores if s.eos_stopped)
    th_started = [s for s in scores if s.thought_started]
    th_closed_cnt = sum(1 for s in th_started if s.thought_closed)
    ko_cnt = sum(1 for s in scores if s.has_korean_answer)
    loop_cnt = sum(1 for s in scores if s.loop_collapsed)
    foreign_total = sum(s.foreign_leak for s in scores)
    avg_pre = sum(s.prefill_tps for s in scores) / n
    avg_dec = sum(s.decode_tps for s in scores) / n
    avg_hot = sum(s.hot_lm_hit for s in scores) / n
    avg_th_tok = (sum(s.thought_tokens for s in th_started) / len(th_started)) if th_started else 0.0

    rows.append(
        f"| **SUM/AVG** | **{len(scores)}Q ({scores[0].sys_prompt_mode if scores else '-'})** | "
        f"**{eos_cnt}/{len(scores)}** | **{th_closed_cnt}/{len(th_started)} (avg {avg_th_tok:.0f})** | "
        f"**{ko_cnt}/{len(scores)}** | **{loop_cnt}/{len(scores)}** | **{foreign_total}** | "
        f"**{avg_pre:.1f}** | **{avg_dec:.1f}** | **{avg_hot:.1f}%** |"
    )
    return "\n".join(rows)


def run_main_chat_question(
    *,
    main_chat_bin: Path,
    model_path: Path,
    vocab_bin: Path,
    question: EvalQuestion,
    sys_prompt_mode: str,
    max_tokens: int = 1024,
    temp: float = 0.6,
    top_p: float = 0.9,
    rep_penalty: float = 1.1,
    seed: int = 42,
    dispatch: str | None = None,
    lm_mode: str | None = None,
    prefetch: str | None = None,
    greedy: bool = False,
    eos_token_ids: set[int] | None = None,
    tokenizer: Any | None = None,
) -> ResponseScore:
    sys_prompt = resolve_system_prompt(question, sys_prompt_mode)
    chatml = build_chatml_prompt(sys_prompt, question.prompt)

    cmd = [
        str(main_chat_bin),
        "--model", str(model_path),
        "--tokenizer", str(vocab_bin),
        "--max-tokens", str(max_tokens),
        "--temp", str(temp),
        "--top-p", str(top_p),
        "--rep-penalty", str(rep_penalty),
        "--seed", str(seed),
        "--print-ids",
        "--quiet",
        "--prompt", chatml,
    ]
    if dispatch:
        cmd.extend(["--dispatch", dispatch])
    if lm_mode:
        cmd.extend(["--lm-mode", lm_mode])
    if prefetch:
        cmd.extend(["--prefetch", prefetch])
    if greedy:
        cmd.append("--greedy")

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"main_chat failed on {question.qid} (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    response_text, tel = parse_main_chat_output(proc.stdout)
    return score_response(
        response_text,
        qid=question.qid,
        name=question.name,
        track_key=question.track_key,
        sys_prompt_mode=sys_prompt_mode,
        telemetry=tel,
        max_tokens=max_tokens,
        eos_token_ids=eos_token_ids,
        tokenizer=tokenizer,
    )


def score_existing_eval_log(
    log_path: Path,
    max_tokens: int = 256,
    sys_prompt_mode: str = "generic",
    tokenizer: Any | None = None,
) -> list[ResponseScore]:
    """Parse and score an archived `eval_10q.txt` log file without invoking `main_chat`."""
    raw = log_path.read_text(encoding="utf-8")
    blocks = raw.split("=" * 72)
    q_by_id = {q.qid: q for q in EVAL_QUESTIONS_10Q}
    scores: list[ResponseScore] = []

    for blk in blocks:
        blk = blk.strip()
        if not blk.startswith("[Q"):
            continue
        parts = blk.split("-" * 72, 1)
        if len(parts) != 2:
            continue
        hdr_line = parts[0].strip().splitlines()[0]
        m = re.match(r"\[(Q\d+)\]\s*\(([^)]+)\)", hdr_line)
        qid = m.group(1) if m else f"Q{len(scores) + 1}"
        qname = m.group(2) if m else "unknown"
        q_meta = q_by_id.get(qid)
        track_key = q_meta.track_key if q_meta is not None else "generic"

        resp_text, tel = parse_main_chat_output(parts[1])
        scores.append(
            score_response(
                resp_text,
                qid=qid,
                name=qname,
                track_key=track_key,
                sys_prompt_mode=sys_prompt_mode,
                telemetry=tel,
                max_tokens=max_tokens,
                tokenizer=tokenizer,
            )
        )
    return scores


def _load_optional_tokenizer(tok_json_path: Path | None) -> tuple[Any | None, set[int]]:
    eos_ids = {0, 2}
    if tok_json_path is None or not tok_json_path.exists():
        return None, eos_ids
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tok_json_path))
    found_eos: set[int] = set()
    for sp in ("<|endoftext|>", "<|im_end|>", "[|endofturn|]", "</s>"):
        tid = tok.token_to_id(sp)
        if tid is not None:
            found_eos.add(int(tid))
    return tok, (found_eos if found_eos else eos_ids)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="TritLine Automated 10-Question Live Chat Evaluation Harness.")
    p.add_argument("--main-chat", type=Path, default=DEFAULT_MAIN_CHAT)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--tokenizer", type=Path, default=DEFAULT_VOCAB_BIN, help="TVOC0001 vocab.bin for main_chat.")
    p.add_argument("--tokenizer-json", type=Path, default=DEFAULT_TOK_JSON, help="Optional pruned_tokenizer.json for exact thought token counting.")
    p.add_argument("--sys-prompt-mode", type=str, default="generic", choices=["generic", "track"])
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--temp", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--rep-penalty", type=float, default=1.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dispatch", type=str, default=None)
    p.add_argument("--lm-mode", type=str, default=None)
    p.add_argument("--prefetch", type=str, default=None)
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--questions", type=str, default=None, help="Optional comma-separated subset e.g. Q1,Q2,Q3.")
    p.add_argument("--score-log", type=Path, default=None, help="Score an existing eval_10q.txt log instead of invoking main_chat.")
    p.add_argument("--out-json", type=Path, default=None, help="Optional JSON output path for full scores & raw responses.")
    p.add_argument("--out-md", type=Path, default=None, help="Optional Markdown report output path.")
    p.add_argument("--raw-log", type=Path, default=None, help="Optional plain-text full generation log path.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    tok, eos_ids = _load_optional_tokenizer(args.tokenizer_json)

    if args.score_log is not None:
        scores = score_existing_eval_log(
            args.score_log,
            max_tokens=args.max_tokens,
            sys_prompt_mode=args.sys_prompt_mode,
            tokenizer=tok,
        )
    else:
        if not args.main_chat.exists():
            raise FileNotFoundError(f"main_chat binary not found: {args.main_chat}")
        if not args.model.exists():
            raise FileNotFoundError(f"Model .trit file not found: {args.model}")
        if not args.tokenizer.exists():
            raise FileNotFoundError(f"Tokenizer vocab.bin not found: {args.tokenizer}")

        selected = list(EVAL_QUESTIONS_10Q)
        if args.questions:
            wanted = {q.strip().upper() for q in args.questions.split(",") if q.strip()}
            selected = [q for q in selected if q.qid in wanted]

        scores = []
        raw_sections: list[str] = []
        for q in selected:
            sc = run_main_chat_question(
                main_chat_bin=args.main_chat,
                model_path=args.model,
                vocab_bin=args.tokenizer,
                question=q,
                sys_prompt_mode=args.sys_prompt_mode,
                max_tokens=args.max_tokens,
                temp=args.temp,
                top_p=args.top_p,
                rep_penalty=args.rep_penalty,
                seed=args.seed,
                dispatch=args.dispatch,
                lm_mode=args.lm_mode,
                prefetch=args.prefetch,
                greedy=args.greedy,
                eos_token_ids=eos_ids,
                tokenizer=tok,
            )
            scores.append(sc)
            raw_sections.append(
                f"{'=' * 72}\n"
                f"[{q.qid}] ({q.name} | mode={args.sys_prompt_mode}) {q.prompt}\n"
                f"{'-' * 72}\n"
                f"{sc.response_text}\n"
                f"[prefill: {sc.prefill_tps:.1f} tok/s ({sc.prefill_tokens} tok) | "
                f"decode: {sc.decode_tps:.1f} tok/s ({sc.decode_tokens} tok) | "
                f"hot_lm_hit: {sc.hot_lm_hit:.1f}% | l3_state: {sc.l3_state_mib:.2f} MiB]\n"
            )

        if args.raw_log is not None:
            args.raw_log.parent.mkdir(parents=True, exist_ok=True)
            args.raw_log.write_text("\n".join(raw_sections), encoding="utf-8")

    md_table = format_markdown_table(scores)
    print(md_table)

    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md_table + "\n", encoding="utf-8")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "sys_prompt_mode": args.sys_prompt_mode,
            "max_tokens": args.max_tokens,
            "temp": args.temp,
            "top_p": args.top_p,
            "rep_penalty": args.rep_penalty,
            "seed": args.seed,
            "model": str(args.model),
            "results": [s.to_dict() for s in scores],
        }
        args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
