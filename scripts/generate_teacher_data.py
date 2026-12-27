#!/usr/bin/env python3
"""RTX 3090 Offline Teacher Data Extractor (OpenAI-Compatible Async Batch Client + 255H --mock).

Connects to a local OpenAI-compatible inference server (`llama-server`, `vllm`, `sglang`)
via `/v1/chat/completions` and asynchronously extracts JSONL datasets across 3 tracks:

  1. `--track ko_exaone45`: `EXAONE 4.5 33B` Korean daily chat, technical explanation,
     summarization, and `<think>...</think>` step-by-step reasoning samples.
  2. `--track en_gre_qwen3`: `Qwen3 32B` Transfer/GRE text completion, sentence
     equivalence, and logical reading items with Korean+English explanations and
     structured vocabulary/synonym/nuance pairs (JSON output enforced).
  3. `--track code_future`: Extensible stub for future C / SystemVerilog / Verilog RTL
     teacher synthesis.

Production reliability features:
- Zero extra third-party async HTTP dependencies (uses stdlib `asyncio` + `requests.Session`
  via thread pool, with stdlib `urllib.request` fallback).
- Exact Resume from existing JSONL (`sample_id` deduplication, resilient to truncated tail lines).
- Exponential backoff retries + per-request timeout + `response_format` graceful fallback.
- Real-time progress, error count, ETA, and live `tok/s` telemetry logging.
- Deterministic `--mock` mode (with optional `--mock-bad-ratio` defect injection) for
  offline 255H End-to-End pipeline verification.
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


DEFAULT_TRACK_MODELS: dict[str, str] = {
    "ko_exaone45": "LGAI-EXAONE/EXAONE-4.5-33B",
    "en_gre_qwen3": "Qwen/Qwen3-32B",
    "code_future": "Qwen/Qwen2.5-Coder-32B-Instruct",
}


# ---------------------------------------------------------------------------
# Track 1 (`ko_exaone45`) Topic Seeds & Rich Offline Mock Bank
# ---------------------------------------------------------------------------

KO_SYSTEM_PROMPTS: dict[str, str] = {
    "daily_chat": (
        "당신은 친절하고 명료한 한국어 AI 어시스턴트입니다. 사용자의 일상적인 질문에 "
        "공감하면서도 실용적이고 구체적인 조언을 자연스러운 한국어로 답하세요."
    ),
    "tech_explain": (
        "당신은 컴퓨터 구조, 인공지능, 소프트웨어 공학 전문가입니다. 복잡한 기술 개념을 "
        "정확한 용어와 직관적인 비유, 핵심 요점으로 나누어 한국어로 설명하세요."
    ),
    "summarization": (
        "당신은 한국어 문서 요약 전문가입니다. 주어진 본문의 핵심 사실을 왜곡 없이 "
        "3줄 핵심 요약과 주요 시사점으로 간결하게 정리하세요."
    ),
    "thinking_reasoning": (
        "당신은 논리적·수학적 단계별 추론 전문가입니다. 반드시 <think>...</think> 블록 안에 "
        "검산과 단계별 사고 과정을 먼저 전개한 뒤, 명확한 최종 답변을 한국어로 제시하세요."
    ),
}

KO_SEED_TASKS: list[dict[str, str]] = [
    {
        "subtask": "daily_chat",
        "topic": "직장인 저녁 공부 루틴",
        "user": "퇴근 후 매일 1시간씩 영어와 전공 공부를 꾸준히 이어가고 싶은데 작심삼일이 되곤 합니다. 현실적인 루틴 설계 팁을 알려주세요.",
        "mock_thinking": "",
        "mock_answer": (
            "퇴근 후에는 이미 의지력이 소진된 상태라 거창한 계획보다 진입 장벽을 낮추는 설계가 핵심입니다.\n\n"
            "1. **15분 착수 규칙**: 처음부터 1시간을 목표로 잡지 말고, 책상에 앉아 단어 10개만 본다는 최소 기준으로 시작하세요.\n"
            "2. **시간대 분리**: 피로도가 높은 날에는 듣기·단어 복습처럼 인지 부하가 낮은 과제를 배치하고, 컨디션이 좋은 요일에 독해·문제 풀이를 집중하세요.\n"
            "3. **환경 트리거 고정**: 씻고 따뜻한 차를 마신 직후 바로 교재를 펼치는 식으로 '선행 행동 → 공부' 연결 고리를 만들면 고민하는 에너지가 줄어듭니다."
        ),
    },
    {
        "subtask": "tech_explain",
        "topic": "CPU L3 캐시 지역성과 메모리 대역폭",
        "user": "온디바이스 LLM 추론에서 FLOPs보다 메모리 대역폭과 L3 캐시 적중률이 왜 더 중요한지 쉽게 설명해 주세요.",
        "mock_thinking": "",
        "mock_answer": (
            "자동회귀(Autoregressive) 디코딩은 토큰을 하나 생성할 때마다 모델 가중치 전체를 메모리에서 "
            "읽어와 단 한 번의 행렬-벡터 곱(GEMV)에 사용합니다. 연산 대비 메모리 접근 비율(Arithmetic Intensity)이 "
            "매우 낮기 때문에 최신 CPU의 벡터 연산기가 놀고 있더라도 DRAM 대역폭 한계에 먼저 부딪힙니다.\n\n"
            "- **DRAM 대역폭 병목**: LPDDR5X 대역폭이 약 100~136 GB/s일 때, 토큰당 100 MiB를 읽으면 이론 상한이 초당 약 1,000토큰 아래로 제한됩니다.\n"
            "- **L3 캐시 상주 효과**: 자주 접근하는 공유 가중치와 KV 상태를 24 MiB L3 캐시 안에 고정하면 DRAM 접근을 건너뛰어 지연 시간을 수 배 줄일 수 있습니다.\n"
            "- **극저비트 양자화**: 1.58비트 삼진(Ternary) 패킹이나 INT4 압축은 전송 바이트 자체를 1/8~1/16로 줄여 실질 디코딩 속도를 직접 끌어올립니다."
        ),
    },
    {
        "subtask": "summarization",
        "topic": "재생에너지 저장장치(ESS)와 전력망 유연성",
        "user": (
            "다음 글을 핵심 3줄로 요약하고 시사점을 정리해 주세요:\n"
            "태양광과 풍력 발전 비중이 빠르게 증가하면서 발전량 변동성을 흡수할 에너지 저장장치(ESS)의 역할이 "
            "필수 인프라로 자리 잡고 있다. 낮 시간대 과잉 생산된 전력을 배터리에 저장했다가 저녁 피크 시간대에 "
            "방전하면 출력 제어로 버려지던 전력을 회수하고 화력 발전소 가동률을 낮출 수 있다. 최근에는 리튬인산철(LFP) "
            "배터리 단가 하락과 AI 기반 수요 예측 기술이 결합하면서 계통 안정화 비용이 크게 절감되는 추세다."
        ),
        "mock_thinking": "",
        "mock_answer": (
            "**핵심 3줄 요약**\n"
            "1. 태양광·풍력 확대에 따른 변동성 대응을 위해 ESS가 전력망의 핵심 인프라로 부상했다.\n"
            "2. ESS는 주간 잉여 전력을 저장해 야간 피크에 공급함으로써 출력 제어 손실과 화력 발전을 줄인다.\n"
            "3. LFP 배터리 가격 하락과 AI 수요 예측의 결합으로 계통 안정화 경제성이 빠르게 개선되고 있다.\n\n"
            "**주요 시사점**: 재생에너지 확대의 병목은 발전 단가보다 '계통 유연성'이며, 하드웨어(ESS)와 소프트웨어(AI 예측)의 동시 최적화가 관건입니다."
        ),
    },
    {
        "subtask": "thinking_reasoning",
        "topic": "왕복 평균 속력과 조화 평균",
        "user": "A 도시에서 B 도시까지 거리가 180km입니다. 갈 때는 시속 90km, 돌아올 때는 시속 60km로 주행했다면 전체 왕복 평균 속력은 시속 몇 km인가요? 단계별로 풀이해 주세요.",
        "mock_thinking": (
            "먼저 갈 때 걸린 시간과 올 때 걸린 시간을 각각 계산하자.\n"
            "- 갈 때 시간: 180km / 90km/h = 2시간.\n"
            "- 올 때 시간: 180km / 60km/h = 3시간.\n"
            "- 왕복 총 거리: 180 + 180 = 360km.\n"
            "- 왕복 총 시간: 2 + 3 = 5시간.\n"
            "- 평균 속력 = 총 거리 / 총 시간 = 360 / 5 = 72km/h.\n"
            "검산: 조화평균 공식 2*v1*v2/(v1+v2) = 2*90*60/(90+60) = 10800/150 = 72. 정확히 일치한다."
        ),
        "mock_answer": (
            "전체 왕복 평균 속력은 **시속 72km**입니다.\n\n"
            "1. **갈 때 소요 시간**: $180 \\div 90 = 2$시간\n"
            "2. **올 때 소요 시간**: $180 \\div 60 = 3$시간\n"
            "3. **전체 거리 및 시간**: 총 거리 $360\\text{km}$, 총 시간 $5$시간\n"
            "4. **평균 속력**: $360 \\div 5 = 72\\text{km/h}$ (단순 산술평균 75km/h가 아니라 조화평균이 적용됩니다.)"
        ),
    },
    {
        "subtask": "daily_chat",
        "topic": "발표 긴장 완화 및 구조화",
        "user": "다음 주에 팀 전체 앞에서 기술 발표를 10분 동안 맡게 되었는데, 말이 빨라지고 머리가 하얘질까 봐 걱정됩니다. 어떻게 준비하면 좋을까요?",
        "mock_thinking": "",
        "mock_answer": (
            "발표에서 긴장을 줄이는 가장 확실한 방법은 대본을 통째로 외우는 대신 **슬라이드당 핵심 메시지 1개**만 구조화하는 것입니다.\n\n"
            "- **첫 30초 오프닝 고정**: 도입부 두 문장만 자연스럽게 입에 익혀 두면 초반 떨림이 빠르게 가라앉습니다.\n"
            "- **3단 구조(문제 → 해법 → 검증 수치)**: 흐름이 단순할수록 중간에 단어가 막혀도 다음 문장으로 자연스럽게 넘어갈 수 있습니다.\n"
            "- **타이머 리허설 2회**: 실제로 소리 내어 8분 30초 분량으로 맞춰 두면 현장에서 말이 빨라지지 않고 숨 고를 여유가 생깁니다."
        ),
    },
    {
        "subtask": "tech_explain",
        "topic": "가상 메모리 TLB와 Huge Page",
        "user": "리눅스에서 2MB Huge Page를 사용하면 대용량 메모리 워크로드 성능이 빨라지는 이유를 TLB 관점에서 설명해 주세요.",
        "mock_thinking": "",
        "mock_answer": (
            "CPU가 가상 주소를 물리 주소로 변환할 때 매번 4단계 페이지 테이블을 메모리에서 조회하면 큰 지연이 발생합니다. "
            "이를 가속하는 고속 캐시가 **TLB(Translation Lookaside Buffer)**입니다.\n\n"
            "- 기본 **4KB 페이지**로 512MB 메모리(예: PKM 테이블)를 매핑하려면 131,072개의 페이지 엔트리가 필요해 L2 TLB(수천 엔트리)에서 빈번한 TLB 미스가 발생합니다.\n"
            "- **2MB Huge Page**를 쓰면 동일 512MB를 단 256개 엔트리로 커버할 수 있어 TLB 적중률이 극대화되고 페이지 테이블 워크(Page Walk) 오버헤드가 사라집니다."
        ),
    },
    {
        "subtask": "summarization",
        "topic": "오픈소스 공급망 보안과 SBOM",
        "user": (
            "다음 내용을 요약해 주세요:\n"
            "현대 소프트웨어의 80% 이상이 오픈소스 라이브러리에 의존하면서, 하위 의존성 패키지에 악성 코드가 "
            "삽입되는 공급망 공격이 급증하고 있다. 이에 대응해 각국 공공기관과 대기업은 소프트웨어 자재명세서(SBOM) "
            "제출을 의무화하고, 빌드 파이프라인에서 서명 검증과 재현 가능 빌드를 도입해 취약점 영향 범위를 수 분 내에 "
            "추적하는 체계를 구축하고 있다."
        ),
        "mock_thinking": "",
        "mock_answer": (
            "**핵심 3줄 요약**\n"
            "1. 오픈소스 의존도가 80%를 넘어서며 하위 패키지를 노린 소프트웨어 공급망 공격이 급증하고 있다.\n"
            "2. 공공·민간 분야에서는 의존성 투명성을 확보하기 위해 SBOM 제출 의무화를 확산 중이다.\n"
            "3. 서명 검증과 재현 가능 빌드를 결합해 취약점 발생 시 영향 범위를 신속히 추적하는 방향으로 진화하고 있다."
        ),
    },
    {
        "subtask": "thinking_reasoning",
        "topic": "확률 조건부 계산 (검사 정확도)",
        "user": "어떤 부품의 불량률이 2%이고, 검사 장비는 불량품을 95% 확률로 불량으로 판정하며 정상품도 5% 확률로 오탐(불량 판정)합니다. 검사 장비가 불량으로 판정한 부품이 실제로 불량일 확률은 약 몇 %인가요?",
        "mock_thinking": (
            "베이즈 정리를 적용하자. 전체 부품 10,000개를 가정하면 계산이 직관적이다.\n"
            "- 실제 불량품: 10,000 * 0.02 = 200개.\n"
            "  - 이 중 불량 판정(진양성): 200 * 0.95 = 190개.\n"
            "- 실제 정상품: 10,000 - 200 = 9,800개.\n"
            "  - 이 중 불량 판정(위양성): 9,800 * 0.05 = 490개.\n"
            "- 전체 불량 판정 개수: 190 + 490 = 680개.\n"
            "- 조건부 확률 P(실제 불량 | 불량 판정) = 190 / 680 = 19 / 68 ≈ 0.27941 -> 약 27.9%.\n"
            "검산: 19 / 68 = 0.2794... 기저율(2%)이 매우 낮기 때문에 95% 민감도라도 양성 예측도는 약 27.9%에 그친다."
        ),
        "mock_answer": (
            "검사 장비가 불량으로 판정한 부품이 실제로 불량일 확률은 **약 27.9% ($\\frac{19}{68}$)**입니다.\n\n"
            "1. 전체 10,000개 중 실제 불량품은 200개이며, 이 중 95%인 **190개**가 불량 판정을 받습니다.\n"
            "2. 정상품 9,800개 중 5%인 **490개**가 오탐으로 불량 판정을 받습니다.\n"
            "3. 따라서 전체 불량 판정 680건 중 실제 불량 비율은 $190 / 680 \\approx 27.94\\%$입니다."
        ),
    },
    {
        "subtask": "tech_explain",
        "topic": "KV 캐시와 선형 어텐션(GLA)의 상태 크기 차이",
        "user": "표준 Transformer의 KV 캐시와 Gated Linear Attention(GLA)의 순환 상태가 긴 문맥에서 어떻게 다르게 증가하는지 비교해 주세요.",
        "mock_thinking": "",
        "mock_answer": (
            "표준 Softmax 어텐션은 과거 모든 토큰의 Key와 Value 벡터를 보관해야 하므로 메모리 사용량과 토큰당 읽기 비용이 "
            "문맥 길이 $L$에 비례해 $O(L)$로 선형 증가합니다. 반면 **GLA(Gated Linear Attention)**는 데이터 의존적 감쇠 게이트로 "
            "고정 크기 행렬 상태 $S_t \\in \\mathbb{R}^{H \\times d_k \\times d_v}$를 매 스텝 갱신하므로 문맥 길이가 길어져도 "
            "메모리 크기가 $O(1)$로 일정합니다. 하이브리드 구조(예: 3:1 GLA+SlidingGQA)는 장거리 압축 효율과 근거리 정밀 검색을 동시에 얻기 위한 설계입니다."
        ),
    },
    {
        "subtask": "thinking_reasoning",
        "topic": "캐시 예산 및 2단계 lm_head 기대 대역폭 계산",
        "user": "전체 어휘 행렬 크기가 96 MiB이고, 상위 4K 핫(Hot) 어휘 행렬이 4 MiB일 때 2단계 조기 종료(Early Exit) 적중률이 85%라면 토큰당 기대 메모리 읽기량은 몇 MiB이며, 전체 읽기 대비 몇 % 절감되나요?",
        "mock_thinking": (
            "2단계 lm_head에서:\n"
            "- 적중 시(85%): Hot 파티션 4 MiB만 읽는다.\n"
            "- 미스 시(15%): Hot 4 MiB + Cold (96 - 4) = 92 MiB = 총 96 MiB를 읽는다 (또는 Hot이 INT4 4 MiB이고 Cold가 INT8 88 MiB라면 92 MiB; 여기선 문제 조건 그대로 Full=96, Hot=4로 계산: Cold = 96 - 4 = 92, 미스 시 4 + 92 = 96).\n"
            "- 기대 읽기량 = 4 + 0.15 * 92 = 4 + 13.8 = 17.8 MiB.\n"
            "  (확인: 0.85 * 4 + 0.15 * 96 = 3.4 + 14.4 = 17.8 MiB.)\n"
            "- 절감률 = (96 - 17.8) / 96 = 78.2 / 96 ≈ 81.458% -> 약 81.5%."
        ),
        "mock_answer": (
            "토큰당 기대 메모리 읽기량은 **17.8 MiB**이며, 전체 행렬 읽기(96 MiB) 대비 **약 81.5% 절감**됩니다.\n\n"
            "- 적중 시(85%): $4\\text{ MiB}$\n"
            "- 미스 시(15%): $96\\text{ MiB}$ (Hot $4\\text{ MiB}$ + Cold $92\\text{ MiB}$)\n"
            "- 기대 읽기량: $0.85 \\times 4 + 0.15 \\times 96 = 3.4 + 14.4 = 17.8\\text{ MiB}$\n"
            "- 절감률: $(96 - 17.8) / 96 \\approx 81.46\\%$"
        ),
    },
    {
        "subtask": "daily_chat",
        "topic": "코드 리뷰 커뮤니케이션 원칙",
        "user": "동료의 PR을 코드 리뷰할 때 불필요한 감정 소모를 줄이면서 코드 품질을 높이는 리뷰 문구 작성법을 알려주세요.",
        "mock_thinking": "",
        "mock_answer": (
            "좋은 코드 리뷰는 '작성자'가 아니라 '코드의 동작과 트레이드오프'에 초점을 맞춥니다.\n\n"
            "1. **중요도 태그 명시**: `[Nit]`(취향·스타일), `[Suggestion]`(개선 제안), `[Blocker]`(버그·보안)를 구분하면 우선순위가 명확해집니다.\n"
            "2. **이유와 대안 동시 제시**: '이 함수가 복잡합니다' 대신 '분기 중첩이 4단계라 경계 조건 추적이 어렵습니다. early return으로 나누면 어떨까요?'처럼 제안하세요.\n"
            "3. **잘 작성된 부분 언급**: 깔끔한 테스트나 가독성 좋은 리팩터링을 한 줄 칭찬하면 팀 전체의 리뷰 문화가 건강해집니다."
        ),
    },
    {
        "subtask": "summarization",
        "topic": "지식 증류와 도메인 특화 소형 모델",
        "user": (
            "다음 문단을 요약해 주세요:\n"
            "초거대 모델을 모든 요청에 직접 호출하는 방식은 추론 비용과 응답 지연 측면에서 비효율적이다. "
            "최근에는 30B급 이상 선생 모델로부터 고품질 추론 데이터와 구조화된 해설을 오프라인으로 추출한 뒤, "
            "엄격한 자동 검수 파이프라인으로 오류와 중복을 걸러내 1B~3B급 온디바이스 학생 모델에 증류하는 전략이 "
            "주목받고 있다. 데이터 품질이 보장될 경우 소형 모델도 특정 도메인에서 대형 모델에 근접한 정확도를 달성한다."
        ),
        "mock_thinking": "",
        "mock_answer": (
            "**핵심 3줄 요약**\n"
            "1. 초거대 모델의 높은 추론 비용·지연을 해결하기 위해 소형 온디바이스 모델로의 지식 증류가 확산 중이다.\n"
            "2. 30B급 선생 모델에서 오프라인으로 데이터를 추출하고 자동 검수로 불량·중복 샘플을 정제하는 과정이 핵심이다.\n"
            "3. 고품질 정제 데이터로 학습하면 1B~3B급 소형 모델도 특화 도메인에서 대형 모델에 근접한 성능을 낼 수 있다."
        ),
    },
]

# ---------------------------------------------------------------------------
# Track 2 (`en_gre_qwen3`) Curated High-Quality GRE/Transfer Item Bank
# (24 completely distinct items so mock runs have realistic diversity & zero false dups)
# ---------------------------------------------------------------------------

GRE_SYSTEM_PROMPT = (
    "You are an expert Transfer-English and GRE test writer and bilingual (Korean/English) instructor. "
    "Generate ONE original, rigorous GRE/Transfer question strictly as a single valid JSON object with keys: "
    "question_type ('text_completion' | 'sentence_equivalence' | 'logical_reading'), "
    "passage (string, may be empty for short single-sentence text_completion), "
    "question (string), "
    "choices (array of 4 or 5 distinct strings prefixed with 'A. ', 'B. ', ...), "
    "answer_index (integer 0..len(choices)-1), "
    "answer_letter (string 'A'..'E' matching answer_index), "
    "explanation_ko (detailed Korean explanation >= 80 chars), "
    "explanation_en (detailed English explanation >= 80 chars), "
    "vocab_pairs (array of 2-3 objects with keys: word, pos, korean_gloss, synonyms, antonyms, nuance_note, example_sentence). "
    "Output ONLY raw JSON without markdown fences."
)

GRE_MOCK_BANK: list[dict[str, Any]] = [
    {
        "question_type": "text_completion",
        "passage": "",
        "question": (
            "Although the biographer's narrative was widely praised for its exhaustive archival research, "
            "several historians complained that its dense footnotes tended to _______ rather than illuminate "
            "the central political controversy of the era."
        ),
        "choices": ["A. obfuscate", "B. corroborate", "C. elucidate", "D. vindicate", "E. expedite"],
        "answer_index": 0,
        "answer_letter": "A",
        "explanation_ko": (
            "'rather than illuminate(명쾌하게 밝히기보다는)'라는 대조 구조가 결정적 단서입니다. "
            "따라서 빈칸에는 '모호하게 만들다, 혼란스럽게 하다'라는 뜻의 obfuscate(A)가 들어가야 문맥이 정확히 성립합니다. "
            "elucidate(명확히 설명하다)와 corroborate(입증하다)는 illuminate와 같은 방향이므로 오답입니다."
        ),
        "explanation_en": (
            "The contrast marker 'rather than illuminate' requires a verb meaning to make unclear or obscure. "
            "'Obfuscate' (A) directly opposes 'illuminate', whereas 'elucidate' and 'corroborate' reinforce clarity or support."
        ),
        "vocab_pairs": [
            {
                "word": "obfuscate",
                "pos": "v",
                "korean_gloss": "모호하게 만들다, 혼란스럽게 하다",
                "synonyms": ["obscure", "muddy", "befuddle"],
                "antonyms": ["illuminate", "elucidate", "clarify"],
                "nuance_note": "implies making an issue unnecessarily complex or unclear, often through jargon or excessive detail",
                "example_sentence": "Technical jargon should never be used to obfuscate simple empirical findings.",
            },
            {
                "word": "elucidate",
                "pos": "v",
                "korean_gloss": "명확히 설명하다, 해명하다",
                "synonyms": ["clarify", "explicate", "illuminate"],
                "antonyms": ["obfuscate", "confound"],
                "nuance_note": "formal academic verb emphasizing bringing light and logical clarity to a difficult topic",
                "example_sentence": "The appendix helps elucidate the mathematical assumptions behind the theorem.",
            },
        ],
    },
    {
        "question_type": "text_completion",
        "passage": "",
        "question": (
            "Far from being a _______ follower of departmental orthodoxy, the young physicist openly "
            "questioned foundational assumptions that senior faculty had treated as settled for decades."
        ),
        "choices": ["A. recalcitrant", "B. compliant", "C. contentious", "D. capricious", "E. mercurial"],
        "answer_index": 1,
        "answer_letter": "B",
        "explanation_ko": (
            "'Far from being ~(결코 ~와는 거리가 먼)' 구문은 뒤 절의 내용('공개적으로 기존 가설에 의문을 제기했다')과 "
            "정반대 성향을 요구합니다. 따라서 기존 권위에 순응하는 추종자를 뜻하는 compliant(B)가 정답입니다. "
            "recalcitrant(완강히 저항하는)와 contentious(논쟁적인)는 반항적 태도를 나타내므로 반대입니다."
        ),
        "explanation_en": (
            "'Far from being' sets up a sharp contrast with openly questioning long-settled assumptions. "
            "Thus the blank must describe an obedient, yielding follower—'compliant' (B)—rather than a defiant or unpredictable figure."
        ),
        "vocab_pairs": [
            {
                "word": "recalcitrant",
                "pos": "adj",
                "korean_gloss": "완강히 저항하는, 다루기 힘든",
                "synonyms": ["obstinate", "intractable", "unruly"],
                "antonyms": ["compliant", "tractable", "amenable"],
                "nuance_note": "specifically highlights stubborn resistance to authority, regulation, or guidance",
                "example_sentence": "Negotiators struggled to persuade a recalcitrant minority to accept the compromise.",
            },
            {
                "word": "compliant",
                "pos": "adj",
                "korean_gloss": "순응하는, 규정을 따르는",
                "synonyms": ["acquiescent", "tractable", "obedient"],
                "antonyms": ["recalcitrant", "defiant"],
                "nuance_note": "can be neutral in regulatory contexts or mildly critical when implying uncritical conformity",
                "example_sentence": "An independent auditor should never become overly compliant toward corporate executives.",
            },
        ],
    },
    {
        "question_type": "sentence_equivalence",
        "passage": "",
        "question": (
            "Because seasonal blooms in the arid plateau last only a few days after rare spring rains, "
            "botanists must time their field surveys carefully to document such _______ ecosystems."
        ),
        "choices": ["A. perennial", "B. ephemeral", "C. entrenched", "D. prodigious", "E. immutable"],
        "answer_index": 1,
        "answer_letter": "B",
        "explanation_ko": (
            "'last only a few days(며칠밖에 지속되지 않는다)'라는 인과 단서('Because')가 빈칸의 의미를 직접 정의합니다. "
            "'단명하는, 일시적인'을 뜻하는 ephemeral(B)이 정답이며, perennial(다년생의/영속적인)과 immutable(불변의)은 반의어입니다."
        ),
        "explanation_en": (
            "The causal clause 'Because seasonal blooms ... last only a few days' directly defines the blank as short-lived. "
            "'Ephemeral' (B) precisely captures fleeting duration, contrasting with 'perennial' and 'immutable'."
        ),
        "vocab_pairs": [
            {
                "word": "ephemeral",
                "pos": "adj",
                "korean_gloss": "수명이 짧은, 덧없는, 일시적인",
                "synonyms": ["transient", "fleeting", "evanescent"],
                "antonyms": ["perennial", "enduring", "immutable"],
                "nuance_note": "often applied to natural phenomena, trends, or pleasures that vanish rapidly",
                "example_sentence": "Social media fame frequently proves ephemeral compared with durable scholarly achievement.",
            },
            {
                "word": "immutable",
                "pos": "adj",
                "korean_gloss": "불변의, 변경할 수 없는",
                "synonyms": ["unchanging", "invariable", "permanent"],
                "antonyms": ["mutable", "ephemeral", "volatile"],
                "nuance_note": "conveys absolute impossibility of alteration, common in law, philosophy, and computer science",
                "example_sentence": "The protocol stores audit logs in an immutable append-only ledger.",
            },
        ],
    },
    {
        "question_type": "logical_reading",
        "passage": (
            "Municipal planners recently replaced four-way traffic signals with roundabouts at twelve busy "
            "intersections. Over the next two years, severe collision injuries fell by 42 percent, even though "
            "overall vehicle volume rose by 11 percent. Critics nevertheless argue that roundabouts confuse "
            "unfamiliar drivers and should be halted until driver education courses are expanded."
        ),
        "question": "Which of the following, if true, most effectively weakens the critics' recommendation?",
        "choices": [
            "A. Roundabouts cost slightly more to landscape annually than signalized intersections.",
            "B. Nearly all minor confusion incidents occurred in the first three weeks and vanished without causing injuries.",
            "C. Neighboring cities have not yet completed feasibility studies on replacing highway ramps.",
            "D. Older drivers reported preferring familiar traffic lights in an informal neighborhood poll.",
        ],
        "answer_index": 1,
        "answer_letter": "B",
        "explanation_ko": (
            "비판론자의 핵심 근거는 '익숙하지 않은 운전자에게 혼란을 주므로 교육 확대 전까지 중단해야 한다'는 점입니다. "
            "선택지 B는 그 혼란이 초기 3주에만 국한되었고 부상 없이 자연스럽게 해소되었음을 보여 주어, "
            "별도 교육 확대나 설치 중단의 필요성을 직접 약화시킵니다."
        ),
        "explanation_en": (
            "The critics rely on the premise that driver confusion justifies halting roundabout construction pending formal education. "
            "Choice B directly undermines this premise by showing that confusion was brief, self-correcting, and injury-free."
        ),
        "vocab_pairs": [
            {
                "word": "undermine",
                "pos": "v",
                "korean_gloss": "약화시키다, 기반을 흔들다",
                "synonyms": ["weaken", "subvert", "erode"],
                "antonyms": ["bolster", "corroborate", "fortify"],
                "nuance_note": "in GRE logical reasoning, means attacking a hidden assumption or evidentiary pillar of an argument",
                "example_sentence": "Controlled clinical trials can quickly undermine claims based solely on anecdotal reports.",
            },
            {
                "word": "feasibility",
                "pos": "n",
                "korean_gloss": "실현 가능성, 타당성",
                "synonyms": ["viability", "practicability"],
                "antonyms": ["impracticability", "impossibility"],
                "nuance_note": "evaluates whether a proposal can realistically succeed given technical and economic constraints",
                "example_sentence": "The engineering committee assessed the thermal feasibility of passive cooling.",
            },
        ],
    },
    {
        "question_type": "text_completion",
        "passage": "",
        "question": (
            "Despite facing relentless questioning from hostile committee members, the witness answered every "
            "inquiry with remarkable _______, never raising her voice or betraying impatience."
        ),
        "choices": ["A. equanimity", "B. acrimony", "C. temerity", "D. cupidity", "E. alacrity"],
        "answer_index": 0,
        "answer_letter": "A",
        "explanation_ko": (
            "'적대적인 위원들의 집요한 추궁에도 불구하고 목소리를 높이거나 조급함을 드러내지 않았다'는 묘사는 "
            "평정심과 침착함을 뜻합니다. 따라서 equanimity(A)가 정확히 부합합니다. acrimony(신랄함/적의), "
            "temerity(무모함), cupidity(탐욕)는 문맥과 반대되거나 무관합니다."
        ),
        "explanation_en": (
            "Maintaining a steady voice and avoiding impatience under hostile interrogation exemplifies mental composure. "
            "'Equanimity' (A) denotes calmness under pressure, whereas 'acrimony' means bitterness and 'temerity' means recklessness."
        ),
        "vocab_pairs": [
            {
                "word": "equanimity",
                "pos": "n",
                "korean_gloss": "평정심, 침착함",
                "synonyms": ["composure", "sangfroid", "poise"],
                "antonyms": ["agitation", "perturbation", "acrimony"],
                "nuance_note": "specifically refers to emotional steadiness during crisis, criticism, or adversity",
                "example_sentence": "She accepted both praise and sharp criticism with the same quiet equanimity.",
            },
            {
                "word": "acrimony",
                "pos": "n",
                "korean_gloss": "신랄함, 격렬한 적의",
                "synonyms": ["bitterness", "rancor", "animosity"],
                "antonyms": ["amity", "cordiality", "equanimity"],
                "nuance_note": "describes harsh, biting ill-feeling in speech or debate",
                "example_sentence": "Years of partisan acrimony stalled even bipartisan infrastructure bills.",
            },
        ],
    },
    {
        "question_type": "text_completion",
        "passage": "",
        "question": (
            "Because the newly uncovered inscription was written in a dialect known to only a handful of "
            "epigraphers, its nuanced allusions remained _______ to general readers without specialist commentary."
        ),
        "choices": ["A. lucid", "B. esoteric", "C. ubiquitous", "D. banal", "E. candid"],
        "answer_index": 1,
        "answer_letter": "B",
        "explanation_ko": (
            "'소수의 비문학자만 아는 방언으로 쓰여 전문가 해설 없이는 일반 독자가 이해하기 어렵다'는 문맥이므로 "
            "'난해한, 소수 전문가만 이해하는'이라는 뜻의 esoteric(B)이 정답입니다. lucid(명쾌한)와 ubiquitous(어디에나 있는)는 반대 의미입니다."
        ),
        "explanation_en": (
            "Knowledge restricted to a handful of specialists and inaccessible to the general public is the exact definition "
            "of 'esoteric' (B). 'Lucid' (clear) and 'banal' (ordinary) directly contradict the context."
        ),
        "vocab_pairs": [
            {
                "word": "esoteric",
                "pos": "adj",
                "korean_gloss": "소수만 이해하는, 난해한, 비전의",
                "synonyms": ["arcane", "recondite", "abstruse"],
                "antonyms": ["exoteric", "accessible", "lucid"],
                "nuance_note": "emphasizes specialized exclusivity rather than merely poor writing",
                "example_sentence": "What began as an esoteric mathematical curiosity now underpins modern cryptography.",
            },
            {
                "word": "recondite",
                "pos": "adj",
                "korean_gloss": "심오하고 난해한, 잘 알려지지 않은",
                "synonyms": ["abstruse", "esoteric", "obscure"],
                "antonyms": ["straightforward", "elementary"],
                "nuance_note": "frequently paired with scholarly treatises, archival debates, or obscure historical points",
                "example_sentence": "The seminar explored recondite debates in fourteenth-century nominalist logic.",
            },
        ],
    },
    {
        "question_type": "sentence_equivalence",
        "passage": "",
        "question": (
            "Rather than relying on _______ praise from subordinate advisors who feared contradicting him, "
            "the director actively solicited blunt critiques from outside engineers."
        ),
        "choices": ["A. sycophantic", "B. mordant", "C. disinterested", "D. skeptical", "E. terse"],
        "answer_index": 0,
        "answer_letter": "A",
        "explanation_ko": (
            "'반박하기를 두려워하는 부하 직원들의 칭찬'과 '외부 엔지니어의 직설적인 비판(blunt critiques)'이 대조됩니다. "
            "따라서 '아첨하는, 비위를 맞추는'을 뜻하는 sycophantic(A)이 문맥에 완벽히 들어맞습니다."
        ),
        "explanation_en": (
            "Advisors afraid to contradict a leader offer flattering, fawning praise. "
            "'Sycophantic' (A) precisely matches servile flattery contrasted with blunt external critiques."
        ),
        "vocab_pairs": [
            {
                "word": "sycophantic",
                "pos": "adj",
                "korean_gloss": "아첨하는, 아부하는",
                "synonyms": ["obsequious", "fawning", "servile"],
                "antonyms": ["candid", "independent", "frank"],
                "nuance_note": "carries strong moral disapproval toward self-serving flattery aimed at powerful figures",
                "example_sentence": "Sycophantic reviewers rarely catch fatal flaws before a product launch.",
            },
            {
                "word": "obsequious",
                "pos": "adj",
                "korean_gloss": "지나치게 비굴하게 아부하는",
                "synonyms": ["sycophantic", "ingratiating", "subservient"],
                "antonyms": ["assertive", "domineering"],
                "nuance_note": "stresses exaggerated deference and eager compliance in manner or speech",
                "example_sentence": "His obsequious tone immediately aroused suspicion among the committee chairs.",
            },
        ],
    },
    {
        "question_type": "logical_reading",
        "passage": (
            "An agricultural institute compared two wheat varieties across forty farms. Variety X produced 18 percent "
            "higher grain yield per hectare than Variety Y, yet farmers who switched entirely to Variety X saw their "
            "net annual profits decline by 6 percent over three consecutive harvests."
        ),
        "question": "Which of the following best resolves the apparent paradox described above?",
        "choices": [
            "A. Variety Y has been cultivated in the region for more than forty years.",
            "B. Variety X requires specialized irrigation and expensive synthetic fertilizers that exceed the value of its extra yield.",
            "C. Global wheat consumption rose moderately during the second year of the study.",
            "D. Several participating farms also grew barley on separate adjacent plots.",
        ],
        "answer_index": 1,
        "answer_letter": "B",
        "explanation_ko": (
            "수확량(매출 요인)이 18% 늘었는데 순이익(매출 - 비용)은 오히려 6% 감소한 역설을 설명하려면 비용 증가나 "
            "판매 단가 하락 요인이 제시되어야 합니다. 선택지 B는 X 품종의 추가 관개 및 비료 비용이 추가 수확 이익을 "
            "초과한다는 점을 명확히 제시해 역설을 해결합니다."
        ),
        "explanation_en": (
            "Profit equals revenue minus cost. Higher yield can still reduce net profit if input costs rise even faster. "
            "Choice B directly resolves the paradox by showing Variety X's irrigation and fertilizer expenses outweigh its extra yield."
        ),
        "vocab_pairs": [
            {
                "word": "paradox",
                "pos": "n",
                "korean_gloss": "역설, 모순처럼 보이는 현상",
                "synonyms": ["apparent contradiction", "anomaly", "enigma"],
                "antonyms": ["truism", "platitude"],
                "nuance_note": "in GRE reading, signals two seemingly conflicting facts that a hidden variable reconciles",
                "example_sentence": "Rising efficiency sometimes triggers higher total energy consumption—a classic economic paradox.",
            },
            {
                "word": "reconcile",
                "pos": "v",
                "korean_gloss": "조화시키다, 모순을 해결하다",
                "synonyms": ["harmonize", "resolve", "square"],
                "antonyms": ["estrange", "exacerbate"],
                "nuance_note": "in analytical writing, means demonstrating how two conflicting observations can both be true",
                "example_sentence": "The new model reconciles satellite temperature trends with surface station measurements.",
            },
        ],
    },
    {
        "question_type": "text_completion",
        "passage": "",
        "question": (
            "Although her laboratory notebooks were notoriously _______, filled with terse abbreviations and "
            "half-finished equations, her published papers were celebrated for their crystalline clarity."
        ),
        "choices": ["A. pellucid", "B. cryptic", "C. verbose", "D. redundant", "E. effusive"],
        "answer_index": 1,
        "answer_letter": "B",
        "explanation_ko": (
            "'Although ~, her published papers were celebrated for their crystalline clarity(수정처럼 맑은 명료함)'와 "
            "'terse abbreviations(간결한 약어)'라는 단서가 함께 주어졌습니다. 따라서 '암호 같은, 이해하기 어려운'이라는 "
            "뜻의 cryptic(B)이 정답입니다. verbose(장황한)는 terse와 모순되므로 오답입니다."
        ),
        "explanation_en": (
            "The blank must contrast with 'crystalline clarity' while matching 'terse abbreviations'. "
            "'Cryptic' (B) denotes puzzlingly brief or obscure writing, whereas 'verbose' contradicts 'terse'."
        ),
        "vocab_pairs": [
            {
                "word": "pellucid",
                "pos": "adj",
                "korean_gloss": "투명한, 지극히 명쾌한",
                "synonyms": ["limpid", "lucid", "crystalline"],
                "antonyms": ["cryptic", "opaque", "murky"],
                "nuance_note": "elevated literary synonym for 'clear', praising prose or water that lets meaning shine through effortlessly",
                "example_sentence": "Her pellucid prose makes advanced quantum mechanics intelligible to undergraduates.",
            },
            {
                "word": "cryptic",
                "pos": "adj",
                "korean_gloss": "수수께끼 같은, 암호 같은, 의미가 불분명한",
                "synonyms": ["enigmatic", "obscure", "arcane"],
                "antonyms": ["explicit", "pellucid", "transparent"],
                "nuance_note": "implies brief, coded, or deliberately veiled meaning",
                "example_sentence": "The compiler emitted a cryptic template error spanning forty lines.",
            },
        ],
    },
    {
        "question_type": "text_completion",
        "passage": "",
        "question": (
            "Instead of adopting an _______ stance that rejected every proposed amendment out of hand, "
            "the senator signaled a willingness to negotiate incremental compromises."
        ),
        "choices": ["A. intransigent", "B. conciliatory", "C. malleable", "D. diffident", "E. prudent"],
        "answer_index": 0,
        "answer_letter": "A",
        "explanation_ko": (
            "'모든 수정안을 즉각 거부하는 태도'는 '점진적 타협을 협상하려는 의지'와 대조됩니다. "
            "따라서 '비타협적인, 완고한'을 뜻하는 intransigent(A)가 정답입니다. conciliatory(유화적인)와 malleable(유연한)은 반의어입니다."
        ),
        "explanation_en": (
            "Refusing every proposed amendment out of hand exemplifies refusal to compromise. "
            "'Intransigent' (A) precisely describes an uncompromising attitude contrasted with 'negotiate incremental compromises'."
        ),
        "vocab_pairs": [
            {
                "word": "intransigent",
                "pos": "adj",
                "korean_gloss": "비타협적인, 완고한",
                "synonyms": ["uncompromising", "obdurate", "inflexible"],
                "antonyms": ["conciliatory", "amenable", "flexible"],
                "nuance_note": "commonly used in political, diplomatic, and ideological disputes where one side refuses concessions",
                "example_sentence": "Intransigent factions on both sides blocked ratification of the trade accord.",
            },
            {
                "word": "conciliatory",
                "pos": "adj",
                "korean_gloss": "달래는, 유화적인, 화해하려는",
                "synonyms": ["placatory", "appeasing", "pacific"],
                "antonyms": ["intransigent", "antagonistic", "truculent"],
                "nuance_note": "focuses on active gestures intended to overcome distrust or hostility",
                "example_sentence": "The mayor opened the town hall with a conciliatory apology for the transit delays.",
            },
        ],
    },
    {
        "question_type": "sentence_equivalence",
        "passage": "",
        "question": (
            "Prolonged drought and mismanaged reservoirs did not merely strain regional water supplies; "
            "they severely _______ longstanding tensions between upstream farmers and coastal municipalities."
        ),
        "choices": ["A. mitigated", "B. exacerbated", "C. assuaged", "D. obviated", "E. allayed"],
        "answer_index": 1,
        "answer_letter": "B",
        "explanation_ko": (
            "'not merely strain ~; they severely _______(단순히 압박한 데 그치지 않고 심각하게 ~했다)'는 점층 강조 구조입니다. "
            "기존 갈등을 한층 악화시켰다는 뜻의 exacerbated(B)가 정답이며, mitigate/assuage/allay는 모두 '완화하다'로 반의어입니다."
        ),
        "explanation_en": (
            "The escalating structure 'not merely strain ...; they severely ___' demands a verb meaning to worsen an already bad situation. "
            "'Exacerbated' (B) fits exactly, while 'mitigated', 'assuaged', and 'allayed' all mean to relieve."
        ),
        "vocab_pairs": [
            {
                "word": "exacerbate",
                "pos": "v",
                "korean_gloss": "악화시키다, 더 심하게 만들다",
                "synonyms": ["aggravate", "intensify", "compound"],
                "antonyms": ["mitigate", "alleviate", "assuage"],
                "nuance_note": "always applies to an existing problem, conflict, or symptom being made worse",
                "example_sentence": "Unchecked cache thrashing can exacerbate tail latency under heavy concurrency.",
            },
            {
                "word": "mitigate",
                "pos": "v",
                "korean_gloss": "완화하다, 경감하다",
                "synonyms": ["alleviate", "attenuate", "lessen"],
                "antonyms": ["exacerbate", "aggravate"],
                "nuance_note": "implies reducing severity or risk without necessarily eliminating the underlying cause",
                "example_sentence": "Gradual QAT annealing helps mitigate quantization accuracy drop at 1.58 bits.",
            },
        ],
    },
    {
        "question_type": "logical_reading",
        "passage": (
            "Software telemetry from a cloud platform revealed that engineers who attend fewer than three "
            "meetings per week merge 30 percent more pull requests than colleagues attending ten or more meetings. "
            "An executive concluded that canceling seven meetings per week for every engineer will increase "
            "company-wide feature output by roughly 30 percent."
        ),
        "question": "Which of the following identifies the most serious flaw in the executive's reasoning?",
        "choices": [
            "A. It ignores the possibility that some pull requests contain documentation edits rather than code.",
            "B. It confuses a correlation across different roles with a direct causal effect applicable to all engineers.",
            "C. It assumes that engineers prefer coding over participating in architectural planning sessions.",
            "D. It fails to specify the exact calendar tool used to count weekly meetings.",
        ],
        "answer_index": 1,
        "answer_letter": "B",
        "explanation_ko": (
            "임원은 '회의가 적은 개발자가 PR을 30% 더 병합한다'는 관찰된 상관관계를 근거로, '모든 개발자의 회의를 줄이면 "
            "산출량이 30% 증가한다'는 인과적 결론을 성급히 도출했습니다. 실제로는 시니어/테크리드처럼 설계·조율 회의가 많은 "
            "직무와 구현 중심 직무의 역할 차이가 교란 변수일 수 있으므로 선택지 B가 핵심 논리 오류를 정확히 지적합니다."
        ),
        "explanation_en": (
            "Engineers with many meetings often hold lead or cross-team coordination roles whose job naturally involves fewer PRs. "
            "Treating an observational difference between groups as a guaranteed causal gain from canceling meetings commits the correlation-causation fallacy (B)."
        ),
        "vocab_pairs": [
            {
                "word": "specious",
                "pos": "adj",
                "korean_gloss": "그럴듯해 보이지만 실은 틀린, 겉만 번지르르한",
                "synonyms": ["fallacious", "plausible-sounding", "spurious"],
                "antonyms": ["cogent", "valid", "sound"],
                "nuance_note": "describes reasoning that appears convincing at first glance yet fails rigorous logical scrutiny",
                "example_sentence": "The advertisement relied on a specious comparison of unnormalized benchmarks.",
            },
            {
                "word": "cogent",
                "pos": "adj",
                "korean_gloss": "설득력 있는, 논리 정연한",
                "synonyms": ["compelling", "persuasive", "trenchant"],
                "antonyms": ["specious", "tenuous", "unconvincing"],
                "nuance_note": "praises an argument whose clarity and logical force compel intellectual assent",
                "example_sentence": "She presented a cogent defense of asymmetric thread partitioning on hybrid CPUs.",
            },
        ],
    },
    {
        "question_type": "text_completion",
        "passage": "",
        "question": (
            "Because the startup's early hardware prototype operated within a razor-thin thermal budget, "
            "its designers had to remain rigorously _______ in selecting every milliwatt of circuitry."
        ),
        "choices": ["A. parsimonious", "B. prodigal", "C. improvident", "D. ostentatious", "E. profligate"],
        "answer_index": 0,
        "answer_letter": "A",
        "explanation_ko": (
            "'매우 빠듯한 열 예산(razor-thin thermal budget)' 때문에 모든 밀리와트를 아껴 써야 한다는 문맥이므로 "
            "'극도로 절약하는, 인색할 만큼 아끼는'을 뜻하는 parsimonious(A)가 정답입니다. prodigal, improvident, profligate는 "
            "모두 '낭비하는'이라는 반의어입니다."
        ),
        "explanation_en": (
            "A razor-thin thermal budget demands extreme economy in resource allocation. "
            "'Parsimonious' (A) denotes extreme thrift or economy, directly contrasting with 'prodigal', 'improvident', and 'profligate'."
        ),
        "vocab_pairs": [
            {
                "word": "parsimonious",
                "pos": "adj",
                "korean_gloss": "극도로 절약하는, 간결한(과학 모델에서)",
                "synonyms": ["frugal", "sparing", "economical"],
                "antonyms": ["prodigal", "profligate", "extravagant"],
                "nuance_note": "means stingy in personal finance, but positive in science ('a parsimonious explanation' = Occam's razor)",
                "example_sentence": "Statisticians favor parsimonious models that explain the data with minimal parameters.",
            },
            {
                "word": "profligate",
                "pos": "adj",
                "korean_gloss": "방탕한, 무모하게 낭비하는",
                "synonyms": ["wasteful", "prodigal", "spendthrift"],
                "antonyms": ["frugal", "parsimonious", "thrifty"],
                "nuance_note": "stronger than 'wasteful', implying reckless dissipation of money, energy, or resources",
                "example_sentence": "Profligate memory allocation quickly exhausts mobile battery life.",
            },
        ],
    },
    {
        "question_type": "text_completion",
        "passage": "",
        "question": (
            "Long considered an _______ in a field dominated by consensus-seeking committees, "
            "the marine biologist delighted in dismantling cherished textbook dogmas with fresh field data."
        ),
        "choices": ["A. iconoclast", "B. acolyte", "C. conformist", "D. sycophant", "E. apologist"],
        "answer_index": 0,
        "answer_letter": "A",
        "explanation_ko": (
            "'합의 중심의 위원회가 지배하는 분야에서 교과서적 도그마를 새로운 데이터로 해체하는 것을 즐겼다'는 묘사는 "
            "'기존 통념·우상을 타파하는 사람'을 뜻하는 iconoclast(A)의 정확한 정의입니다. acolyte(추종자)와 apologist(옹호론자)는 반대입니다."
        ),
        "explanation_en": (
            "Dismantling cherished textbook dogmas in defiance of institutional consensus defines an 'iconoclast' (A). "
            "'Acolyte', 'conformist', and 'apologist' all denote loyal defenders of established orthodoxy."
        ),
        "vocab_pairs": [
            {
                "word": "iconoclast",
                "pos": "n",
                "korean_gloss": "인습 타파주의자, 기존 통념 파괴자",
                "synonyms": ["maverick", "heretic", "nonconformist"],
                "antonyms": ["conformist", "traditionalist", "acolyte"],
                "nuance_note": "originally a breaker of religious images; in modern prose, a bold challenger of settled orthodoxy",
                "example_sentence": "Many scientific breakthroughs began with an iconoclast questioning an unexamined axiom.",
            },
            {
                "word": "dogma",
                "pos": "n",
                "korean_gloss": "도그마, 무비판적으로 받아들여지는 교리·통념",
                "synonyms": ["orthodoxy", "tenet", "creed"],
                "antonyms": ["skepticism", "heterodoxy"],
                "nuance_note": "typically carries a critical undertone implying doctrines held without empirical scrutiny",
                "example_sentence": "Reproducible benchmarks remain the best antidote to architectural dogma.",
            },
        ],
    },
    {
        "question_type": "sentence_equivalence",
        "passage": "",
        "question": (
            "The investigative journalist's _______ attention to ledger dates and shipping manifests uncovered "
            "a subtle accounting discrepancy that three prior audits had overlooked."
        ),
        "choices": ["A. fastidious", "B. cursory", "C. desultory", "D. perfunctory", "E. slipshod"],
        "answer_index": 0,
        "answer_letter": "A",
        "explanation_ko": (
            "'이전 세 차례 감사에서도 놓친 미세한 회계 불일치를 장부 날짜와 선하증권까지 살피며 찾아냈다'는 문맥은 "
            "극도로 꼼꼼하고 세심한 주의력을 뜻합니다. 따라서 fastidious(A)가 정답이며, cursory/desultory/perfunctory/slipshod는 "
            "모두 '대충 하는, 피상적인'이라는 반의어입니다."
        ),
        "explanation_en": (
            "Detecting a tiny discrepancy missed by three previous audits requires painstaking, meticulous attention to detail—"
            "'fastidious' (A). Every distractor ('cursory', 'desultory', 'perfunctory', 'slipshod') means careless or superficial."
        ),
        "vocab_pairs": [
            {
                "word": "fastidious",
                "pos": "adj",
                "korean_gloss": "매우 꼼꼼한, 까다로운",
                "synonyms": ["meticulous", "scrupulous", "punctilious"],
                "antonyms": ["cursory", "slipshod", "perfunctory"],
                "nuance_note": "can praise exacting standards in craft/research or note finicky fussiness in taste",
                "example_sentence": "Bit-exact kernel verification demands fastidious attention to rounding modes.",
            },
            {
                "word": "perfunctory",
                "pos": "adj",
                "korean_gloss": "형식적인, 마지못해 대충 하는",
                "synonyms": ["cursory", "superficial", "mechanical"],
                "antonyms": ["thorough", "fastidious", "assiduous"],
                "nuance_note": "describes an action performed purely out of routine obligation with minimal care",
                "example_sentence": "A perfunctory code review fails to catch race conditions in thread pools.",
            },
        ],
    },
    {
        "question_type": "logical_reading",
        "passage": (
            "Archaeologists discovered obsidian blades in an inland Neolithic settlement located 400 kilometers "
            "from the nearest volcanic obsidian outcrop. Chemical trace-element analysis matched the blades "
            "precisely to lava flows at that distant volcano, while no intermediate workshops have yet been found."
        ),
        "question": "Which of the following conclusions is most strongly supported by the passage?",
        "choices": [
            "A. Residents of the inland settlement mined obsidian exclusively for ceremonial rituals.",
            "B. Either the settlement's inhabitants traveled great distances or obsidian moved through long-range exchange networks.",
            "C. Volcanic eruptions occurred near the inland settlement during the late Neolithic period.",
            "D. Intermediate workshops were deliberately destroyed by rival communities.",
        ],
        "answer_index": 1,
        "answer_letter": "B",
        "explanation_ko": (
            "화학 미량원소 분석으로 흑요석이 400km 떨어진 화산에서 유래했음이 입증되었으므로, "
            "원거리 이동 또는 교역망을 통한 이동 중 하나가 일어났다는 추론(B)이 본문에서 가장 안전하고 논리적으로 지지됩니다. "
            "A(의식 전용), C(인근 화산 폭발), D(의도적 파괴)는 본문에 근거 없는 과잉 추론입니다."
        ),
        "explanation_en": (
            "Because trace-element chemistry proves the obsidian originated 400 km away, the material must have traversed that distance "
            "either by direct travel or via exchange networks (B). The other choices introduce unsupported speculation."
        ),
        "vocab_pairs": [
            {
                "word": "corroborate",
                "pos": "v",
                "korean_gloss": "확증하다, 뒷받침하다",
                "synonyms": ["substantiate", "verify", "confirm"],
                "antonyms": ["refute", "contradict", "gainsay"],
                "nuance_note": "specifically means strengthening an existing claim or hypothesis with independent evidence",
                "example_sentence": "Trace-element spectroscopy corroborated the historian's hypothesis of ancient trade.",
            },
            {
                "word": "extrapolate",
                "pos": "v",
                "korean_gloss": "외삽하다, 알려진 자료에서 미지의 영역을 추정하다",
                "synonyms": ["infer", "project", "deduce"],
                "antonyms": ["interpolate", "observe directly"],
                "nuance_note": "warns of growing uncertainty when extending trends beyond the observed sample range",
                "example_sentence": "It is risky to extrapolate 1.2B latency linearly from a tiny 200M prototype.",
            },
        ],
    },
    {
        "question_type": "text_completion",
        "passage": "",
        "question": (
            "Although the witness's testimony sounded plausible at first, cross-examination exposed a pattern "
            "of _______ statements that directly contradicted timestamped travel records."
        ),
        "choices": ["A. veracious", "B. mendacious", "C. taciturn", "D. magnanimous", "E. salient"],
        "answer_index": 1,
        "answer_letter": "B",
        "explanation_ko": (
            "'타임스탬프가 찍힌 이동 기록과 정면으로 모순되었다'는 사실은 증언이 거짓이었음을 의미합니다. "
            "따라서 '거짓말을 하는, 허위의'를 뜻하는 mendacious(B)가 정답이며, veracious(진실한)는 정확히 반의어입니다."
        ),
        "explanation_en": (
            "Statements that directly contradict objective timestamped records are untruthful. "
            "'Mendacious' (B) means dishonest or false, directly opposing 'veracious' (truthful)."
        ),
        "vocab_pairs": [
            {
                "word": "mendacious",
                "pos": "adj",
                "korean_gloss": "거짓의, 허위의, 거짓말을 일삼는",
                "synonyms": ["untruthful", "fallacious", "duplicitous"],
                "antonyms": ["veracious", "truthful", "candid"],
                "nuance_note": "formal adjective indicating deliberate falsehood rather than accidental mistake",
                "example_sentence": "Cross-checking primary sources quickly exposed the mendacious claims in the memoir.",
            },
            {
                "word": "veracious",
                "pos": "adj",
                "korean_gloss": "진실한, 정확한",
                "synonyms": ["truthful", "honest", "accurate"],
                "antonyms": ["mendacious", "deceitful"],
                "nuance_note": "do not confuse with 'voracious' (insatiably hungry/eager); veracious stems from Latin 'verus' (true)",
                "example_sentence": "A veracious witness distinguishes clearly between direct observation and hearsay.",
            },
        ],
    },
    {
        "question_type": "text_completion",
        "passage": "",
        "question": (
            "Normally _______ during faculty meetings, Professor Kim surprised everyone by delivering a "
            "passionate twenty-minute defense of undergraduate laboratory funding."
        ),
        "choices": ["A. garrulous", "B. taciturn", "C. loquacious", "D. strident", "E. voluble"],
        "answer_index": 1,
        "answer_letter": "B",
        "explanation_ko": (
            "'평소에는 ~하지만 20분간 열정적으로 발언해 모두를 놀라게 했다'는 대조 구조입니다. "
            "따라서 '과묵한, 말수가 적은'을 뜻하는 taciturn(B)이 정답입니다. garrulous, loquacious, voluble은 모두 '수다스러운/말이 많은'으로 반의어입니다."
        ),
        "explanation_en": (
            "Surprising colleagues with a passionate twenty-minute speech implies the professor is ordinarily quiet and reserved. "
            "'Taciturn' (B) means habitually uncommunicative, contrasting with 'garrulous', 'loquacious', and 'voluble'."
        ),
        "vocab_pairs": [
            {
                "word": "taciturn",
                "pos": "adj",
                "korean_gloss": "과묵한, 말수가 적은",
                "synonyms": ["reticent", "laconic", "reserved"],
                "antonyms": ["garrulous", "loquacious", "voluble"],
                "nuance_note": "describes a steady temperament of saying little, whereas 'laconic' stresses concise, pithy speech",
                "example_sentence": "Though taciturn in large meetings, the architect wrote remarkably clear design specs.",
            },
            {
                "word": "loquacious",
                "pos": "adj",
                "korean_gloss": "말이 많은, 수다스러운",
                "synonyms": ["garrulous", "talkative", "voluble"],
                "antonyms": ["taciturn", "laconic", "reticent"],
                "nuance_note": "slightly less negative than 'garrulous', which suggests tedious rambling about trivialities",
                "example_sentence": "The loquacious guide entertained tourists with anecdotes throughout the bus ride.",
            },
        ],
    },
    {
        "question_type": "sentence_equivalence",
        "passage": "",
        "question": (
            "Rather than treating the initial beta failure as a permanent defeat, the pragmatic engineering "
            "team used the telemetry logs to _______ the root cause and ship a resilient patch within hours."
        ),
        "choices": ["A. delineate", "B. conceal", "C. confound", "D. fabricate", "E. ignore"],
        "answer_index": 0,
        "answer_letter": "A",
        "explanation_ko": (
            "'실용적인 엔지니어링 팀이 텔레메트리 로그를 활용해 근본 원인을 명확히 규명하고 몇 시간 만에 패치를 배포했다'는 "
            "흐름이므로 '정확히 기술하다, 윤곽을 명확히 밝히다'라는 뜻의 delineate(A)가 정답입니다."
        ),
        "explanation_en": (
            "Shipping a resilient patch requires accurately identifying and outlining the root cause from telemetry logs. "
            "'Delineate' (A) means to describe or portray precisely, unlike 'conceal', 'confound', or 'fabricate'."
        ),
        "vocab_pairs": [
            {
                "word": "delineate",
                "pos": "v",
                "korean_gloss": "정확히 기술하다, 윤곽을 그리다",
                "synonyms": ["outline", "define", "specify"],
                "antonyms": ["blur", "obscure", "confound"],
                "nuance_note": "highlights sharp boundaries and systematic precision in describing a concept or scope",
                "example_sentence": "The design specification delineates exact L3 cache budgets for each memory tier.",
            },
            {
                "word": "pragmatic",
                "pos": "adj",
                "korean_gloss": "실용적인, 현실적인",
                "synonyms": ["practical", "realistic", "matter-of-fact"],
                "antonyms": ["idealistic", "dogmatic", "quixotic"],
                "nuance_note": "emphasizes judging solutions by measurable real-world outcomes rather than abstract theory",
                "example_sentence": "Recalibrating only the Hot-4K indices is a pragmatic optimization with zero vocab loss.",
            },
        ],
    },
    {
        "question_type": "logical_reading",
        "passage": (
            "A library consortium digitized 50,000 nineteenth-century newspapers and made full-text search free online. "
            "Over the subsequent five years, citations of regional newspapers in history journals tripled, yet citations "
            "of un-digitized archival manuscripts declined by 25 percent during the same period."
        ),
        "question": "Which inference is best supported by the trends reported in the passage?",
        "choices": [
            "A. Nineteenth-century newspapers are historically more reliable than handwritten manuscripts.",
            "B. Lowering search friction can shift scholarly attention toward digitized sources at the expense of physical archives.",
            "C. History journals have banned citations to sources that lack digital URLs.",
            "D. Digitizing manuscripts is technically impossible due to fragile paper fibers.",
        ],
        "answer_index": 1,
        "answer_letter": "B",
        "explanation_ko": (
            "디지털화되어 전문 검색이 쉬워진 신문 인용은 3배 증가한 반면, 미디지털화 필사본 인용은 25% 감소했습니다. "
            "이는 검색 접근성이 연구자의 자료 선택을 디지털 자료 쪽으로 이동시킬 수 있다는 추론(B)을 직접 뒷받침합니다."
        ),
        "explanation_en": (
            "The simultaneous surge in citations of searchable digitized newspapers and drop in un-digitized manuscripts strongly "
            "supports the inference that convenience and lower search friction redirect research attention (B)."
        ),
        "vocab_pairs": [
            {
                "word": "salient",
                "pos": "adj",
                "korean_gloss": "두드러진, 가장 중요한",
                "synonyms": ["prominent", "conspicuous", "notable"],
                "antonyms": ["inconspicuous", "marginal", "trivial"],
                "nuance_note": "refers to features that leap to attention and matter most for analysis",
                "example_sentence": "The most salient risk of selective digitization is introducing survivorship bias.",
            },
            {
                "word": "ubiquitous",
                "pos": "adj",
                "korean_gloss": "어디에나 존재하는, 아주 흔한",
                "synonyms": ["omnipresent", "pervasive", "universal"],
                "antonyms": ["scarce", "rare", "sporadic"],
                "nuance_note": "describes technologies, practices, or phenomena encountered virtually everywhere",
                "example_sentence": "Full-text digital search has become ubiquitous across modern humanities research.",
            },
        ],
    },
    {
        "question_type": "text_completion",
        "passage": "",
        "question": (
            "While the CEO's keynote promised a sweeping transformation of clinical workflows, physicians noted "
            "that the actual software update offered only _______ tweaks to font sizes and menu colors."
        ),
        "choices": ["A. substantive", "B. cosmetic", "C. radical", "D. foundational", "E. seismic"],
        "answer_index": 1,
        "answer_letter": "B",
        "explanation_ko": (
            "'임상 워크플로의 전면 혁신(sweeping transformation)'이라는 약속과 '글꼴 크기와 메뉴 색상만 바꾼 소폭 수정'이 "
            "대조됩니다. 따라서 '표면적인, 겉치레의'를 뜻하는 cosmetic(B)이 정답입니다."
        ),
        "explanation_en": (
            "Changing font sizes and menu colors contrasts sharply with a sweeping workflow transformation. "
            "'Cosmetic' (B) denotes superficial changes affecting appearance rather than substance."
        ),
        "vocab_pairs": [
            {
                "word": "cosmetic",
                "pos": "adj",
                "korean_gloss": "표면적인, 겉모양만의",
                "synonyms": ["superficial", "surface-level", "skin-deep"],
                "antonyms": ["substantive", "structural", "fundamental"],
                "nuance_note": "metaphorically critiques reforms that alter appearances without fixing core flaws",
                "example_sentence": "Critics dismissed the policy revision as purely cosmetic.",
            },
            {
                "word": "substantive",
                "pos": "adj",
                "korean_gloss": "실질적인, 본질적인, 중요한",
                "synonyms": ["meaningful", "material", "essential"],
                "antonyms": ["cosmetic", "nominal", "trivial"],
                "nuance_note": "contrasts with procedural or superficial; indicates real, measurable weight",
                "example_sentence": "Recalibration produced a substantive 16-percentage-point gain in Korean Hot-4K hits.",
            },
        ],
    },
    {
        "question_type": "text_completion",
        "passage": "",
        "question": (
            "Because the treaty's enforcement clause was deliberately _______, both signatory nations were able "
            "to claim domestic political victory while interpreting their obligations in opposite ways."
        ),
        "choices": ["A. unequivocal", "B. equivocal", "C. stringent", "D. unambiguous", "E. explicit"],
        "answer_index": 1,
        "answer_letter": "B",
        "explanation_ko": (
            "'양 서명국이 의무를 정반대로 해석하면서도 각자 국내에서 정치적 승리를 주장할 수 있었다'는 결과는 "
            "조항이 의도적으로 모호하게 쓰였음을 의미합니다. 따라서 '애매모호한, 두 가지로 해석 가능한'을 뜻하는 equivocal(B)이 정답입니다."
        ),
        "explanation_en": (
            "Allowing two parties to reach opposite interpretations requires deliberate ambiguity. "
            "'Equivocal' (B) means open to multiple interpretations, directly opposing 'unequivocal' and 'explicit'."
        ),
        "vocab_pairs": [
            {
                "word": "equivocal",
                "pos": "adj",
                "korean_gloss": "애매모호한, 다의적인, 얼버무리는",
                "synonyms": ["ambiguous", "evasive", "vague"],
                "antonyms": ["unequivocal", "explicit", "categorical"],
                "nuance_note": "often implies intentional vagueness used to avoid firm commitment",
                "example_sentence": "Investors grew wary after the spokesperson gave an equivocal answer on earnings.",
            },
            {
                "word": "unequivocal",
                "pos": "adj",
                "korean_gloss": "명백한, 단호한, 의심의 여지가 없는",
                "synonyms": ["unambiguous", "categorical", "explicit"],
                "antonyms": ["equivocal", "ambiguous", "tentative"],
                "nuance_note": "leaves zero room for doubt or alternative reading",
                "example_sentence": "The benchmark provided unequivocal evidence that excluding LP-E cores boosts throughput.",
            },
        ],
    },
    {
        "question_type": "sentence_equivalence",
        "passage": "",
        "question": (
            "Even after defeating her rival in a bitter election, the governor displayed a _______ spirit by "
            "inviting opposing legislators to co-chair the bipartisan reconstruction panel."
        ),
        "choices": ["A. magnanimous", "B. vindictive", "C. petty", "D. rancorous", "E. pusillanimous"],
        "answer_index": 0,
        "answer_letter": "A",
        "explanation_ko": (
            "'치열한 선거 승리 후에도 상대 정당 의원들을 초당적 위원회 공동의장으로 초청했다'는 행동은 "
            "승자의 아량과 관대함을 보여 줍니다. 따라서 '도량이 넓은, 관대한'을 뜻하는 magnanimous(A)가 정답이며, "
            "vindictive(보복적인)와 rancorous(원한 품은)는 반의어입니다."
        ),
        "explanation_en": (
            "Extending power-sharing invitations to a defeated rival exemplifies generous nobility in victory—"
            "'magnanimous' (A), directly contrasting with 'vindictive', 'petty', and 'rancorous'."
        ),
        "vocab_pairs": [
            {
                "word": "magnanimous",
                "pos": "adj",
                "korean_gloss": "도량이 넓은, 아량 있는, 관대한",
                "synonyms": ["generous", "chivalrous", "benevolent"],
                "antonyms": ["vindictive", "petty", "pusillanimous"],
                "nuance_note": "specifically describes noble generosity shown by a victor or superior toward a rival",
                "example_sentence": "In a magnanimous gesture, the winner credited her opponent for elevating the policy debate.",
            },
            {
                "word": "vindictive",
                "pos": "adj",
                "korean_gloss": "보복하려는, 앙심을 품은",
                "synonyms": ["vengeful", "spiteful", "retaliatory"],
                "antonyms": ["magnanimous", "forgiving", "forbearing"],
                "nuance_note": "indicates a strong, enduring desire to punish or take revenge for perceived slights",
                "example_sentence": "Vindictive leadership erodes institutional trust and discourages honest dissent.",
            },
        ],
    },
    {
        "question_type": "logical_reading",
        "passage": (
            "In a six-month study of urban commuters, cyclists who wore high-visibility neon vests reported "
            "the same rate of close-passing incidents by motorists as cyclists wearing ordinary dark jackets. "
            "Some commentators concluded that high-visibility gear provides no safety benefit for cyclists."
        ),
        "question": "Which of the following points out a key limitation in the commentators' conclusion?",
        "choices": [
            "A. Close-passing rates do not measure nighttime collision severity or visibility at unlit intersections.",
            "B. Neon fabric fades slightly faster under summer sunlight than dark polyester.",
            "C. Most urban cyclists commute shorter distances than suburban rail passengers.",
            "D. Bicycle helmet laws vary substantially across European municipalities.",
        ],
        "answer_index": 0,
        "answer_letter": "A",
        "explanation_ko": (
            "논평자들은 '근접 추월 빈도'라는 단일 지표만 보고 '안전상 이점이 전혀 없다(no safety benefit)'고 과잉 일반화했습니다. "
            "선택지 A는 야간 충돌 심각도나 무조명 교차로 시인성 같은 핵심 안전 지표가 측정되지 않았음을 지적해 결론의 한계를 정확히 드러냅니다."
        ),
        "explanation_en": (
            "Equating a single metric (close-passing rate) with all aspects of cycling safety is an unwarranted leap. "
            "Choice A rightly notes that critical outcomes like nighttime collision severity and intersection visibility were omitted."
        ),
        "vocab_pairs": [
            {
                "word": "tenuous",
                "pos": "adj",
                "korean_gloss": "빈약한, 미약한, 근거가 희박한",
                "synonyms": ["flimsy", "weak", "insubstantial"],
                "antonyms": ["robust", "substantial", "cogent"],
                "nuance_note": "frequently describes links, evidence, or analogies that barely hold up under scrutiny",
                "example_sentence": "The link between a single proxy metric and overall safety proved tenuous.",
            },
            {
                "word": "unwarranted",
                "pos": "adj",
                "korean_gloss": "근거 없는, 정당화되지 않은",
                "synonyms": ["unjustified", "groundless", "baseless"],
                "antonyms": ["warranted", "justified", "well-founded"],
                "nuance_note": "standard GRE term for an inference that goes beyond what the premises actually support",
                "example_sentence": "Claiming universal superiority from one small benchmark is empirically unwarranted.",
            },
        ],
    },
]

# ---------------------------------------------------------------------------
# Track 3 (`code_future`) Extensible C / SystemVerilog Stub
# ---------------------------------------------------------------------------

CODE_FUTURE_SYSTEM_PROMPT = (
    "You are a systems C20 and SystemVerilog RTL architect. Produce clean, synthesis-safe "
    "or cache-aligned code with brief complexity and verification notes. [EXTENSION STUB]"
)

CODE_FUTURE_SEEDS: list[dict[str, str]] = [
    {
        "subtask": "c_simd_kernel",
        "topic": "AVX2 aligned int8 dot product kernel",
        "user": "Write a cache-aligned C function that computes an INT8 dot product with explicit tail handling and explain its memory access pattern.",
        "mock_answer": (
            "```c\n"
            "#include <stdint.h>\n"
            "#include <stddef.h>\n\n"
            "int32_t dot_i8_aligned(const int8_t* a, const int8_t* b, size_t n) {\n"
            "    int32_t acc = 0;\n"
            "    for (size_t i = 0; i < n; ++i) {\n"
            "        acc += (int32_t)a[i] * (int32_t)b[i];\n"
            "    }\n"
            "    return acc;\n"
            "}\n"
            "```\n"
            "Sequential unit-stride loads maximize hardware L1/L2 stream prefetcher efficiency."
        ),
    },
    {
        "subtask": "verilog_rtl_module",
        "topic": "Parameterized synchronous skid buffer in SystemVerilog",
        "user": "Provide a minimal SystemVerilog valid/ready pipeline register stage with synchronous active-low reset.",
        "mock_answer": (
            "```systemverilog\n"
            "module pipe_reg #(parameter int W = 32) (\n"
            "    input  logic         clk, rst_n,\n"
            "    input  logic         in_valid, out_ready,\n"
            "    output logic         in_ready, out_valid,\n"
            "    input  logic [W-1:0] in_data,\n"
            "    output logic [W-1:0] out_data\n"
            ");\n"
            "    assign in_ready = !out_valid || out_ready;\n"
            "    always_ff @(posedge clk or negedge rst_n) begin\n"
            "        if (!rst_n) begin\n"
            "            out_valid <= 1'b0;\n"
            "            out_data  <= '0;\n"
            "        end else if (in_ready) begin\n"
            "            out_valid <= in_valid;\n"
            "            out_data  <= in_data;\n"
            "        end\n"
            "    end\n"
            "endmodule\n"
            "```"
        ),
    },
]


@dataclass
class TaskSpec:
    idx: int
    sample_id: str
    track: str
    subtask: str
    topic: str
    messages: list[dict[str, str]]
    require_json: bool = False
    seed_item: dict[str, Any] | None = None


def build_task_specs(track: str, max_samples: int, seed: int = 42) -> list[TaskSpec]:
    """Construct deterministic prompt tasks for the requested track."""
    rng = random.Random(seed)
    tasks: list[TaskSpec] = []

    if track == "ko_exaone45":
        variants = [
            "",
            " (실무 예시 1가지를 포함해 주세요.)",
            " (핵심 요점을 항목별로 정리해 주세요.)",
            " (초보자도 이해할 수 있게 비유를 곁들여 주세요.)",
        ]
        for idx in range(max_samples):
            base = KO_SEED_TASKS[idx % len(KO_SEED_TASKS)]
            cyc = idx // len(KO_SEED_TASKS)
            suffix = variants[cyc % len(variants)] if cyc > 0 else ""
            subtask = base["subtask"]
            user_msg = base["user"] + suffix
            tasks.append(
                TaskSpec(
                    idx=idx,
                    sample_id=f"{track}_{idx:06d}",
                    track=track,
                    subtask=subtask,
                    topic=base["topic"],
                    messages=[
                        {"role": "system", "content": KO_SYSTEM_PROMPTS[subtask]},
                        {"role": "user", "content": user_msg},
                    ],
                    require_json=False,
                    seed_item=base,
                )
            )
    elif track == "en_gre_qwen3":
        qtypes = ["text_completion", "sentence_equivalence", "logical_reading"]
        topics = [
            "economic history", "cognitive psychology", "architectural criticism",
            "evolutionary ecology", "philosophy of science", "diplomatic history",
            "paleoclimatology", "literary criticism", "behavioral economics",
            "epigraphy and archaeology", "computer systems policy", "public health methodology",
            "urban planning", "linguistics", "constitutional law", "marine biology",
        ]
        for idx in range(max_samples):
            base = GRE_MOCK_BANK[idx % len(GRE_MOCK_BANK)]
            qtype = base["question_type"] if idx < len(GRE_MOCK_BANK) else qtypes[idx % len(qtypes)]
            topic = topics[(idx + rng.randint(0, 3)) % len(topics)]
            target_words = ", ".join(vp["word"] for vp in base["vocab_pairs"])
            user_prompt = (
                f"Create one original Transfer/GRE '{qtype}' question on the academic topic of '{topic}'. "
                f"Incorporate graduate-level vocabulary related to ({target_words}) or comparable academic concepts. "
                f"Provide 4 or 5 distinct choices, a single unambiguous answer_index and answer_letter, "
                f"thorough Korean (explanation_ko) and English (explanation_en) explanations, and 2-3 vocab_pairs. "
                f"Return ONLY valid JSON."
            )
            tasks.append(
                TaskSpec(
                    idx=idx,
                    sample_id=f"{track}_{idx:06d}",
                    track=track,
                    subtask=qtype,
                    topic=topic,
                    messages=[
                        {"role": "system", "content": GRE_SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    require_json=True,
                    seed_item=base,
                )
            )
    elif track == "code_future":
        for idx in range(max_samples):
            base = CODE_FUTURE_SEEDS[idx % len(CODE_FUTURE_SEEDS)]
            tasks.append(
                TaskSpec(
                    idx=idx,
                    sample_id=f"{track}_{idx:06d}",
                    track=track,
                    subtask=base["subtask"],
                    topic=base["topic"],
                    messages=[
                        {"role": "system", "content": CODE_FUTURE_SYSTEM_PROMPT},
                        {"role": "user", "content": base["user"]},
                    ],
                    require_json=False,
                    seed_item=base,
                )
            )
    else:
        raise ValueError(f"Unsupported track: {track}")

    return tasks


def load_completed_sample_ids(out_path: Path) -> set[str]:
    """Read existing JSONL and collect already-completed `sample_id`s for safe resume."""
    done: set[str] = set()
    if not out_path.exists():
        return done
    with open(out_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                # Ignore partially flushed tail line after an abrupt crash
                continue
            sid = rec.get("sample_id")
            if isinstance(sid, str) and sid:
                done.add(sid)
    return done


def _normalize_chat_endpoint(base_url: str) -> str:
    url = base_url.rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    if url.endswith("/v1"):
        return f"{url}/chat/completions"
    return f"{url}/v1/chat/completions"


def _estimate_tokens(text: str) -> int:
    """Fast heuristic token count for offline mock telemetry."""
    if not text:
        return 0
    return max(1, int(len(text) / 3.2))


def _extract_thinking_and_answer(content: str) -> tuple[str, str]:
    m = re.search(r"<think>(.*?)</think>\s*(.*)", content, flags=re.DOTALL)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return "", content.strip()


def _parse_json_loose(raw_text: str) -> dict[str, Any] | None:
    """Attempt parsing raw JSON or ```json ... ``` fenced JSON object."""
    s = raw_text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    # Try finding outermost {...}
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(s[start : end + 1])
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def _build_mock_response(
    task: TaskSpec,
    bad_ratio: float,
    rng: random.Random,
    prev_valid_gre: list[dict[str, Any]],
    defect_counter: list[int],
) -> tuple[str, dict[str, Any] | None, str | None]:
    """Generate deterministic offline mock content (optionally injecting labeled GRE defects)."""
    seed_item = task.seed_item or {}

    if task.track == "ko_exaone45":
        thinking = seed_item.get("mock_thinking", "")
        ans = seed_item.get("mock_answer", "한국어 모의 응답입니다.")
        if task.idx >= len(KO_SEED_TASKS):
            ans = f"{ans}\n\n[추가 참고 #{task.idx}] 주제({task.topic})에 대한 보충 정리입니다."
        content = f"<think>\n{thinking}\n</think>\n{ans}" if thinking else ans
        return content, None, None

    if task.track == "code_future":
        return seed_item.get("mock_answer", "// code_future stub"), None, None

    # Track `en_gre_qwen3`: either valid item or deterministic injected defect
    inject_bad = bad_ratio > 0.0 and (rng.random() < bad_ratio)
    if inject_bad:
        defect_modes = [
            "malformed_json",
            "duplicate_choices",
            "invalid_choice_count",
            "out_of_range_answer",
            "answer_key_mismatch",
            "short_explanation",
            "near_duplicate",
        ]
        mode = defect_modes[defect_counter[0] % len(defect_modes)]
        defect_counter[0] += 1
        if mode == "near_duplicate" and not prev_valid_gre:
            mode = "duplicate_choices"

        if mode == "malformed_json":
            return '{"question_type": "text_completion", "choices": ["A. alpha", "B. beta"', None, mode

        item = json.loads(json.dumps(seed_item))
        if mode == "duplicate_choices":
            item["choices"] = [
                "A. obfuscate",
                "B. Obfuscate",
                "C. clarify",
                "D. corroborate",
            ]
            item["answer_index"] = 0
            item["answer_letter"] = "A"
        elif mode == "invalid_choice_count":
            item["choices"] = ["A. sparse", "B. dense", "C. hybrid"]
            item["answer_index"] = 0
            item["answer_letter"] = "A"
        elif mode == "out_of_range_answer":
            item["answer_index"] = 9
            item["answer_letter"] = "Z"
        elif mode == "answer_key_mismatch":
            item["answer_index"] = 0
            item["answer_letter"] = "D"
        elif mode == "short_explanation":
            item["explanation_ko"] = "정답 A."
            item["explanation_en"] = "A is right."
        elif mode == "near_duplicate":
            item = json.loads(json.dumps(prev_valid_gre[0]))

        raw = json.dumps(item, ensure_ascii=False)
        return raw, item, mode

    # Valid GRE item (distinct wording if cycling past bank size)
    item = json.loads(json.dumps(seed_item))
    if task.idx >= len(GRE_MOCK_BANK):
        cycle_k = task.idx // len(GRE_MOCK_BANK)
        item["question"] = (
            f"[Variant {cycle_k}-{task.idx}] In the context of {task.topic}, evaluate the following prompt: "
            + item["question"]
        )
    raw = json.dumps(item, ensure_ascii=False)
    prev_valid_gre.append(item)
    return raw, item, None


class _OpenAIChatClient:
    """Thread-safe sync HTTP caller wrapped with asyncio.to_thread for high concurrency."""

    def __init__(self, base_url: str, api_key: str, timeout: float) -> None:
        self.endpoint = _normalize_chat_endpoint(base_url)
        self.api_key = api_key
        self.timeout = timeout
        self._local = threading.local()

    def _get_session(self):
        if _requests is None:
            return None
        sess = getattr(self._local, "session", None)
        if sess is None:
            sess = _requests.Session()
            self._local.session = sess
        return sess

    def post_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        sess = self._get_session()
        if sess is not None:
            resp = sess.post(self.endpoint, json=payload, headers=headers, timeout=self.timeout)
            if resp.status_code == 400 and "response_format" in payload:
                # Graceful fallback for servers (older llama-server) rejecting response_format
                fallback_payload = dict(payload)
                fallback_payload.pop("response_format", None)
                resp = sess.post(self.endpoint, json=fallback_payload, headers=headers, timeout=self.timeout)
            resp.raise_for_status()
            return resp.json()

        # Pure stdlib fallback
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(self.endpoint, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as fh:
                return json.loads(fh.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            if err.code == 400 and "response_format" in payload:
                fallback_payload = dict(payload)
                fallback_payload.pop("response_format", None)
                req2 = urllib.request.Request(
                    self.endpoint,
                    data=json.dumps(fallback_payload).encode("utf-8"),
                    headers=headers,
                    method="POST",
                )
                with urllib.request.urlopen(req2, timeout=self.timeout) as fh2:
                    return json.loads(fh2.read().decode("utf-8"))
            raise


async def run_extraction(
    track: str,
    out_path: Path,
    base_url: str = "http://127.0.0.1:8000/v1",
    model: str | None = None,
    api_key: str = "EMPTY",
    concurrency: int = 4,
    max_samples: int = 100,
    timeout: float = 120.0,
    max_retries: int = 3,
    retry_backoff: float = 1.5,
    temperature: float = 0.7,
    max_tokens: int = 1536,
    seed: int = 42,
    mock: bool = False,
    mock_bad_ratio: float = 0.0,
    log_interval: int = 10,
    quiet: bool = False,
) -> dict[str, Any]:
    """Run async/batched teacher extraction with resume, retry, and live tok/s telemetry."""
    resolved_model = model or DEFAULT_TRACK_MODELS[track]
    out_path.parent.mkdir(parents=True, exist_ok=True)

    all_tasks = build_task_specs(track=track, max_samples=max_samples, seed=seed)
    done_ids = load_completed_sample_ids(out_path)
    pending = [t for t in all_tasks if t.sample_id not in done_ids]
    skipped_resume = len(all_tasks) - len(pending)

    if not quiet:
        print(
            f"[generate_teacher_data] track={track} model={resolved_model} mode={'MOCK' if mock else base_url} "
            f"| target={max_samples} resumed={skipped_resume} pending={len(pending)} concurrency={concurrency}",
            flush=True,
        )

    client = None if mock else _OpenAIChatClient(base_url=base_url, api_key=api_key, timeout=timeout)
    sem = asyncio.Semaphore(max(1, concurrency))
    write_lock = asyncio.Lock()
    mock_lock = threading.Lock()
    mock_rng = random.Random(seed + 1337)
    prev_valid_gre: list[dict[str, Any]] = []
    defect_counter: list[int] = [0]

    stats = {
        "track": track,
        "model": resolved_model,
        "out_path": str(out_path),
        "is_mock": mock,
        "target_samples": max_samples,
        "resumed_skipped": skipped_resume,
        "generated_ok": 0,
        "failed": 0,
        "mock_injected_defects": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "elapsed_sec": 0.0,
        "completion_tok_per_sec": 0.0,
    }

    t_start = time.perf_counter()

    with open(out_path, "a", encoding="utf-8") as out_fh:

        async def _process_one(task: TaskSpec) -> None:
            async with sem:
                t0 = time.perf_counter()
                content = ""
                parsed_json: dict[str, Any] | None = None
                defect_tag: str | None = None
                prompt_toks = 0
                comp_toks = 0
                last_err: str | None = None

                if mock:
                    await asyncio.sleep(0.0)
                    with mock_lock:
                        content, parsed_json, defect_tag = _build_mock_response(
                            task, mock_bad_ratio, mock_rng, prev_valid_gre, defect_counter
                        )
                    prompt_toks = sum(_estimate_tokens(m["content"]) for m in task.messages)
                    comp_toks = _estimate_tokens(content)
                else:
                    assert client is not None
                    payload: dict[str, Any] = {
                        "model": resolved_model,
                        "messages": task.messages,
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                        "seed": seed + task.idx,
                    }
                    if task.require_json:
                        payload["response_format"] = {"type": "json_object"}

                    for attempt in range(max_retries + 1):
                        try:
                            resp_json = await asyncio.to_thread(client.post_chat, payload)
                            choice = resp_json["choices"][0]
                            msg = choice.get("message", {})
                            content = str(msg.get("content", "") or "")
                            # Support servers returning reasoning_content separately (vLLM/Qwen3/EXAONE4.5)
                            reasoning = msg.get("reasoning_content")
                            if reasoning and "<think>" not in content and task.track == "ko_exaone45":
                                content = f"<think>\n{reasoning}\n</think>\n{content}"
                            usage = resp_json.get("usage") or {}
                            prompt_toks = int(
                                usage.get("prompt_tokens")
                                or sum(_estimate_tokens(m["content"]) for m in task.messages)
                            )
                            comp_toks = int(usage.get("completion_tokens") or _estimate_tokens(content))
                            if task.require_json:
                                parsed_json = _parse_json_loose(content)
                            last_err = None
                            break
                        except Exception as exc:
                            last_err = f"{type(exc).__name__}: {exc}"
                            if attempt < max_retries:
                                delay = (retry_backoff ** attempt) + random.uniform(0.05, 0.35)
                                await asyncio.sleep(delay)

                latency = time.perf_counter() - t0
                if last_err is not None:
                    async with write_lock:
                        stats["failed"] += 1
                        if not quiet:
                            print(
                                f"  [WARN] {task.sample_id} failed after {max_retries + 1} attempts: {last_err}",
                                file=sys.stderr,
                                flush=True,
                            )
                    return

                record: dict[str, Any] = {
                    "sample_id": task.sample_id,
                    "track": task.track,
                    "subtask": task.subtask,
                    "topic": task.topic,
                    "teacher_model": resolved_model,
                    "usage": {
                        "prompt_tokens": prompt_toks,
                        "completion_tokens": comp_toks,
                        "total_tokens": prompt_toks + comp_toks,
                    },
                    "latency_sec": round(latency, 4),
                    "is_mock": mock,
                }
                if track == "en_gre_qwen3":
                    record["raw_response"] = content
                    record["parsed_json"] = parsed_json
                    if defect_tag is not None:
                        record["mock_defect_tag"] = defect_tag
                else:
                    thinking, answer = _extract_thinking_and_answer(content)
                    record["messages"] = task.messages + [{"role": "assistant", "content": content}]
                    if thinking:
                        record["thinking"] = thinking
                    record["answer"] = answer
                    if track == "code_future":
                        record["stub_version"] = "0.1-extensible"

                async with write_lock:
                    out_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                    out_fh.flush()
                    stats["generated_ok"] += 1
                    if defect_tag is not None:
                        stats["mock_injected_defects"] += 1
                    stats["prompt_tokens"] += prompt_toks
                    stats["completion_tokens"] += comp_toks
                    stats["total_tokens"] += prompt_toks + comp_toks

                    done_now = stats["generated_ok"]
                    if not quiet and (
                        done_now == 1 or done_now % max(1, log_interval) == 0 or done_now == len(pending)
                    ):
                        elapsed = max(time.perf_counter() - t_start, 1e-6)
                        tps = stats["completion_tokens"] / elapsed
                        rate = done_now / elapsed
                        eta = (len(pending) - done_now) / max(rate, 1e-6)
                        print(
                            f"  [{track}] {done_now + skipped_resume}/{max_samples} "
                            f"(+{done_now} new, fail={stats['failed']}) | "
                            f"{tps:7.1f} tok/s | comp_toks={stats['completion_tokens']:,} | ETA {eta:5.1f}s",
                            flush=True,
                        )

        if pending:
            await asyncio.gather(*(_process_one(t) for t in pending))

    elapsed_total = max(time.perf_counter() - t_start, 1e-6)
    stats["elapsed_sec"] = round(elapsed_total, 4)
    stats["completion_tok_per_sec"] = round(stats["completion_tokens"] / elapsed_total, 2)
    return stats


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="RTX 3090 Offline Teacher Data Extractor (OpenAI-compatible + --mock)."
    )
    p.add_argument(
        "--track",
        type=str,
        required=True,
        choices=["ko_exaone45", "en_gre_qwen3", "code_future"],
        help="Teacher data extraction track.",
    )
    p.add_argument("--base-url", type=str, default="http://127.0.0.1:8000/v1", help="OpenAI-compatible server base URL.")
    p.add_argument("--model", type=str, default=None, help="Served model name (defaults per track).")
    p.add_argument("--api-key", type=str, default="EMPTY", help="API key (local servers use EMPTY).")
    p.add_argument("--concurrency", type=int, default=4, help="Max concurrent requests.")
    p.add_argument("--max-samples", type=int, default=100, help="Total target samples for this track.")
    p.add_argument("--out", type=Path, required=True, help="Output JSONL path (supports resume).")
    p.add_argument("--stats-out", type=Path, default=None, help="Optional JSON summary output path.")
    p.add_argument("--timeout", type=float, default=120.0, help="Per-request HTTP timeout (seconds).")
    p.add_argument("--max-retries", type=int, default=3, help="Max retries on transient errors.")
    p.add_argument("--retry-backoff", type=float, default=1.5, help="Exponential backoff base.")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max-tokens", type=int, default=1536)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mock", action="store_true", help="Run offline deterministic mock generation (255H test).")
    p.add_argument(
        "--mock-bad-ratio",
        type=float,
        default=0.0,
        help="Probability [0..1] of injecting realistic defective GRE records in --mock mode.",
    )
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--quiet", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    stats = asyncio.run(
        run_extraction(
            track=args.track,
            out_path=args.out,
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
            concurrency=args.concurrency,
            max_samples=args.max_samples,
            timeout=args.timeout,
            max_retries=args.max_retries,
            retry_backoff=args.retry_backoff,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            seed=args.seed,
            mock=args.mock,
            mock_bad_ratio=args.mock_bad_ratio,
            log_interval=args.log_interval,
            quiet=args.quiet,
        )
    )
    if args.stats_out is not None:
        args.stats_out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.stats_out, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)
    if not args.quiet:
        print(f"[generate_teacher_data] Done: {json.dumps(stats, ensure_ascii=False)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
