#!/usr/bin/env python3
"""Hot-4K / Hot-3072 Vocabulary Slot Recalibrator (Zero Vocab-Set Mutation).

Preserves the EXACT 49,152-token lossless vocabulary set and exact 48,534 BPE
merge rules of `runs/v03_prep/pruned_exaone4_48k`, permuting ONLY token IDs
so `[0 .. 4095]` (and `[0 .. 3071]`) reflects real balanced Korean / English+GRE /
C·Verilog token frequencies rather than raw EXAONE-4.0 merge ranks (which waste
~600+ Hot slots on `[unused*]`, `[extra_id_*]`, `PI:*`, and invalid partial-UTF-8
BPE merge intermediates).

Key guarantees:
1. Exact set invariance: `set(recal_vocab) == set(orig_vocab)` (49,152 tokens).
2. Exact merge invariance: `recal_merges == orig_merges` (48,534 rules).
3. Drop-in `vocab_map.json` composition (`new_to_old` -> original EXAONE 102K IDs).
4. Zero leakage: evaluation passages (`BENCHMARK_DOMAINS`, `build_parity_cases`)
   are strictly excluded from the calibration corpus.
5. Automatic online public corpus streaming (when network is available and
   `--offline` is not set) with seamless fallback to a rich built-in + local
   balanced multi-domain corpus.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from analyze_tokenizers import (
    BENCHMARK_DOMAINS,
    BYTE_TO_UNI,
    UNI_TO_BYTE,
    load_hf_tokenizer,
)
from export_tokenizer_bin import (
    build_parity_cases,
    export_parity_fixture,
    export_tokenizer_bin,
)
from prune_vocab import decode_bbpe_piece

# Essential runtime control / chat / thinking / tool tokens pinned at [0..15].
# Keeping [PAD]=0, [BOS]=1, [EOS]=2, [UNK]=3 preserves standard EXAONE-4.0 low IDs.
PINNED_CONTROL_TOKENS: tuple[str, ...] = (
    "[PAD]",
    "[BOS]",
    "[EOS]",
    "[UNK]",
    "[|endofturn|]",
    "[|user|]",
    "[|assistant|]",
    "[|system|]",
    "[|tool|]",
    "<|endoftext|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_result>",
    "</tool_result>",
)

# ---------------------------------------------------------------------------
# Rich Built-In Multi-Domain Calibration Corpus (STRICTLY zero overlap with
# BENCHMARK_DOMAINS or build_parity_cases).
# ---------------------------------------------------------------------------

BUILTIN_KO_CORPUS: list[str] = [
    # 1. Everyday Korean conversation & polite Q&A
    (
        "안녕하세요, 오늘 하루는 어떻게 보내고 계신가요? 아침에 날씨가 꽤 쌀쌀해서 따뜻한 커피를 "
        "한 잔 마시며 업무를 시작했습니다. 요즘 프로젝트 일정이 빠듯해서 우선순위를 다시 정리하고 "
        "있는데, 중요한 작업부터 차근차근 해결하면 무리 없이 마칠 수 있을 것 같아요. 점심 식사는 "
        "무엇으로 드실 계획인가요? 근처에 새로 생긴 식당이 깔끔하고 맛있다고 하더라고요. 시간 "
        "되실 때 같이 가서 이야기도 나누고 잠깐 쉬었다 오면 좋겠습니다. 감사합니다!"
    ),
    (
        "질문 주셔서 감사합니다. 처음 접하시는 분들은 용어가 생소해서 어렵게 느껴질 수 있지만, "
        "핵심 개념을 몇 가지로 나누어 보면 생각보다 간단합니다. 먼저 전체 흐름을 파악한 다음에 "
        "세부 설정을 하나씩 확인해 보시는 것을 추천드립니다. 혹시 진행하시다가 오류가 발생하거나 "
        "이해가 잘 안 되는 부분이 있으면 언제든지 다시 말씀해 주세요. 제가 단계별로 예시를 들어 "
        "자세히 설명해 드리겠습니다. 정말 수고 많으셨습니다."
    ),
    (
        "주말에는 오랜만에 친구들과 만나서 등산도 하고 맛있는 저녁도 먹었습니다. 평일 내내 모니터만 "
        "보다가 맑은 공기를 마시니까 머리가 훨씬 가벼워지는 기분이 들었어요. 다음 주부터는 시험 "
        "준비와 과제 마감이 겹쳐서 조금 바빠질 예정이지만, 하루에 30분씩이라도 꾸준히 운동하면서 "
        "컨디션을 관리하려고 합니다. 규칙적인 생활 습관이 집중력을 유지하는 데 가장 큰 도움이 "
        "된다는 것을 요즘 들어 새삼 느끼고 있습니다."
    ),
    (
        "어제 회의에서 논의된 내용을 간단히 요약해 드리겠습니다. 첫째, 사용자 인터페이스의 응답 "
        "속도를 개선하기 위해 불필요한 네트워크 요청을 줄이기로 했습니다. 둘째, 다음 배포 전까지 "
        "자동화 테스트 범위를 확대하여 회귀 버그를 사전에 차단할 계획입니다. 셋째, 고객 피드백을 "
        "바탕으로 검색 필터 기능을 보완하고 오류 안내 문구를 더 친절하게 수정하기로 결정했습니다. "
        "추가로 반영해야 할 의견이 있다면 오늘 오후 5시까지 공유해 주세요."
    ),
    (
        "서울에서 부산까지 기차를 타고 이동하면서 책을 한 권 다 읽었습니다. 창밖으로 지나가는 "
        "풍경을 바라보며 생각을 정리하니 복잡한 고민도 조금씩 명확해졌습니다. 우리가 일상에서 "
        "당연하게 지나치는 작은 선택들이 쌓여서 결국 큰 차이를 만든다는 문장이 오래 기억에 "
        "남네요. 여러분도 바쁜 일상 속에서 잠시 멈추고 자신만의 속도를 되돌아보는 시간을 가져 "
        "보시면 어떨까요? 분명 새로운 영감을 얻으실 수 있을 것입니다."
    ),
    # 2. Korean technical explanations (OS, CPU, compilers, networking, AI, databases)
    (
        "운영체제의 가상 메모리 시스템은 프로세스마다 독립된 주소 공간을 제공하여 안정성과 보안을 "
        "동시에 확보합니다. 페이지 테이블은 가상 주소를 물리 프레임으로 변환하며, 변환 비용을 줄이기 "
        "위해 CPU 내부의 TLB(Translation Lookaside Buffer) 캐시가 최근 참조된 매핑을 저장합니다. "
        "만약 요구된 페이지가 주 메모리에 존재하지 않으면 페이지 폴트 예외가 발생하고, 커널은 디스크나 "
        "스왑 영역에서 해당 페이지를 읽어 들인 뒤 프로세스의 실행을 재개합니다."
    ),
    (
        "현대 프로세서의 메모리 계층 구조는 레지스터, L1/L2/L3 캐시, 메인 메모리(DRAM), 그리고 "
        "비휘발성 저장장치로 구성됩니다. 메모리 대역폭이 병목으로 작용하는 추론 워크로드에서는 "
        "연산량(FLOPs)을 줄이는 것보다 데이터 이동량(Byte)을 최소화하는 것이 훨씬 중요합니다. "
        "데이터 지역성(시간적 지역성과 공간적 지역성)을 높이고, 캐시 라인 경계(64바이트)에 맞춰 "
        "구조체를 정렬하면 캐시 미스와 거짓 공유(False Sharing)를 크게 줄일 수 있습니다."
    ),
    (
        "대규모 언어 모델의 양자화 기법은 가중치와 활성화 값의 비트 정밀도를 낮춰 메모리 점유율과 "
        "추론 지연을 획기적으로 절감합니다. 학습 후 양자화(PTQ)는 별도의 재학습 없이 빠르게 적용할 "
        "수 있는 장점이 있지만, 2비트 이하의 극저비트 영역에서는 정확도 손실이 커질 수 있습니다. "
        "이를 극복하기 위해 양자화 인식 학습(QAT)에서는 순전파 시 이산화된 가중치를 사용하고 역전파 "
        "시 직선 통과 추정기(STE)를 통해 잠재 가중치를 갱신함으로써 표현력을 복원합니다."
    ),
    (
        "관계형 데이터베이스에서 B-트리 인덱스는 범위 검색과 정렬 연산을 로그 시간 복잡도로 처리할 수 "
        "있게 해 줍니다. 트랜잭션의 원자성, 일관성, 격리성, 지속성(ACID)을 보장하기 위해 선행 기입 "
        "로그(WAL)와 다중 버전 동시성 제어(MVCC)가 널리 활용됩니다. 읽기 작업이 쓰기 작업을 차단하지 "
        "않도록 스냅샷 격리를 적용하면 높은 동시 처리량을 유지하면서도 데이터 정합성을 지킬 수 있습니다."
    ),
    (
        "컴퓨터 네트워크에서 TCP 프로토콜은 3-웨이 핸드셰이크를 통해 연결을 수립하고, 순번과 확인 "
        "응답(ACK)을 사용하여 패킷 손실이나 순서 뒤바뀜을 복구합니다. 또한 슬라이딩 윈도우 기반의 "
        "흐름 제어와 혼잡 제어 알고리즘(Cubic, BBR 등)을 통해 송신 속도를 동적으로 조절하여 네트워크 "
        "혼잡 붕괴를 방지합니다. 반면 실시간 스트리밍이나 온라인 게임처럼 지연 시간이 치명적인 환경에서는 "
        "UDP 기반의 QUIC 프로토콜이 점차 표준으로 자리 잡고 있습니다."
    ),
    (
        "컴파일러 최적화 단계에서는 추상 구문 트리(AST)를 중간 표현(IR)으로 변환한 뒤 상수 전파, "
        "죽은 코드 제거, 루프 언롤링, 인라이닝, 자동 벡터화(SIMD) 같은 변환을 순차적으로 적용합니다. "
        "특히 정적 단일 배정(SSA) 형식은 변수의 정의와 사용 관계를 명확하게 표현해 데이터 흐름 분석을 "
        "단순화합니다. 개발자가 프로파일 기반 최적화(PGO)를 병행하면 실제 분기 예측 패턴에 맞춘 코드 "
        "배치로 명령어 캐시 적중률을 추가로 끌어올릴 수 있습니다."
    ),
    (
        "딥러닝 모델 학습 시 배치 크기를 늘리면 GPU 병렬 활용도가 높아지지만, 학습률 워밍업과 코사인 "
        "감쇠 스케줄을 적절히 조정하지 않으면 일반화 성능이 저하될 수 있습니다. 그래디언트 클리핑은 "
        "기울기 폭발을 억제하고, 가중치 감쇠(Weight Decay)는 과적합을 완화합니다. 특히 정규화 계층과 "
        "편향 파라미터에는 가중치 감쇠를 제외하는 것이 안정적인 수렴에 유리합니다."
    ),
    # 3. Korean Wikipedia / encyclopedic prose (science, history, economics, philosophy)
    (
        "대한민국의 반도체 산업은 1980년대 메모리 반도체 개발을 계기로 급속히 성장하여 세계 시장에서 "
        "핵심적인 위치를 차지하게 되었다. 미세 공정 기술의 발전과 함께 극자외선(EUV) 노광 장비, "
        "고대역폭 메모리(HBM), 첨단 패키징 기술이 차세대 경쟁력을 좌우하는 주요 요소로 부상하고 있다. "
        "이와 동시에 전력 효율과 발열 제어 문제는 모바일 기기부터 초대형 데이터센터에 이르기까지 "
        "모든 전자 시스템 설계의 최우선 과제로 다루어진다."
    ),
    (
        "경제학에서 기회비용이란 어떤 대안을 선택함으로써 포기해야 하는 다른 대안들 가운데 가장 "
        "가치가 높은 것의 효용을 의미한다. 합리적인 경제 주체는 명시적 비용뿐만 아니라 암묵적 비용까지 "
        "포함한 총 기회비용을 비교하여 의사결정을 내린다. 시장 가격이 자원의 희소성을 정확히 반영할 때 "
        "효율적인 자원 배분이 이루어지지만, 외부효과나 정보 비대칭이 존재할 경우 시장 실패가 발생할 "
        "수 있어 적절한 제도적 보완이 요구된다."
    ),
    (
        "기후 변화에 따른 지구 평균 기온 상승은 극지방 빙하 감소, 해수면 상승, 이상 기상 현상의 "
        "빈도 증가로 이어지고 있다. 국제 사회는 탄소 중립 목표를 달성하기 위해 태양광과 풍력 등 "
        "재생에너지 비중을 확대하고 에너지 저장 장치(ESS)와 지능형 전력망 구축에 투자를 집중하고 "
        "있다. 산업 공정에서의 탄소 포집 기술과 에너지 효율 개선 역시 온실가스 감축의 핵심 수단이다."
    ),
    (
        "과학적 방법론은 관찰과 가설 설정, 통제된 실험 설계, 데이터 분석, 그리고 동료 평가를 통한 "
        "재현성 검증이라는 순환적 절차로 구성된다. 어떤 이론이 과학적 지위를 유지하려면 반증 가능성을 "
        "갖추어야 하며, 새로운 관측 결과가 기존 예측과 모순될 경우 이론을 수정하거나 더 포괄적인 "
        "설명 체계로 대체해야 한다. 이러한 자기 수정 메커니즘이 과학 지식의 객관성과 누적적 발전을 "
        "가능하게 한다."
    ),
    # 4. Korean step-by-step reasoning / education / math / writing
    (
        "단계별로 문제를 풀어 보겠습니다. 먼저 주어진 조건을 정리하면 전체 거리는 120킬로미터이고, "
        "갈 때는 시속 60킬로미터, 올 때는 시속 40킬로미터로 이동했습니다. 따라서 갈 때 걸린 시간은 "
        "120 나누기 60으로 2시간이고, 올 때 걸린 시간은 120 나누기 40으로 3시간입니다. 왕복 총 거리는 "
        "240킬로미터, 총 소요 시간은 5시간이므로 평균 속력은 240 나누기 5인 시속 48킬로미터가 됩니다. "
        "단순 산술 평균인 50킬로미터와 다르다는 점에 주의해야 합니다."
    ),
    (
        "영어 독해 문제를 풀 때는 첫 문장에서 글의 핵심 주제를 파악하고, 역접 접속사(however, "
        "although, nevertheless 등) 뒤에 나오는 필자의 진짜 주장에 주목하는 것이 효과적입니다. "
        "빈칸 추론 문항에서는 빈칸 앞뒤의 인과 관계와 대조 구조를 먼저 분석한 뒤, 선택지의 어휘들이 "
        "문맥상 긍정적 뉘앙스인지 부정적 뉘앙스인지 구별하면 오답을 빠르게 소거할 수 있습니다. "
        "단어의 사전적 뜻뿐만 아니라 예문 속 쓰임새와 유의어 간의 미묘한 차이를 함께 암기하세요."
    ),
    (
        "노트북이나 데스크톱 컴퓨터를 선택할 때는 용도에 따라 CPU 코어 구성, 메모리 용량, 저장장치 "
        "속도, 배터리 수명, 무게와 발열 설계를 종합적으로 비교해야 합니다. 문서 작성과 웹 서핑 위주라면 "
        "휴대성과 저전력 효율이 중요하지만, 딥러닝 모델 학습이나 대규모 컴파일 작업이 많다면 충분한 "
        "메모리 대역폭과 냉각 성능, 그리고 전용 GPU의 VRAM 용량이 결정적인 기준이 됩니다."
    ),
    (
        "한국어의 조사와 어미는 문장의 문법적 관계와 화자의 태도를 정밀하게 드러냅니다. 예를 들어 "
        "주제 표지 '은/는'과 주격 조사 '이/가'는 정보 구조와 대조의 초점을 달리하며, 연결 어미 "
        "'-지만', '-므로', '-는데', '-도록', '-면서'는 두 절 사이의 논리적 관계를 다양하게 연결합니다. "
        "또한 높임 표현과 종결 어미('-습니다', '-해요', '-군요', '-지요', '-세요')를 상황에 맞게 "
        "구사해야 자연스럽고 정확한 한국어 대화가 완성됩니다."
    ),
]

BUILTIN_EN_GRE_CORPUS: list[str] = [
    # 1. Everyday & clear explanatory English
    (
        "Good morning! Before we start today's review, let us quickly check our goals for the week "
        "and make sure everyone has the latest documentation. Whenever a complex problem feels "
        "overwhelming, breaking it into small, verifiable milestones helps the whole team stay focused "
        "and spot subtle bugs early. Please let me know if any requirement remains unclear or if you "
        "need extra benchmark data before tomorrow's meeting."
    ),
    (
        "Over the past decade, advances in computer architecture and statistical modeling have reshaped "
        "how software engineers design everyday applications. Rather than relying solely on faster clock "
        "speeds, modern systems emphasize energy efficiency, cache locality, and careful memory layout. "
        "A well-designed algorithm can often run ten times faster on modest hardware than a careless "
        "implementation running on an expensive workstation."
    ),
    (
        "Learning a foreign language requires both consistent daily practice and active engagement with "
        "authentic reading material. Memorizing isolated definitions from a list rarely builds lasting "
        "fluency; instead, encountering unfamiliar words across varied essays, conversations, and news "
        "articles trains the brain to recognize subtle shades of meaning, tone, and collocation."
    ),
    # 2. Transfer / GRE-style academic prose & reading comprehension
    (
        "Historians have long debated whether the rapid expansion of nineteenth-century railroads was "
        "the primary catalyst of industrial growth or merely a secondary consequence of preexisting "
        "commercial demand. Whereas earlier accounts tended to portray rail networks as an indispensable "
        "engine of modernization, recent econometric analyses suggest a more nuanced picture: although "
        "cheaper freight transport undeniably lowered regional price disparities, alternative waterways "
        "could have sustained a substantial share of domestic trade at marginally higher cost."
    ),
    (
        "In cognitive psychology, the distinction between correlation and causation remains notoriously "
        "difficult to enforce in observational studies. Even when a longitudinal survey reveals a robust "
        "association between sleep duration and academic performance, confounding variables—such as "
        "socioeconomic status, daily stress, or underlying health conditions—frequently complicate any "
        "straightforward inference. Consequently, careful researchers avoid sweeping claims until "
        "randomized interventions corroborate the preliminary evidence."
    ),
    (
        "Critics initially dismissed the architect's austere concrete pavilion as an anachronistic "
        "exercise in minimalism that ignored the neighborhood's ornate Victorian heritage. Yet within "
        "a few years, its lucid proportions and pragmatic integration of natural light proved remarkably "
        "popular among residents. Paradoxically, the very restraint that detractors once condemned as "
        "sterile came to be praised as a model of civic decorum and environmental sensitivity."
    ),
    (
        "When an ecological community loses a keystone predator, the resulting trophic cascade can "
        "precipitate dramatic, unforeseen shifts across multiple levels of the food web. Herbivore "
        "populations may proliferate unchecked, depleting native vegetation and eroding riverbank stability. "
        "Nevertheless, conservation biologists caution that ecosystem restoration is seldom symmetric: "
        "simply reintroducing the absent species does not guarantee a swift return to pristine conditions, "
        "because invasive competitors often become entrenched during the intervening decades."
    ),
    (
        "Philosophers of science distinguish between theories that are genuinely explanatory and ad hoc "
        "hypotheses crafted solely to rescue a failing paradigm from anomalous observations. A cogent "
        "scientific framework makes risky, falsifiable predictions that can be tested independently; by "
        "contrast, a convoluted model padded with arbitrary exceptions may accommodate past data while "
        "offering little predictive utility. Still, history shows that stubborn anomalies occasionally "
        "signal not experimental error, but the need for a profound conceptual revolution."
    ),
    (
        "During diplomatic negotiations, overly verbose communiques often serve to mask fundamental "
        "disagreements rather than resolve them. Experienced envoys understand that strategic ambiguity "
        "can temporarily mollify domestic factions and forestall an immediate breakdown in talks; however, "
        "if vague stipulations leave core grievances unaddressed, the fragile truce is likely to prove "
        "ephemeral, giving way to renewed hostility as soon as implementation begins."
    ),
    (
        "Recent paleoclimatology records extracted from Antarctic ice cores have challenged the complacent "
        "assumption that ancient climate transitions always unfolded gradually over millennia. High-resolution "
        "isotope measurements demonstrate that abrupt shifts in atmospheric circulation occurred within mere "
        "decades, exacerbating droughts in some regions while inundating others. Far from being merely academic "
        "curiosities, these findings underscore the precarious sensitivity of nonlinear Earth systems."
    ),
    (
        "Although the novelist's early essays were celebrated for their caustic wit and polemical verve, "
        "her later memoirs adopt a far more circumspect and conciliatory tone. Rather than deriding former "
        "adversaries with sweeping invective, she examines the ambivalent motives behind political partisanship, "
        "acknowledging that even well-intentioned reformers can succumb to dogmatic certainty when insulated "
        "from skeptical scrutiny."
    ),
    (
        "In behavioral economics, empirical experiments repeatedly undermine the classical assumption that "
        "consumers evaluate financial choices with unwavering rationality. Framing effects, loss aversion, "
        "and status quo bias exert a pervasive influence on retirement savings, insurance purchases, and "
        "public health compliance. Rather than viewing these deviations as erratic noise, policy designers "
        "increasingly leverage subtle choice architecture to mitigate costly errors without resorting to "
        "onerous mandates or coercive restrictions."
    ),
    (
        "A rigorous literature review must do more than compile a desultory catalog of prior publications; "
        "it should synthesize disparate findings, delineate unresolved controversies, and identify genuine "
        "gaps in existing methodology. Reviewers are rightly skeptical of manuscripts that rely on tenuous "
        "analogies, cherry-picked citations, or specious statistical significance. Clear, parsimonious prose "
        "and transparent error analysis remain the surest indicators of scholarly probity."
    ),
]

BUILTIN_CODE_CORPUS: list[str] = [
    # 1. Idiomatic C / C++ systems & SIMD code
    """#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <string.h>

typedef struct {
    uint32_t head;
    uint32_t tail;
    uint32_t capacity;
    uint8_t* buffer;
} RingBuffer;

static inline bool ring_is_empty(const RingBuffer* rb) {
    return rb->head == rb->tail;
}

static inline size_t ring_write(RingBuffer* rb, const uint8_t* src, size_t n) {
    size_t written = 0;
    while (written < n) {
        uint32_t next = (rb->head + 1u) & (rb->capacity - 1u);
        if (next == rb->tail) {
            break;
        }
        rb->buffer[rb->head] = src[written++];
        rb->head = next;
    }
    return written;
}

int32_t dot_i8_ref(const int8_t* a, const int8_t* b, size_t len) {
    int32_t acc = 0;
    for (size_t i = 0; i < len; ++i) {
        acc += (int32_t)a[i] * (int32_t)b[i];
    }
    return acc;
}

uint32_t crc32_update(uint32_t crc, const uint8_t* data, size_t len) {
    crc = ~crc;
    for (size_t i = 0; i < len; ++i) {
        crc ^= (uint32_t)data[i];
        for (int bit = 0; bit < 8; ++bit) {
            uint32_t mask = -(crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}
""",
    # 2. SystemVerilog / Verilog RTL modules (FIFO, ALU, FSM, Cache tag)
    """// Synchronous parameterized FIFO with valid/ready handshake
module sync_fifo #(
    parameter int DATA_W = 32,
    parameter int DEPTH  = 16,
    localparam int PTR_W = $clog2(DEPTH)
) (
    input  logic              clk,
    input  logic              rst_n,
    input  logic              push_valid_i,
    output logic              push_ready_o,
    input  logic [DATA_W-1:0] push_data_i,
    output logic              pop_valid_o,
    input  logic              pop_ready_i,
    output logic [DATA_W-1:0] pop_data_o
);
    logic [DATA_W-1:0] mem [0:DEPTH-1];
    logic [PTR_W:0]    wr_ptr, rd_ptr;

    wire full  = (wr_ptr[PTR_W] != rd_ptr[PTR_W]) && (wr_ptr[PTR_W-1:0] == rd_ptr[PTR_W-1:0]);
    wire empty = (wr_ptr == rd_ptr);

    assign push_ready_o = !full;
    assign pop_valid_o  = !empty;
    assign pop_data_o   = mem[rd_ptr[PTR_W-1:0]];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wr_ptr <= '0;
            rd_ptr <= '0;
        end else begin
            if (push_valid_i && push_ready_o) begin
                mem[wr_ptr[PTR_W-1:0]] <= push_data_i;
                wr_ptr <= wr_ptr + 1'b1;
            end
            if (pop_valid_o && pop_ready_i) begin
                rd_ptr <= rd_ptr + 1'b1;
            end
        end
    end
endmodule

module riscv_alu #(
    parameter int XLEN = 32
) (
    input  logic [3:0]      alu_op_i,
    input  logic [XLEN-1:0] op_a_i,
    input  logic [XLEN-1:0] op_b_i,
    output logic [XLEN-1:0] result_o,
    output logic            zero_o
);
    always_comb begin
        unique case (alu_op_i)
            4'h0: result_o = op_a_i + op_b_i;
            4'h1: result_o = op_a_i - op_b_i;
            4'h2: result_o = op_a_i & op_b_i;
            4'h3: result_o = op_a_i | op_b_i;
            4'h4: result_o = op_a_i ^ op_b_i;
            4'h5: result_o = op_a_i << op_b_i[4:0];
            4'h6: result_o = op_a_i >> op_b_i[4:0];
            4'h7: result_o = ($signed(op_a_i) < $signed(op_b_i)) ? 32'd1 : 32'd0;
            default: result_o = '0;
        endcase
        zero_o = (result_o == '0);
    end
endmodule
""",
]

# Unseen held-out evaluation passages (completely separate from both BUILTIN_*_CORPUS
# and BENCHMARK_DOMAINS) to verify true out-of-sample Hot-4K / Hot-3072 generalization.
HELDOUT_EVAL_DOMAINS: dict[str, str] = {
    "heldout_korean": (
        "최근 온디바이스 인공지능 모델이 스마트폰과 노트북에 빠르게 보급되면서 저전력 추론 엔진의 "
        "중요성이 더욱 커지고 있습니다. 메모리 사용량을 줄이면서도 자연스러운 한국어 대화 품질을 "
        "유지하려면 토크나이저 설계와 어휘 배치가 핵심 역할을 합니다. 자주 등장하는 조사, 어미, "
        "핵심 명사를 앞쪽 핫 구간에 배치하면 대부분의 생성 단계에서 전체 어휘 행렬을 읽지 않고도 "
        "높은 신뢰도로 다음 토큰을 결정할 수 있습니다. 결국 실제 사용자 발화 분포를 반영한 빈도 "
        "재보정이 체감 응답 속도를 끌어올리는 가장 실용적인 방법입니다."
    ),
    "heldout_en_gre": (
        "Although the newly discovered archive promised to illuminate the statesman's opaque diplomatic "
        "strategy, scholars soon realized that his correspondence remained deliberately reticent on the "
        "most contentious treaties. Rather than offering a candid confession of motive, the letters "
        "frequently conflate personal ambition with civic duty, forcing historians to corroborate every "
        "assertion against independent parliamentary records. Nonetheless, even these guarded fragments "
        "refute the simplistic caricature advanced by earlier biographers."
    ),
    "heldout_code": (
        "static inline uint32_t align_up_u32(uint32_t v, uint32_t align) {\n"
        "    return (v + align - 1u) & ~(align - 1u);\n"
        "}\n\n"
        "module axi_lite_reg #(\n"
        "    parameter int ADDR_W = 8,\n"
        "    parameter int DATA_W = 32\n"
        ") (\n"
        "    input  logic              aclk, aresetn,\n"
        "    input  logic              awvalid, wvalid,\n"
        "    input  logic [ADDR_W-1:0] awaddr,\n"
        "    input  logic [DATA_W-1:0] wdata,\n"
        "    output logic [DATA_W-1:0] reg_q\n"
        ");\n"
        "    always_ff @(posedge aclk or negedge aresetn) begin\n"
        "        if (!aresetn)               reg_q <= 32'h0000_0000;\n"
        "        else if (awvalid && wvalid) reg_q <= wdata;\n"
        "    end\n"
        "endmodule\n"
    ),
}


def _has_hf_network(timeout_sec: float = 1.5) -> bool:
    """Fast fail-open DNS/TCP check so offline environments fall back in milliseconds."""
    import socket

    try:
        with socket.create_connection(("huggingface.co", 443), timeout=timeout_sec):
            return True
    except OSError:
        return False


def _try_stream_online_texts(
    lang: str,
    max_docs: int = 300,
    max_chars_per_doc: int = 2000,
) -> tuple[list[str], str | None]:
    """Attempt streaming a small public HuggingFace corpus with graceful offline fallback."""
    if not _has_hf_network():
        return [], None

    candidates: list[tuple[str, str | None, str, str]]
    if lang == "ko":
        candidates = [
            ("wikimedia/wikipedia", "20231101.ko", "train", "text"),
            ("lcw99/wikipedia-korean-20221001", None, "train", "text"),
        ]
    else:
        candidates = [
            ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text"),
            ("wikimedia/wikipedia", "20231101.en", "train", "text"),
        ]

    try:
        import os
        from datasets import load_dataset

        # Keep network timeouts brisk so offline environments fail fast cleanly
        os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "5")
        os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "8")
    except Exception:
        return [], None

    for repo_id, subset, split, text_col in candidates:
        try:
            ds = (
                load_dataset(repo_id, subset, split=split, streaming=True)
                if subset
                else load_dataset(repo_id, split=split, streaming=True)
            )
            docs: list[str] = []
            for row in ds:
                txt = row.get(text_col, "")
                if isinstance(txt, str) and len(txt.strip()) >= 80:
                    docs.append(txt[:max_chars_per_doc])
                    if len(docs) >= max_docs:
                        break
            if docs:
                label = f"hf:{repo_id}" + (f"/{subset}" if subset else "")
                return docs, label
        except Exception:
            continue
    return [], None


def _collect_local_repo_code(repo_root: Path, max_files: int = 16, max_chars: int = 12000) -> list[str]:
    """Collect local C/C++/Python source files while strictly excluding benchmark/eval files."""
    excluded_names = {
        "analyze_tokenizers.py",
        "export_tokenizer_bin.py",
        "prune_vocab.py",
        "recalibrate_hot_vocab.py",
    }
    patterns = [
        repo_root / "runtime" / "include",
        repo_root / "runtime" / "src",
        repo_root / "src" / "minicore",
    ]
    texts: list[str] = []
    for base in patterns:
        if not base.exists():
            continue
        for p in sorted(base.iterdir()):
            if not p.is_file():
                continue
            if p.name in excluded_names:
                continue
            if p.suffix not in {".c", ".h", ".cpp", ".hpp", ".py", ".sv", ".v"}:
                continue
            try:
                content = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if content.strip():
                texts.append(content[:max_chars])
            if len(texts) >= max_files:
                return texts
    return texts


def _classify_token_for_prior(
    piece: str,
    is_added: bool,
    is_special: bool,
    base_byte_pieces: set[str],
) -> str:
    """Classify each token into a linguistic/control bucket for clean Zipf prior smoothing.

    Crucially separates dead `[unused*]`/`[extra_id_*]`/`PI:*` added tokens and invalid
    multi-byte partial-UTF-8 BPE merge intermediates from real Hangul / ASCII text tokens.
    """
    if piece in PINNED_CONTROL_TOKENS:
        return "pinned_control"

    if is_added:
        # Short indentation added tokens (2..8 spaces or tabs) are useful in code!
        if not is_special and re.fullmatch(r" {2,8}|\t{1,4}", piece):
            return "ascii_text"
        return "dead_added"

    raw = decode_bbpe_piece(piece)
    if raw is None:
        return "dead_added"

    # Single raw byte 0x80..0xFF (UTF-8 byte-fallback alphabet)
    if piece in base_byte_pieces and len(raw) == 1 and raw[0] >= 0x80:
        return "raw_nonascii_byte"

    # Non-printable ASCII control bytes (except \t, \n, \r)
    if len(raw) == 1 and raw[0] < 0x20 and raw[0] not in (0x09, 0x0A, 0x0D):
        return "dead_added"

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        # Multi-byte invalid UTF-8 BPE merge intermediate (e.g., 2-byte Hangul prefix)
        return "partial_utf8_multi"

    if any(("\uac00" <= c <= "\ud7a3") or ("\u3130" <= c <= "\u318f") for c in text):
        return "hangul"

    if text.isascii():
        return "ascii_text"

    return "other_utf8"


def _evaluate_tokenizer_domains(
    tok: Any,
    domains: dict[str, str],
    hot_4k: int = 4096,
    hot_3072: int = 3072,
) -> dict[str, Any]:
    """Compute lossless round-trip, Hot-4K, and Hot-3072 hit rates across domains."""
    per_domain: dict[str, Any] = {}
    tot_toks = 0
    tot_h4 = 0
    tot_h3 = 0
    core_tot = 0
    core_h4 = 0
    core_h3 = 0

    for name, text in domains.items():
        enc = tok.encode(text, add_special_tokens=False)
        ids = [int(i) for i in enc.ids]
        decoded = tok.decode(ids, skip_special_tokens=False)
        lossless = decoded == text
        n = len(ids)
        h4 = sum(1 for i in ids if i < hot_4k)
        h3 = sum(1 for i in ids if i < hot_3072)

        per_domain[name] = {
            "lossless": lossless,
            "tokens": n,
            "hot_4k_hits": h4,
            "hot_4k_hit_pct": round(100.0 * h4 / max(n, 1), 2),
            "hot_3072_hits": h3,
            "hot_3072_hit_pct": round(100.0 * h3 / max(n, 1), 2),
        }
        tot_toks += n
        tot_h4 += h4
        tot_h3 += h3
        if name != "edge_unicode_math":
            core_tot += n
            core_h4 += h4
            core_h3 += h3

    return {
        "domains": per_domain,
        "all_lossless": all(v["lossless"] for v in per_domain.values()),
        "core_3domain_hot_4k_pct": round(100.0 * core_h4 / max(core_tot, 1), 2),
        "core_3domain_hot_3072_pct": round(100.0 * core_h3 / max(core_tot, 1), 2),
        "all_4domain_hot_4k_pct": round(100.0 * tot_h4 / max(tot_toks, 1), 2),
        "all_4domain_hot_3072_pct": round(100.0 * tot_h3 / max(tot_toks, 1), 2),
    }


def recalibrate_hot_vocab(
    src_dir: Path,
    out_dir: Path,
    report_out: Path | None = None,
    hot_vocab_size: int = 4096,
    hot_alt_size: int = 3072,
    offline: bool = False,
    max_online_docs: int = 300,
    export_bin: bool = True,
    domain_weights: tuple[float, float, float] = (0.48, 0.32, 0.20),
) -> dict[str, Any]:
    """Recalibrate [0..hot_vocab_size-1] token ordering without mutating the 49,152 vocab set."""
    src_tok_json = src_dir / "pruned_tokenizer.json"
    src_vmap_json = src_dir / "vocab_map.json"
    if not src_tok_json.exists():
        raise FileNotFoundError(f"Missing source pruned_tokenizer.json: {src_tok_json}")
    if not src_vmap_json.exists():
        raise FileNotFoundError(f"Missing source vocab_map.json: {src_vmap_json}")

    with open(src_tok_json, "r", encoding="utf-8") as f:
        src_data = json.load(f)
    with open(src_vmap_json, "r", encoding="utf-8") as f:
        src_vmap = json.load(f)

    orig_vocab: dict[str, int] = src_data["model"]["vocab"]
    orig_merges: list[Any] = src_data["model"].get("merges", [])
    orig_added: list[dict[str, Any]] = src_data.get("added_tokens", [])

    # Build complete catalog of existing 49,152 pieces -> previous ID
    added_by_piece: dict[str, dict[str, Any]] = {t["content"]: t for t in orig_added}
    piece_to_prev_id: dict[str, int] = dict(orig_vocab)
    for t in orig_added:
        piece_to_prev_id[t["content"]] = int(t["id"])

    vocab_size = len(piece_to_prev_id)
    prev_id_to_piece: list[str | None] = [None] * vocab_size
    for piece, pid in piece_to_prev_id.items():
        if not (0 <= pid < vocab_size):
            raise ValueError(f"Non-contiguous source vocab ID {pid} for {piece!r} (V={vocab_size})")
        prev_id_to_piece[pid] = piece
    if any(p is None for p in prev_id_to_piece):
        raise ValueError("Source tokenizer contains missing token IDs.")

    prev_new_to_old: list[int] = [int(x) for x in src_vmap["new_to_old"]]
    if len(prev_new_to_old) != vocab_size:
        raise ValueError(
            f"vocab_map.json new_to_old length ({len(prev_new_to_old)}) != vocab_size ({vocab_size})"
        )

    # Extract exact original BPE merge ranks (proxy for pretraining frequency within each class)
    merge_rank: dict[str, int] = {}
    for r, m in enumerate(orig_merges):
        if isinstance(m, list):
            ab = str(m[0]) + str(m[1])
        else:
            parts = str(m).split(" ")
            if len(parts) != 2:
                continue
            ab = parts[0] + parts[1]
        if ab not in merge_rank:
            merge_rank[ab] = r

    # 1. Gather balanced multi-domain calibration corpus (online streaming -> offline fallback)
    src_tok = load_hf_tokenizer(src_tok_json)
    corpus_sources: dict[str, list[str]] = {"ko": [], "en_gre": [], "code": []}
    online_ko_docs: list[str] = []
    online_en_docs: list[str] = []
    if not offline:
        online_ko_docs, ko_src = _try_stream_online_texts("ko", max_docs=max_online_docs)
        if ko_src:
            corpus_sources["ko"].append(f"{ko_src} ({len(online_ko_docs)} docs)")
        online_en_docs, en_src = _try_stream_online_texts("en", max_docs=max_online_docs)
        if en_src:
            corpus_sources["en_gre"].append(f"{en_src} ({len(online_en_docs)} docs)")

    ko_texts = list(BUILTIN_KO_CORPUS) + online_ko_docs
    corpus_sources["ko"].insert(0, f"builtin_ko ({len(BUILTIN_KO_CORPUS)} docs)")

    en_texts = list(BUILTIN_EN_GRE_CORPUS) + online_en_docs
    corpus_sources["en_gre"].insert(0, f"builtin_en_gre ({len(BUILTIN_EN_GRE_CORPUS)} docs)")

    local_code_texts = _collect_local_repo_code(ROOT)
    code_texts = list(BUILTIN_CODE_CORPUS) + local_code_texts
    corpus_sources["code"].append(f"builtin_c_verilog ({len(BUILTIN_CODE_CORPUS)} docs)")
    if local_code_texts:
        corpus_sources["code"].append(f"local_repo_code ({len(local_code_texts)} files)")

    # 2. Count exact empirical token frequencies per domain using the source 48K tokenizer
    domain_counters: dict[str, Counter[int]] = {
        "ko": Counter(),
        "en_gre": Counter(),
        "code": Counter(),
    }
    domain_totals: dict[str, int] = {}
    for d_key, docs in (("ko", ko_texts), ("en_gre", en_texts), ("code", code_texts)):
        ctr = domain_counters[d_key]
        for txt in docs:
            ids = src_tok.encode(txt, add_special_tokens=False).ids
            ctr.update(int(i) for i in ids)
        domain_totals[d_key] = sum(ctr.values())

    total_emp_tokens = sum(domain_totals.values())
    w_ko, w_en, w_code = domain_weights
    w_sum = w_ko + w_en + w_code
    w_map = {"ko": w_ko / w_sum, "en_gre": w_en / w_sum, "code": w_code / w_sum}

    # Empirical mixture probability p_emp(prev_id)
    p_emp: list[float] = [0.0] * vocab_size
    for d_key, weight in w_map.items():
        denom = float(max(domain_totals[d_key], 1))
        for tid, cnt in domain_counters[d_key].items():
            p_emp[tid] += weight * (cnt / denom)

    # 3. Compute clean class-balanced Zipf BPE prior (evicts dead added & partial-UTF-8 intermediates!)
    base_byte_pieces: set[str] = {BYTE_TO_UNI[b] for b in range(256) if BYTE_TO_UNI[b] in orig_vocab}
    piece_class: dict[str, str] = {}
    class_members: dict[str, list[tuple[int, int, str]]] = {}

    for pid in range(vocab_size):
        piece = prev_id_to_piece[pid]
        assert piece is not None
        is_added = piece in added_by_piece
        is_special = bool(added_by_piece[piece].get("special", False)) if is_added else False
        cls = _classify_token_for_prior(piece, is_added, is_special, base_byte_pieces)
        piece_class[piece] = cls
        # Rank within class by original EXAONE merge rank (base ASCII bytes ranked early)
        if piece in merge_rank:
            r_val = merge_rank[piece] + 256
        elif piece in base_byte_pieces:
            r_val = decode_bbpe_piece(piece)[0]  # type: ignore[index]
        else:
            r_val = 100_000 + pid
        class_members.setdefault(cls, []).append((r_val, pid, piece))

    # Prior weights across real text classes:
    # Hangul 0.50 (boosts Korean Hot-4K coverage substantially!), ASCII/Code 0.49, Other valid UTF-8 0.01.
    # Dead added tokens, partial UTF-8 intermediates, and raw non-ASCII bytes receive 0.0 prior!
    class_prior_weight: dict[str, float] = {
        "hangul": 0.50,
        "ascii_text": 0.49,
        "other_utf8": 0.01,
        "raw_nonascii_byte": 0.0,
        "partial_utf8_multi": 0.0,
        "dead_added": 0.0,
        "pinned_control": 0.0,
    }

    p_prior: list[float] = [0.0] * vocab_size
    zipf_s = 1.05
    zipf_tau = 15.0
    for cls, members in class_members.items():
        w_cls = class_prior_weight.get(cls, 0.0)
        if w_cls <= 0.0:
            continue
        members.sort(key=lambda x: (x[0], x[1]))
        raw_scores = [1.0 / ((rank_idx + zipf_tau) ** zipf_s) for rank_idx in range(len(members))]
        z = sum(raw_scores) or 1.0
        for (_, pid, _), sc in zip(members, raw_scores):
            p_prior[pid] = w_cls * (sc / z)

    # Dirichlet/Bayesian interpolation between measured corpus frequency & class-balanced Zipf prior.
    # Larger corpora naturally increase empirical weight (0.55 offline -> up to 0.85 online).
    emp_alpha = min(0.85, max(0.55, total_emp_tokens / (total_emp_tokens + 25_000.0)))

    # 4. Construct bijective permutation of all 49,152 pieces
    pinned_order = {tok_str: idx for idx, tok_str in enumerate(PINNED_CONTROL_TOKENS)}
    pinned_pieces: list[str] = []
    ranked_pieces: list[tuple[float, float, int, str]] = []

    for pid in range(vocab_size):
        piece = prev_id_to_piece[pid]
        assert piece is not None
        if piece in pinned_order:
            pinned_pieces.append(piece)
        else:
            score = emp_alpha * p_emp[pid] + (1.0 - emp_alpha) * p_prior[pid]
            # Secondary tie-breaker: prefer real tokens over dead/partial tokens, then original ID
            cls = piece_class[piece]
            tier_tie = 0 if cls in {"hangul", "ascii_text", "other_utf8"} else (
                1 if cls == "raw_nonascii_byte" else 2
            )
            ranked_pieces.append((-score, float(tier_tie), pid, piece))

    pinned_pieces.sort(key=lambda p: pinned_order[p])
    ranked_pieces.sort(key=lambda x: (x[0], x[1], x[2]))

    recal_ordered_pieces: list[str] = pinned_pieces + [x[3] for x in ranked_pieces]
    if len(recal_ordered_pieces) != vocab_size or set(recal_ordered_pieces) != set(piece_to_prev_id.keys()):
        raise RuntimeError("INTERNAL ERROR: Recalibration violated 49,152 exact vocab set bijection!")

    recal_piece_to_id: dict[str, int] = {p: idx for idx, p in enumerate(recal_ordered_pieces)}
    prev_to_recal: list[int] = [0] * vocab_size
    recal_to_prev: list[int] = [0] * vocab_size
    recal_new_to_old: list[int] = [0] * vocab_size
    recal_old_to_new: dict[str, int] = {}

    for new_id, piece in enumerate(recal_ordered_pieces):
        prev_id = piece_to_prev_id[piece]
        orig_102k_id = prev_new_to_old[prev_id]
        prev_to_recal[prev_id] = new_id
        recal_to_prev[new_id] = prev_id
        recal_new_to_old[new_id] = orig_102k_id
        recal_old_to_new[str(orig_102k_id)] = new_id

    # 5. Emit recalibrated `pruned_tokenizer.json` (EXACT same merges & piece set!)
    recal_data = json.loads(json.dumps(src_data))
    recal_vocab: dict[str, int] = {}
    for piece in orig_vocab:
        recal_vocab[piece] = recal_piece_to_id[piece]

    recal_added: list[dict[str, Any]] = []
    for t in orig_added:
        t_copy = dict(t)
        t_copy["id"] = recal_piece_to_id[t["content"]]
        recal_added.append(t_copy)
        if t["content"] in orig_vocab:
            recal_vocab[t["content"]] = t_copy["id"]
    recal_added.sort(key=lambda item: int(item["id"]))

    recal_data["model"]["vocab"] = recal_vocab
    recal_data["model"]["merges"] = orig_merges  # 100% UNCHANGED merge list!
    recal_data["added_tokens"] = recal_added

    out_dir.mkdir(parents=True, exist_ok=True)
    recal_tok_path = out_dir / "pruned_tokenizer.json"
    with open(recal_tok_path, "w", encoding="utf-8") as f:
        json.dump(recal_data, f, ensure_ascii=False)

    # 6. Verify 100% lossless round-trip & compare Before vs After Hot-4K / Hot-3072
    recal_tok = load_hf_tokenizer(recal_tok_path)

    # Standard 4-domain evaluation (apples-to-apples with M2/M3 REVISIONS.md)
    std_eval_domains: dict[str, str] = {
        **BENCHMARK_DOMAINS,
        "edge_unicode_math": "∑_{i=0}^{N-1} α_i · x_i ≈ 3.14159 — 日本語テスト & 🚀🔥 CPU-Native 1.58-bit!",
    }
    parity_eval_domains: dict[str, str] = dict(build_parity_cases())

    before_std = _evaluate_tokenizer_domains(src_tok, std_eval_domains, hot_vocab_size, hot_alt_size)
    after_std = _evaluate_tokenizer_domains(recal_tok, std_eval_domains, hot_vocab_size, hot_alt_size)

    before_parity = _evaluate_tokenizer_domains(src_tok, parity_eval_domains, hot_vocab_size, hot_alt_size)
    after_parity = _evaluate_tokenizer_domains(recal_tok, parity_eval_domains, hot_vocab_size, hot_alt_size)

    before_heldout = _evaluate_tokenizer_domains(src_tok, HELDOUT_EVAL_DOMAINS, hot_vocab_size, hot_alt_size)
    after_heldout = _evaluate_tokenizer_domains(recal_tok, HELDOUT_EVAL_DOMAINS, hot_vocab_size, hot_alt_size)

    if not after_std["all_lossless"] or not after_parity["all_lossless"] or not after_heldout["all_lossless"]:
        raise RuntimeError("Lossless round-trip check FAILED on recalibrated tokenizer!")

    # Verify exact segmentation invariance (piece-for-piece identical to source tokenizer!)
    for d_name, text in {**std_eval_domains, **parity_eval_domains, **HELDOUT_EVAL_DOMAINS}.items():
        orig_ids = [int(i) for i in src_tok.encode(text, add_special_tokens=False).ids]
        recal_ids = [int(i) for i in recal_tok.encode(text, add_special_tokens=False).ids]
        mapped_ids = [prev_to_recal[i] for i in orig_ids]
        if recal_ids != mapped_ids:
            raise RuntimeError(
                f"Segmentation invariance violated on '{d_name}': len {len(recal_ids)} vs {len(mapped_ids)}"
            )

    # Hot-4K / Hot-3072 slot composition stats (before vs after)
    def _slot_composition(ordered: list[str], limit: int) -> dict[str, int]:
        c: Counter[str] = Counter()
        for p in ordered[:limit]:
            c[piece_class[p]] += 1
        return dict(c)

    before_ordered = [p for p in prev_id_to_piece if p is not None]
    hot4k_comp_before = _slot_composition(before_ordered, hot_vocab_size)
    hot4k_comp_after = _slot_composition(recal_ordered_pieces, hot_vocab_size)
    hot3072_comp_before = _slot_composition(before_ordered, hot_alt_size)
    hot3072_comp_after = _slot_composition(recal_ordered_pieces, hot_alt_size)

    # 7. Save drop-in compatible `vocab_map.json`
    recal_vmap = {
        "source_tokenizer": src_vmap.get("source_tokenizer", str(src_tok_json)),
        "recalibrated_from": str(src_dir),
        "orig_vocab_size": src_vmap["orig_vocab_size"],
        "target_vocab_size": vocab_size,
        "hot_vocab_size": hot_vocab_size,
        "hot_alt_size": hot_alt_size,
        "kept_merges": len(orig_merges),
        "orig_merges": src_vmap.get("orig_merges", len(orig_merges)),
        "exact_vocab_set_preserved": True,
        "all_lossless_roundtrip": True,
        "pinned_control_count": len(pinned_pieces),
        "empirical_weight_alpha": round(emp_alpha, 4),
        "domain_weights": {"ko": w_map["ko"], "en_gre": w_map["en_gre"], "code": w_map["code"]},
        "calibration_corpus_tokens": domain_totals,
        "overall_hot_4k_hit_rate_pct": after_std["core_3domain_hot_4k_pct"],
        "overall_hot_3072_hit_rate_pct": after_std["core_3domain_hot_3072_pct"],
        "roundtrip_results": after_std["domains"],
        "new_to_old": recal_new_to_old,
        "old_to_new": recal_old_to_new,
    }
    recal_vmap_path = out_dir / "vocab_map.json"
    with open(recal_vmap_path, "w", encoding="utf-8") as f:
        json.dump(recal_vmap, f, indent=2, ensure_ascii=False)

    # 8. Export C++20 `vocab.bin` and `tokenizer_parity_fixture.bin`
    bin_info: dict[str, Any] | None = None
    fixture_info: dict[str, Any] | None = None
    if export_bin:
        bin_info = export_tokenizer_bin(recal_tok_path, out_dir / "vocab.bin")
        fixture_info = export_parity_fixture(recal_tok_path, out_dir / "tokenizer_parity_fixture.bin")

    # 9. Build detailed before/after comparison report
    comparison_table: dict[str, Any] = {}
    for d_name in std_eval_domains:
        b = before_std["domains"][d_name]
        a = after_std["domains"][d_name]
        comparison_table[d_name] = {
            "tokens": a["tokens"],
            "lossless": a["lossless"],
            "before_hot_4k_pct": b["hot_4k_hit_pct"],
            "after_hot_4k_pct": a["hot_4k_hit_pct"],
            "delta_hot_4k_pp": round(a["hot_4k_hit_pct"] - b["hot_4k_hit_pct"], 2),
            "before_hot_3072_pct": b["hot_3072_hit_pct"],
            "after_hot_3072_pct": a["hot_3072_hit_pct"],
            "delta_hot_3072_pp": round(a["hot_3072_hit_pct"] - b["hot_3072_hit_pct"], 2),
        }

    heldout_comparison: dict[str, Any] = {}
    for d_name in HELDOUT_EVAL_DOMAINS:
        b = before_heldout["domains"][d_name]
        a = after_heldout["domains"][d_name]
        heldout_comparison[d_name] = {
            "tokens": a["tokens"],
            "lossless": a["lossless"],
            "before_hot_4k_pct": b["hot_4k_hit_pct"],
            "after_hot_4k_pct": a["hot_4k_hit_pct"],
            "delta_hot_4k_pp": round(a["hot_4k_hit_pct"] - b["hot_4k_hit_pct"], 2),
            "before_hot_3072_pct": b["hot_3072_hit_pct"],
            "after_hot_3072_pct": a["hot_3072_hit_pct"],
            "delta_hot_3072_pp": round(a["hot_3072_hit_pct"] - b["hot_3072_hit_pct"], 2),
        }

    report: dict[str, Any] = {
        "src_dir": str(src_dir),
        "out_dir": str(out_dir),
        "vocab_size": vocab_size,
        "kept_merges": len(orig_merges),
        "exact_vocab_set_identical": True,
        "exact_segmentation_invariant": True,
        "all_lossless_roundtrip": True,
        "hot_vocab_size": hot_vocab_size,
        "hot_alt_size": hot_alt_size,
        "pinned_control_tokens": pinned_pieces,
        "calibration_corpus": {
            "mode": "online_plus_builtin" if (online_ko_docs or online_en_docs) else "offline_builtin_plus_local",
            "sources": corpus_sources,
            "domain_tokens": domain_totals,
            "total_tokens": total_emp_tokens,
            "unique_observed_tokens": len(
                set(domain_counters["ko"]) | set(domain_counters["en_gre"]) | set(domain_counters["code"])
            ),
            "domain_weights": w_map,
            "empirical_weight_alpha": round(emp_alpha, 4),
        },
        "slot_composition_hot_4k": {
            "before": hot4k_comp_before,
            "after": hot4k_comp_after,
        },
        "slot_composition_hot_3072": {
            "before": hot3072_comp_before,
            "after": hot3072_comp_after,
        },
        "standard_4domain_comparison": comparison_table,
        "standard_core_3domain_summary": {
            "before_hot_4k_pct": before_std["core_3domain_hot_4k_pct"],
            "after_hot_4k_pct": after_std["core_3domain_hot_4k_pct"],
            "delta_hot_4k_pp": round(
                after_std["core_3domain_hot_4k_pct"] - before_std["core_3domain_hot_4k_pct"], 2
            ),
            "before_hot_3072_pct": before_std["core_3domain_hot_3072_pct"],
            "after_hot_3072_pct": after_std["core_3domain_hot_3072_pct"],
            "delta_hot_3072_pp": round(
                after_std["core_3domain_hot_3072_pct"] - before_std["core_3domain_hot_3072_pct"], 2
            ),
        },
        "parity_fixture_4domain_before": before_parity["domains"],
        "parity_fixture_4domain_after": after_parity["domains"],
        "heldout_generalization_comparison": heldout_comparison,
        "heldout_overall_summary": {
            "before_hot_4k_pct": before_heldout["core_3domain_hot_4k_pct"],
            "after_hot_4k_pct": after_heldout["core_3domain_hot_4k_pct"],
            "delta_hot_4k_pp": round(
                after_heldout["core_3domain_hot_4k_pct"] - before_heldout["core_3domain_hot_4k_pct"], 2
            ),
            "before_hot_3072_pct": before_heldout["core_3domain_hot_3072_pct"],
            "after_hot_3072_pct": after_heldout["core_3domain_hot_3072_pct"],
            "delta_hot_3072_pp": round(
                after_heldout["core_3domain_hot_3072_pct"] - before_heldout["core_3domain_hot_3072_pct"], 2
            ),
        },
        "vocab_bin": bin_info,
        "parity_fixture": fixture_info,
    }

    if report_out is not None:
        report_out.parent.mkdir(parents=True, exist_ok=True)
        with open(report_out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

    return report


def format_comparison_table(report: dict[str, Any]) -> str:
    lines = [
        f"{'Domain':<22} | {'Toks':>4} | {'Hot-4K Before -> After (Delta)':<30} | {'Hot-3072 Before -> After (Delta)':<32}",
        "-" * 98,
    ]
    for d_name, row in report["standard_4domain_comparison"].items():
        h4 = f"{row['before_hot_4k_pct']:5.1f}% -> {row['after_hot_4k_pct']:5.1f}% ({row['delta_hot_4k_pp']:+6.2f} pp)"
        h3 = f"{row['before_hot_3072_pct']:5.1f}% -> {row['after_hot_3072_pct']:5.1f}% ({row['delta_hot_3072_pp']:+6.2f} pp)"
        lines.append(f"{d_name:<22} | {row['tokens']:>4} | {h4:<30} | {h3:<32}")
    c3 = report["standard_core_3domain_summary"]
    lines.append("-" * 98)
    h4_c = f"{c3['before_hot_4k_pct']:5.1f}% -> {c3['after_hot_4k_pct']:5.1f}% ({c3['delta_hot_4k_pp']:+6.2f} pp)"
    h3_c = f"{c3['before_hot_3072_pct']:5.1f}% -> {c3['after_hot_3072_pct']:5.1f}% ({c3['delta_hot_3072_pp']:+6.2f} pp)"
    lines.append(f"{'CORE 3-DOMAIN TOTAL':<22} | {'—':>4} | {h4_c:<30} | {h3_c:<32}")
    lines.append("")
    lines.append("Unseen Held-Out Generalization Check:")
    for d_name, row in report["heldout_generalization_comparison"].items():
        h4 = f"{row['before_hot_4k_pct']:5.1f}% -> {row['after_hot_4k_pct']:5.1f}% ({row['delta_hot_4k_pp']:+6.2f} pp)"
        h3 = f"{row['before_hot_3072_pct']:5.1f}% -> {row['after_hot_3072_pct']:5.1f}% ({row['delta_hot_3072_pp']:+6.2f} pp)"
        lines.append(f"  {d_name:<20} | {row['tokens']:>4} | {h4:<30} | {h3:<32}")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Recalibrate Hot-4K/3072 token ordering on 48K lossless EXAONE-4.0 vocab."
    )
    p.add_argument(
        "--src-dir",
        type=Path,
        default=ROOT / "runs" / "v03_prep" / "pruned_exaone4_48k",
        help="Source pruned 48K tokenizer directory (read-only).",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "runs" / "v03_prep" / "pruned_exaone4_48k_recal",
        help="Destination directory for recalibrated artifacts.",
    )
    p.add_argument(
        "--report-out",
        type=Path,
        default=ROOT / "runs" / "v03_prep" / "hot_recalibration_report.json",
        help="Path to write JSON before/after recalibration comparison report.",
    )
    p.add_argument("--hot-vocab-size", type=int, default=4096)
    p.add_argument("--hot-alt-size", type=int, default=3072)
    p.add_argument("--offline", action="store_true", help="Skip online HF dataset streaming.")
    p.add_argument("--max-online-docs", type=int, default=300)
    p.add_argument("--no-export-bin", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    report = recalibrate_hot_vocab(
        src_dir=args.src_dir,
        out_dir=args.out_dir,
        report_out=args.report_out,
        hot_vocab_size=args.hot_vocab_size,
        hot_alt_size=args.hot_alt_size,
        offline=args.offline,
        max_online_docs=args.max_online_docs,
        export_bin=not args.no_export_bin,
    )
    print(
        f"[recalibrate_hot_vocab] V={report['vocab_size']:,}, merges={report['kept_merges']:,}, "
        f"mode={report['calibration_corpus']['mode']}, "
        f"cal_tokens={report['calibration_corpus']['total_tokens']:,}"
    )
    print(f"[recalibrate_hot_vocab] Hot-4K slots before: {report['slot_composition_hot_4k']['before']}")
    print(f"[recalibrate_hot_vocab] Hot-4K slots after : {report['slot_composition_hot_4k']['after']}")
    print("\n" + format_comparison_table(report) + "\n")
    if report["vocab_bin"] is not None:
        vb = report["vocab_bin"]
        print(
            f"[recalibrate_hot_vocab] Exported {vb['output']} ({vb['total_mib']:.2f} MiB, "
            f"bos={vb['bos_id']}, eos={vb['eos_id']}, alt_eos={vb['alt_eos_id']})"
        )
    print(f"[recalibrate_hot_vocab] Report saved to {args.report_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
