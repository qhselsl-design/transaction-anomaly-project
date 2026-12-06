"""
llm_mapper.py — Gemini API 기반 컬럼 시맨틱 매핑

컬럼명이 뭐든(한글/영어/약어), 컬럼명 + 샘플 값을 LLM에게 보여주고
"이 데이터가 연속형/범주형(신용카드류) 중 뭔지, 각 역할(금액/시간/라벨 등)이
어느 컬럼인지"를 판단시킨다. 이름 패턴 하드코딩 대신 의미 기반으로 매핑하는 게 핵심.

API 키가 없거나 호출이 실패하면 None을 반환한다 -> 호출부(detector.py)에서
기존 규칙 기반 매핑으로 자동 폴백하므로, 이 모듈이 없어도 서비스는 정상 동작한다.

[데이터 외부 전송 관련]
Gemini에는 데이터 전체가 아니라 "컬럼명 + 자료형 + 고유값 개수 + 컬럼당 샘플 최대 5개"만 보낸다.
실제 고객 데이터처럼 외부 전송이 곤란한 경우를 위해 환경변수로 제어할 수 있다.
  - LLM_MAPPING=off      : Gemini를 아예 호출하지 않음 (규칙 기반 매핑만 사용)
  - LLM_SEND_SAMPLES=off : 샘플 값은 빼고 컬럼명·자료형·고유값 개수만 전송
"""

import os
import json
import requests
import pandas as pd

GEMINI_MODEL = "gemini-flash-lite-latest"
GEMINI_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"

# 검증 대상 매핑 키 (LLM 응답에 이 컬럼명들이 실제 df에 존재하는지 검증할 때 사용)
MAPPING_SCHEMA_KEYS = [
    "amountCol", "timeCol", "yearCol", "monthCol", "dayCol",
    "classCol", "useChipCol", "merchantCol", "mccCol", "errorsCol",
    "hourCol", "dowCol", "postedByCol", "approvedCol", "debitCol", "creditCol", "userRiskCol",
]

SYSTEM_PROMPT = """당신은 거래 데이터 CSV의 컬럼을 분석하는 도우미입니다.
주어진 컬럼명과 각 컬럼의 샘플 값을 보고, 아래 세 가지 데이터 유형 중 어느 것에 가장 가까운지 판단하세요:

- "continuous": 익명화된 연속형 수치 특징이 많은 데이터 (예: PCA로 변환된 V1~V28류 변수, 센서 측정값 등. 소수점이 있고 컬럼마다 값이 거의 다 다름)
- "categorical_creditcard": 신용카드/거래 기록 데이터 (가맹점명, 업종코드, 결제방식, 날짜 구성요소 등 범주형/구조적 정보 위주)
- "journal_entries": ERP 회계 분개(전표) 데이터 (차변/대변 계정, 전표 승인여부, 작성자, 사용자 위험등급 등이 있는 회계 거래 기록)

그리고 아래 역할에 해당하는 컬럼이 있으면 정확한 컬럼명을 매핑하세요 (없으면 null):
- amountCol: 거래 금액
- timeCol: 시간 (경과초 숫자, 또는 "14:32" 같은 HH:MM 형식) — continuous/categorical_creditcard용
- yearCol, monthCol, dayCol: 연/월/일이 분리된 컬럼 — categorical_creditcard용
- classCol: 실제 이상거래/사기 여부를 나타내는 정답 라벨 컬럼
- useChipCol: 결제 수단/거래 방식 — categorical_creditcard용
- merchantCol: 가맹점명 또는 가맹점 ID — categorical_creditcard용
- mccCol: 업종 코드 — categorical_creditcard용
- errorsCol: 오류 발생 여부 — categorical_creditcard용
- hourCol: 시각 (0~23의 숫자) — journal_entries용
- dowCol: 요일 — journal_entries용
- postedByCol: 전표 작성자/담당자 — journal_entries용
- approvedCol: 승인 여부 — journal_entries용
- debitCol: 차변 계정 — journal_entries용
- creditCol: 대변 계정 — journal_entries용
- userRiskCol: 작성자/사용자 위험등급 — journal_entries용

profile이 "continuous"인 경우, 그 외 숫자형 컬럼 중 연속형 특징으로 쓸만한 것들을
featureCols 배열에 컬럼명 목록으로 담으세요. 단, 계정ID·우편번호·순번처럼
값 자체가 범주/식별자일 뿐 크기 비교가 의미 없는 컬럼은 featureCols에서 제외하세요.
(continuous가 아니면 featureCols는 빈 배열로 두세요.)

반드시 아래 JSON 형식으로만 답하세요. 다른 설명은 붙이지 마세요.
{
  "profile": "continuous 또는 categorical_creditcard 또는 journal_entries",
  "mapping": {
    "amountCol": "실제 컬럼명 또는 null",
    "timeCol": "...", "yearCol": "...", "monthCol": "...", "dayCol": "...",
    "classCol": "...", "useChipCol": "...", "merchantCol": "...",
    "mccCol": "...", "errorsCol": "...",
    "hourCol": "...", "dowCol": "...", "postedByCol": "...", "approvedCol": "...",
    "debitCol": "...", "creditCol": "...", "userRiskCol": "...",
    "featureCols": ["continuous일 때만 채움", "..."]
  }
}
"""


def _env_off(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("0", "off", "false", "no")


def _describe_columns(df: pd.DataFrame, n_samples: int = 5, send_samples: bool = True) -> str:
    lines = []
    for col in df.columns:
        dtype = str(df[col].dtype)
        nunique = df[col].nunique()
        line = f"- {col} (dtype={dtype}, 고유값={nunique}개)"
        if send_samples:
            samples = df[col].dropna().astype(str).unique()[:n_samples].tolist()
            line += f": 예시={samples}"
        lines.append(line)
    return "\n".join(lines)


def map_columns_with_llm(df: pd.DataFrame) -> dict | None:
    """
    성공 시: {"profile": "continuous" | "categorical_creditcard" | "journal_entries", "mapping": {...}}
    실패(키 없음/호출 오류/파싱 실패) 시: None
    """
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key or _env_off("LLM_MAPPING"):
        return None

    column_desc = _describe_columns(df, send_samples=not _env_off("LLM_SEND_SAMPLES"))
    user_prompt = f"컬럼 목록:\n{column_desc}\n\n전체 행 수: {len(df)}"

    body = {
        "contents": [{"parts": [{"text": SYSTEM_PROMPT + "\n\n" + user_prompt}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0},
    }

    try:
        resp = requests.post(GEMINI_URL, params={"key": api_key}, json=body, timeout=20)
        resp.raise_for_status()
        data = resp.json()
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(text)

        profile = parsed.get("profile")
        mapping = parsed.get("mapping", {}) or {}

        # 환각 방지: LLM이 지어낸 컬럼명이 실제 df에 없으면 제거
        cols = set(df.columns)
        for k in MAPPING_SCHEMA_KEYS:
            if mapping.get(k) not in cols:
                mapping[k] = None
        mapping["featureCols"] = [c for c in (mapping.get("featureCols") or []) if c in cols]

        if profile not in ("continuous", "categorical_creditcard", "journal_entries"):
            return None

        return {"profile": profile, "mapping": mapping}
    except Exception as e:
        print(f"[llm_mapper] Gemini 호출 실패, 규칙 기반 매핑으로 폴백합니다: {e}")
        return None
