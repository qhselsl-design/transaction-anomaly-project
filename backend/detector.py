"""
detector.py — Feature engineering + model training/scoring
연속형(V1~V28류) + 범주형(IBM Credit Card, ERP Journal Entry) 데이터 모두 지원
"""

import re
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score
from sklearn.inspection import permutation_importance
from sklearn.base import clone


class UnsupportedDataError(ValueError):
    """지원하지 않는 형식의 데이터 (필수 역할 컬럼을 찾지 못함)."""


# 응답에 담을 행 수 상한. 수십만 행을 전부 JSON으로 보내면 응답이 수십 MB가 되고
# 브라우저 표도 멈추므로, 검토 대상인 위험 상위 N건만 보낸다.
MAX_RESULT_ROWS = 1000

# 테스트셋 이상거래가 이보다 적으면 성능 지표의 통계적 신뢰도가 낮다고 경고
SMALL_SAMPLE_THRESHOLD = 30

# ---------------------------------------------------------------------------
# 공통 파싱 유틸
# ---------------------------------------------------------------------------

def parse_amount(series: pd.Series) -> pd.Series:
    """'$45.23', '₩1,000' 또는 45.23 모두 처리"""
    return pd.to_numeric(series.astype(str).str.replace(r'[^\d.\-eE]', '', regex=True), errors='coerce')

def parse_hour(series: pd.Series) -> pd.Series:
    """'14:32' → 14.533, 이미 숫자면 그대로 (벡터 연산)"""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    s = series.astype(str)
    parts = s.str.extract(r'^\s*(\d{1,2}):(\d{2})')
    hm = pd.to_numeric(parts[0], errors='coerce') + pd.to_numeric(parts[1], errors='coerce') / 60
    return hm.fillna(pd.to_numeric(s, errors='coerce'))

def parse_dow(df: pd.DataFrame, year_col, month_col, day_col) -> pd.Series:
    """Year/Month/Day → 요일 (0=Mon, 6=Sun), 벡터 연산"""
    d = pd.to_datetime(
        pd.DataFrame({
            'year': pd.to_numeric(df[year_col], errors='coerce'),
            'month': pd.to_numeric(df[month_col], errors='coerce'),
            'day': pd.to_numeric(df[day_col], errors='coerce'),
        }),
        errors='coerce',
    )
    return d.dt.dayofweek

_LABEL_TRUE = {'yes', 'true', '1', '1.0', 'y', 'fraud', 'anomaly'}
_LABEL_FALSE = {'no', 'false', '0', '0.0', 'n', 'normal'}

def parse_label(series: pd.Series) -> pd.Series:
    """'Yes'/'No', True/False, 1/0 → 1/0 (그 외는 NaN)"""
    s = series.astype(str).str.strip().str.lower()
    out = pd.Series(np.nan, index=series.index)
    out[s.isin(_LABEL_TRUE)] = 1
    out[s.isin(_LABEL_FALSE)] = 0
    return out

def is_numeric_series(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s)

def detect_currency(df: pd.DataFrame, amount_col) -> str:
    """금액 컬럼명/값을 보고 통화 기호 추정. 모르면 빈 문자열(기호 없이 숫자만 표시)."""
    if not amount_col:
        return ''
    name = str(amount_col).lower()
    if 'inr' in name or 'rupee' in name:
        return '₹'
    if 'krw' in name or '원' in name:
        return '₩'
    if 'usd' in name or 'dollar' in name:
        return '$'
    sample = df[amount_col].dropna().astype(str).head(50)
    for sym in ('$', '₩', '₹', '€', '£', '¥'):
        if sample.str.contains(re.escape(sym)).any():
            return sym
    return ''


# ---------------------------------------------------------------------------
# 프로파일 자동 판별: 연속형(V1~V28류) vs 범주형(IBM 신용카드류) vs 분개(JET)
# ---------------------------------------------------------------------------

def looks_like_id(df: pd.DataFrame, col: str) -> bool:
    # 이름 패턴으로 구조적/코드성 컬럼 배제 (계정ID, 우편번호, 업종코드, 날짜 구성요소 등)
    if re.search(r'(^|_)(id|code|no|num|account|acct|mcc|zip|merchant|year|month|day)s?($|_)', col, re.I):
        return True
    s = df[col]
    if is_numeric_series(s) and len(df) > 20:
        non_null = s.dropna()
        if len(non_null) > 0 and (non_null % 1 == 0).all():
            # 정수만으로 이루어진 컬럼은 대개 코드/ID/날짜 구성요소이지, 연속형 측정값이 아님
            # (V1~V28류의 진짜 연속형 특징은 거의 항상 소수점을 가짐)
            return True
    return False

def find_col(df: pd.DataFrame, patterns, numeric_only=False):
    for p in patterns:
        for c in df.columns:
            if p.lower() in c.lower():
                if numeric_only and not is_numeric_series(df[c]):
                    continue
                return c
    return None

def auto_map_continuous(df: pd.DataFrame) -> dict:
    """V1~V28류(연속형 수치 특징이 많은) 데이터용 필드 매핑 자동 추론."""
    amount_col = find_col(df, ['amount', 'amt'], numeric_only=True)
    time_col = find_col(df, ['time'], numeric_only=True)
    class_col = find_col(df, ['is fraud', 'is_fraud', 'fraud', 'class', 'label', 'anomaly'])

    feature_cols = [
        c for c in df.columns
        if is_numeric_series(df[c])
        and c not in (amount_col, time_col, class_col)
        and not looks_like_id(df, c)
    ]
    return {
        'amountCol': amount_col, 'timeCol': time_col, 'classCol': class_col,
        'featureCols': feature_cols,
    }


# 프로파일별 최소 요건. 이걸 못 채우면 엉뚱한 데이터(예: 매출 데이터)를
# 억지로 분석해 "전부 0점인데 상위 1%를 고위험으로 표시"하는 일이 생긴다.
MIN_CONTINUOUS_FEATURES = 3

def validate_mapping(profile: str, mapping: dict) -> list[str]:
    """프로파일에 필요한 핵심 역할 컬럼이 매핑됐는지 확인. 부족한 항목 설명 목록을 반환 (빈 목록 = 통과)."""
    problems = []
    m = mapping
    if profile == 'continuous':
        if len(m.get('featureCols') or []) < MIN_CONTINUOUS_FEATURES:
            problems.append(f'연속형 수치 특징 컬럼 {MIN_CONTINUOUS_FEATURES}개 이상')
    elif profile == 'categorical':
        if not m.get('amountCol'):
            problems.append('거래 금액')
        has_time = bool(m.get('timeCol')) or all(m.get(k) for k in ('yearCol', 'monthCol', 'dayCol'))
        if not has_time:
            problems.append('거래 시각 또는 연/월/일')
        if not any(m.get(k) for k in ('useChipCol', 'merchantCol', 'mccCol', 'errorsCol')):
            problems.append('결제방식·가맹점·업종코드·오류 중 하나')
    elif profile == 'journal':
        signals = [
            bool(m.get('approvedCol')),
            bool(m.get('debitCol') and m.get('creditCol')),
            bool(m.get('userRiskCol')),
            bool(m.get('hourCol')),
            bool(m.get('amountCol')),
        ]
        if sum(signals) < 3:
            problems.append('승인여부·차대변 계정·사용자 위험등급·시각·금액 중 3개 이상')
    return problems

def _llm_to_profile(llm_result: dict):
    mapping = llm_result["mapping"]
    p = llm_result["profile"]
    if p == "continuous":
        return "continuous", {
            "amountCol": mapping.get("amountCol"),
            "timeCol": mapping.get("timeCol"),
            "classCol": mapping.get("classCol"),
            "featureCols": mapping.get("featureCols", []),
        }
    if p == "categorical_creditcard":
        keys = ["amountCol", "timeCol", "yearCol", "monthCol", "dayCol",
                "useChipCol", "merchantCol", "mccCol", "errorsCol", "classCol"]
        return "categorical", {k: mapping.get(k) for k in keys}
    if p == "journal_entries":
        keys = ["amountCol", "hourCol", "dowCol", "postedByCol", "approvedCol",
                "debitCol", "creditCol", "userRiskCol", "classCol"]
        return "journal", {k: mapping.get(k) for k in keys}
    return None, None

def detect_profile(df: pd.DataFrame):
    """
    컬럼 구성을 보고 '연속형' / '범주형(IBM류)' / '분개(JET)' 중 어느 모듈을 쓸지 판별.
    1순위: Gemini API로 컬럼 의미를 판단 (GEMINI_API_KEY 있을 때)
    2순위(폴백): 컬럼명 패턴 + 자료형 기반 규칙
    어느 쪽도 최소 요건(validate_mapping)을 못 채우면 UnsupportedDataError.
    """
    from llm_mapper import map_columns_with_llm

    llm_result = map_columns_with_llm(df)
    if llm_result:
        profile, mapping = _llm_to_profile(llm_result)
        if profile and not validate_mapping(profile, mapping):
            mapping["mappingSource"] = "llm"
            return profile, mapping

    # 규칙 기반 폴백 (키 없음 / 호출 실패 / LLM 매핑이 최소 요건 미달)
    candidates = []
    if looks_like_journal(df):
        candidates.append(("journal", auto_map_journal(df)))
    cont = auto_map_continuous(df)
    if len(cont['featureCols']) >= 5:
        candidates.append(("continuous", cont))
    candidates.append(("categorical", auto_map_credit(df)))

    for profile, mapping in candidates:
        if not validate_mapping(profile, mapping):
            mapping["mappingSource"] = "rule"
            return profile, mapping

    last_profile, last_mapping = candidates[0]
    missing = ", ".join(validate_mapping(last_profile, last_mapping))
    raise UnsupportedDataError(
        "지원하지 않는 데이터 형식입니다. 신용카드 거래 / ERP 분개 / 연속형 수치 특징 데이터 중 "
        f"어느 유형으로도 판별되지 않았습니다. (부족한 정보: {missing})"
    )


# ---------------------------------------------------------------------------
# 범주형(IBM Credit Card) 피처 엔지니어링
# ---------------------------------------------------------------------------

CREDIT_FLAG_KEYS = [
    'lateNight', 'online', 'weekend', 'roundNumber',
    'hasErrors', 'rareMerchant', 'highAmount',
    'online_x_highAmount', 'lateNight_x_online',
    'online_x_rareMerchant', 'online_x_weekend',
]

CREDIT_FLAG_LABEL = {
    'lateNight':             '심야 거래',
    'online':                '온라인 거래',
    'weekend':               '주말 거래',
    'roundNumber':           '라운드넘버',
    'hasErrors':             '오류 발생',
    'rareMerchant':          '희귀 가맹점',
    'highAmount':            '고액 거래',
    'online_x_highAmount':   '온라인×고액',
    'lateNight_x_online':    '심야×온라인',
    'online_x_rareMerchant': '온라인×희귀가맹점',
    'online_x_weekend':      '온라인×주말',
}

def auto_map_credit(df: pd.DataFrame) -> dict:
    return {
        'amountCol':   find_col(df, ['amount', 'amt']),
        'timeCol':     find_col(df, ['time']),
        'yearCol':     find_col(df, ['year']),
        'monthCol':    find_col(df, ['month']),
        'dayCol':      find_col(df, ['day']),
        'useChipCol':  find_col(df, ['use chip', 'chip']),
        'merchantCol': find_col(df, ['merchant name', 'merchant']),
        'mccCol':      find_col(df, ['mcc']),
        'errorsCol':   find_col(df, ['errors']),
        'classCol':    find_col(df, ['is fraud', 'fraud', 'class', 'label', 'anomaly']),
    }

def build_credit_features(df: pd.DataFrame, mapping: dict):
    amount_col   = mapping.get('amountCol')
    time_col     = mapping.get('timeCol')
    year_col     = mapping.get('yearCol')
    month_col    = mapping.get('monthCol')
    day_col      = mapping.get('dayCol')
    chip_col     = mapping.get('useChipCol')
    merchant_col = mapping.get('merchantCol')
    mcc_col      = mapping.get('mccCol')
    errors_col   = mapping.get('errorsCol')

    amt  = parse_amount(df[amount_col]) if amount_col else pd.Series(np.nan, index=df.index)
    hour = parse_hour(df[time_col])     if time_col   else pd.Series(np.nan, index=df.index)
    dow  = parse_dow(df, year_col, month_col, day_col) if (year_col and month_col and day_col) else pd.Series(np.nan, index=df.index)

    # 업종(MCC) 내 금액 z-score. 라벨을 쓰지 않는 비지도 통계라 전체 모집단 기준으로 계산
    # (감사인이 모집단 전체를 보고 이상치를 찾는 것과 같은 방식)
    if mcc_col and mcc_col in df.columns:
        grp = amt.groupby(df[mcc_col])
        mcc_mean = grp.transform('mean').fillna(amt.mean())
        mcc_std  = grp.transform('std').fillna(1).replace(0, 1)
    else:
        mcc_mean = amt.mean()
        mcc_std  = amt.std() or 1

    high_amount = ((amt - mcc_mean) / mcc_std) > 2

    if merchant_col:
        freq = df[merchant_col].map(df[merchant_col].value_counts())
        rare_merchant = freq <= 2
    else:
        rare_merchant = pd.Series(False, index=df.index)

    late_night   = (hour < 6) | (hour >= 22)
    is_online    = df[chip_col].astype(str).str.contains('Online', case=False, na=False) if chip_col else pd.Series(False, index=df.index)
    is_weekend   = dow >= 5
    is_round     = (amt > 0) & (amt % 100 == 0)
    if errors_col:
        has_errors = df[errors_col].notna() & df[errors_col].astype(str).str.strip().ne('')
    else:
        has_errors = pd.Series(False, index=df.index)

    feats = pd.DataFrame({
        'lateNight':             late_night.astype(int),
        'online':                is_online.astype(int),
        'weekend':               is_weekend.astype(int),
        'roundNumber':           is_round.astype(int),
        'hasErrors':             has_errors.astype(int),
        'rareMerchant':          rare_merchant.astype(int),
        'highAmount':            high_amount.astype(int),
        'online_x_highAmount':   (is_online & high_amount).astype(int),
        'lateNight_x_online':    (late_night & is_online).astype(int),
        'online_x_rareMerchant': (is_online & rare_merchant).astype(int),
        'online_x_weekend':      (is_online & is_weekend).astype(int),
    }, index=df.index)

    return feats, amt, hour


# ---------------------------------------------------------------------------
# 연속형(V1~V28류) 피처: 컬럼 값을 그대로 사용 (스케일링은 Pipeline이 처리)
# ---------------------------------------------------------------------------

def build_continuous_features(df: pd.DataFrame, mapping: dict):
    feature_cols = mapping['featureCols']
    X_df = df[feature_cols].apply(pd.to_numeric, errors='coerce').fillna(0)
    amount_col = mapping.get('amountCol')
    time_col = mapping.get('timeCol')
    amt = parse_amount(df[amount_col]) if amount_col else pd.Series(np.nan, index=df.index)
    if time_col and is_numeric_series(df[time_col]):
        # 숫자 Time 컬럼은 "경과초"로 가정하고 시각으로 환산 (0~24시)
        hour = (df[time_col] / 3600) % 24
    elif time_col:
        hour = parse_hour(df[time_col])
    else:
        hour = pd.Series(np.nan, index=df.index)
    return X_df, amt, hour


# ---------------------------------------------------------------------------
# JET(Journal Entry Testing) — ERP 분개(전표) 데이터 피처 엔지니어링
# ---------------------------------------------------------------------------

JET_FLAG_KEYS = [
    'unapproved', 'duplicate', 'rarePair', 'highRiskUser',
    'weekend', 'lateNight', 'roundNumber',
]

JET_FLAG_LABEL = {
    'unapproved':   '미승인',
    'duplicate':    '중복전표',
    'rarePair':     '희귀 계정조합',
    'highRiskUser': '고위험 사용자',
    'weekend':      '주말 전표',
    'lateNight':    '야간/이른시간',
    'roundNumber':  '라운드넘버',
}

JOURNAL_SIGNAL_PATTERNS = [r'debit', r'credit', r'approv', r'posted.?by|preparer|작성자|담당자', r'narration|적요', r'journal']

def looks_like_journal(df: pd.DataFrame) -> bool:
    hits = sum(1 for p in JOURNAL_SIGNAL_PATTERNS if any(re.search(p, c, re.I) for c in df.columns))
    return hits >= 2

def auto_map_journal(df: pd.DataFrame) -> dict:
    return {
        'amountCol':    find_col(df, ['amount', 'amt', '금액'], numeric_only=True),
        'hourCol':      find_col(df, ['hour', '시각'], numeric_only=True),
        'dowCol':       find_col(df, ['day_of_week', 'dow', '요일'], numeric_only=True),
        'postedByCol':  find_col(df, ['posted_by', 'posted by', 'preparer', 'user_id', '작성자', '담당자']),
        'approvedCol':  find_col(df, ['approv']),
        'debitCol':     find_col(df, ['debit']),
        'creditCol':    find_col(df, ['credit']),
        'userRiskCol':  find_col(df, ['risk']),
        'classCol':     find_col(df, ['class', 'label', 'anomaly', 'fraud']),
    }

def build_journal_features(df: pd.DataFrame, mapping: dict):
    amount_col   = mapping.get('amountCol')
    hour_col     = mapping.get('hourCol')
    dow_col      = mapping.get('dowCol')
    approved_col = mapping.get('approvedCol')
    debit_col    = mapping.get('debitCol')
    credit_col   = mapping.get('creditCol')
    risk_col     = mapping.get('userRiskCol')

    amt  = parse_amount(df[amount_col]) if amount_col else pd.Series(np.nan, index=df.index)
    hour = pd.to_numeric(df[hour_col], errors='coerce') if hour_col else pd.Series(np.nan, index=df.index)

    # 주말 판정 우선순위: ① 날짜 컬럼 → ② 요일 컬럼(0~6 숫자 또는 요일명) → ③ 없으면 미판정
    date_col = next((c for c in df.columns if 'date' in str(c).lower() or '일자' in str(c)), None)
    _d = pd.to_datetime(df[date_col], errors='coerce') if date_col else None
    if _d is not None and _d.notna().mean() > 0.9:
        is_weekend = _d.dt.dayofweek >= 5
    elif dow_col and dow_col in df.columns:
        is_weekend = _weekend_from_dow(df[dow_col])
    else:
        is_weekend = pd.Series(False, index=df.index)

    is_late_night = (hour < 7) | (hour >= 20)
    is_round = (amt > 0) & (amt % 1000 == 0)

    if approved_col and approved_col in df.columns:
        approved_bool = df[approved_col].astype(str).str.strip().str.lower().isin(['true', '1', '1.0', 'yes', 'y', '승인'])
        is_unapproved = ~approved_bool
    else:
        is_unapproved = pd.Series(False, index=df.index)

    if risk_col and risk_col in df.columns:
        is_high_risk_user = df[risk_col].astype(str).str.contains('high|고위험', case=False, na=False)
    else:
        is_high_risk_user = pd.Series(False, index=df.index)

    # 중복전표 / 희귀 계정조합: 라벨을 쓰지 않는 빈도 통계라 모집단 전체 기준으로 카운트
    # (JET 실무에서도 모집단 전체를 대상으로 중복·희귀 조합을 추출함)
    if debit_col and credit_col and amount_col and all(c in df.columns for c in [debit_col, credit_col, amount_col]):
        dup_key = amt.round(2).astype(str) + '|' + df[debit_col].astype(str) + '|' + df[credit_col].astype(str)
        is_duplicate = dup_key.map(dup_key.value_counts()) > 1

        pair_key = df[debit_col].astype(str) + '→' + df[credit_col].astype(str)
        is_rare_pair = pair_key.map(pair_key.value_counts()) <= 2
    else:
        is_duplicate = pd.Series(False, index=df.index)
        is_rare_pair = pd.Series(False, index=df.index)

    feats = pd.DataFrame({
        'unapproved':   is_unapproved.astype(int),
        'duplicate':    is_duplicate.astype(int),
        'rarePair':     is_rare_pair.astype(int),
        'highRiskUser': is_high_risk_user.astype(int),
        'weekend':      is_weekend.fillna(False).astype(int),
        'lateNight':    is_late_night.fillna(False).astype(int),
        'roundNumber':  is_round.fillna(False).astype(int),
    }, index=df.index)

    return feats, amt, hour

_WEEKEND_NAMES = {'sat', 'sun', 'saturday', 'sunday', '토', '일', '토요일', '일요일'}

def _weekend_from_dow(s: pd.Series) -> pd.Series:
    """요일 컬럼 → 주말 여부. 요일명이면 이름으로, 숫자면 인코딩 범위로 판단."""
    as_str = s.astype(str).str.strip().str.lower()
    if as_str.isin(_WEEKEND_NAMES).any():
        return as_str.isin(_WEEKEND_NAMES)
    num = pd.to_numeric(s, errors='coerce')
    if num.notna().mean() > 0.9:
        lo, hi = num.min(), num.max()
        if lo == 0 and hi == 6:      # 0=월 … 6=일 (pandas/Python 관례)
            return num >= 5
        if lo == 1 and hi == 7:      # 1=월 … 7=일 (ISO 관례)
            return num >= 6
    return pd.Series(False, index=s.index)


# ---------------------------------------------------------------------------
# 모델 정의
# ---------------------------------------------------------------------------

MODELS = {
    'logistic': Pipeline([
        ('scaler', StandardScaler()),
        ('clf', LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)),
    ]),
    'decision_tree': Pipeline([
        ('clf', DecisionTreeClassifier(max_depth=5, class_weight='balanced', random_state=42)),
    ]),
    'random_forest': Pipeline([
        ('clf', RandomForestClassifier(n_estimators=200, max_depth=6, class_weight='balanced', random_state=42, n_jobs=-1)),
    ]),
    # sklearn 기본 GradientBoostingClassifier는 수십만 행에서 매우 느려서,
    # 히스토그램 기반 구현(LightGBM과 같은 방식)으로 교체
    'gradient_boosting': Pipeline([
        ('clf', HistGradientBoostingClassifier(max_iter=200, max_depth=4, learning_rate=0.05,
                                               class_weight='balanced', random_state=42)),
    ]),
}

MODEL_LABEL = {
    'logistic':          '로지스틱 회귀',
    'decision_tree':     '의사결정나무',
    'random_forest':     '랜덤포레스트',
    'gradient_boosting': '그래디언트 부스팅',
}


# ---------------------------------------------------------------------------
# 메인 분석 함수
# ---------------------------------------------------------------------------

def prepare_features(df: pd.DataFrame) -> dict:
    """
    모델 선택과 무관한, 무거운 전처리 단계 전부를 여기서 한 번에 계산.
    (프로파일 판별 + Gemini 컬럼 매핑 + 피처 엔지니어링 + 학습/검증 분리)
    이 결과를 캐싱해두면, 모델만 바꿔서 재분석할 때 이 단계를 반복하지 않아도 된다.
    """
    df = df.reset_index(drop=True)
    profile, mapping = detect_profile(df)

    if profile == 'continuous':
        X_df, amounts, hour_series = build_continuous_features(df, mapping)
        flag_label = {k: k for k in X_df.columns}
    elif profile == 'journal':
        X_df, amounts, hour_series = build_journal_features(df, mapping)
        flag_label = JET_FLAG_LABEL
    else:
        X_df, amounts, hour_series = build_credit_features(df, mapping)
        flag_label = CREDIT_FLAG_LABEL
    flag_keys = X_df.columns.tolist()

    if (X_df.nunique() <= 1).all():
        raise UnsupportedDataError(
            "모든 거래의 탐지 피처 값이 동일해 이상거래를 구분할 수 없습니다. "
            "컬럼 구성이 지원하는 데이터 유형과 맞는지 확인해 주세요."
        )

    class_col = mapping.get('classCol')
    X = X_df.values.astype(float)

    has_label = bool(class_col and class_col in df.columns)
    y = parse_label(df[class_col]).values if has_label else None
    if has_label and np.nansum(y) == 0:
        has_label = False  # 라벨 컬럼이 있어도 양성(이상) 사례가 하나도 없으면 지도학습 불가
        y = None

    train_idx = np.arange(len(df))
    test_idx  = np.arange(len(df))
    split_done = False
    if has_label:
        valid_mask = ~np.isnan(y)
        y_valid = y[valid_mask].astype(int)
        if y_valid.sum() >= 10 and (len(y_valid) - y_valid.sum()) >= 10:
            sss = StratifiedShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
            valid_indices = np.where(valid_mask)[0]
            tr, te = next(sss.split(X[valid_mask], y_valid))
            train_idx = valid_indices[tr]
            test_idx  = valid_indices[te]
            split_done = True

    test_mask = np.zeros(len(df), dtype=bool)
    test_mask[test_idx] = True

    # 연속형: 행별 top factor(=z-score 큰 특징) 미리 계산 — 모델과 무관 (벡터 연산)
    top_factors_idx = None
    if profile == 'continuous':
        Xv = X_df.values
        stds = Xv.std(axis=0)
        stds[stds == 0] = 1
        z_abs = np.abs((Xv - Xv.mean(axis=0)) / stds)
        top_factors_idx = np.argsort(-z_abs, axis=1)[:, :3]

    return {
        'df': df, 'profile': profile, 'mapping': mapping,
        'X_df': X_df, 'X': X, 'amounts': amounts, 'hour_series': hour_series,
        'flag_keys': flag_keys, 'flag_label': flag_label,
        'class_col': class_col, 'has_label': has_label, 'y': y, 'split_done': split_done,
        'train_idx': train_idx, 'test_idx': test_idx, 'test_mask': test_mask,
        'top_factors_idx': top_factors_idx,
        'currency': detect_currency(df, mapping.get('amountCol')),
    }


PERMUTATION_SAMPLE = 3000  # permutation importance 계산에 쓸 검증 행 수 상한 (속도용)

def _feature_importance(model, flag_keys, flag_label, X_test, y_test):
    """
    모델별 중요도를 '전체 대비 비중(합=1)'으로 정규화. 로지스틱은 계수 부호(방향)도 함께 반환.
    내장 중요도가 없는 모델(HistGradientBoosting)은 검증 데이터 기준 permutation importance
    (피처 값을 섞었을 때 AUC가 얼마나 떨어지는지)로 계산한다.
    """
    clf = model.named_steps['clf']
    direction = None
    if hasattr(clf, 'feature_importances_'):
        raw = np.asarray(clf.feature_importances_, dtype=float)
    elif hasattr(clf, 'coef_'):
        coef = np.asarray(clf.coef_[0], dtype=float)
        raw = np.abs(coef)
        direction = np.sign(coef)
    else:
        if len(X_test) > PERMUTATION_SAMPLE:
            sss = StratifiedShuffleSplit(n_splits=1, test_size=PERMUTATION_SAMPLE, random_state=42)
            _, idx = next(sss.split(X_test, y_test))
            X_test, y_test = X_test[idx], y_test[idx]
        try:
            pi = permutation_importance(model, X_test, y_test, scoring='roc_auc',
                                        n_repeats=3, random_state=42)
            raw = np.clip(pi.importances_mean, 0, None)
        except ValueError:
            return []
    total = raw.sum()
    share = raw / total if total > 0 else raw
    out = []
    for i in np.argsort(-share):
        item = {'key': flag_keys[i], 'label': flag_label.get(flag_keys[i], flag_keys[i]),
                'importance': float(share[i])}
        if direction is not None:
            item['direction'] = int(direction[i])
        out.append(item)
    return out


def train_and_score(bundle: dict, model_name: str = 'random_forest') -> dict:
    """
    prepare_features()가 만든 번들을 받아, 모델 학습·채점만 수행.
    같은 데이터에 대해 모델만 바꿔가며 여러 번 호출해도 전처리를 반복하지 않는다.
    """
    df = bundle['df']; profile = bundle['profile']; mapping = bundle['mapping']
    X_df = bundle['X_df']; X = bundle['X']; amounts = bundle['amounts']; hour_series = bundle['hour_series']
    flag_keys = bundle['flag_keys']; flag_label = bundle['flag_label']
    has_label = bundle['has_label']; y = bundle['y']
    train_idx = bundle['train_idx']; test_mask = bundle['test_mask']
    top_factors_idx = bundle['top_factors_idx']

    model = clone(MODELS.get(model_name, MODELS['random_forest']))

    trained = False
    if has_label and bundle['split_done']:
        model.fit(X[train_idx], y[train_idx].astype(int))
        scores = model.predict_proba(X)[:, 1]
        trained = True
    else:
        # 라벨 없으면: 연속형은 z-score 제곱 평균, 범주형은 발생한 규칙 플래그 개수로 폴백
        if profile == 'continuous':
            stds = X.std(axis=0)
            stds[stds == 0] = 1
            scores = (((X - X.mean(axis=0)) / stds) ** 2).mean(axis=1)
        else:
            scores = X.sum(axis=1)

    n_total = len(df)
    order = np.argsort(-scores, kind='stable')  # 점수 높은 순 (동점이어도 정확히 상위 N건 선택)

    risk_levels = np.full(n_total, 'Low', dtype=object)
    risk_levels[order[:max(1, int(round(n_total * 0.05)))]] = 'Medium'
    risk_levels[order[:max(1, int(round(n_total * 0.01)))]] = 'High'

    metrics = None
    auc = None
    if trained:
        y_test = y[test_mask].astype(int)
        try:
            auc = float(roc_auc_score(y_test, scores[test_mask]))
        except ValueError:
            auc = None

        test_ids = np.where(test_mask)[0]
        order_t = test_ids[np.argsort(-scores[test_ids], kind='stable')]
        n_fraud_test  = int((y_test == 1).sum())
        n_normal_test = int((y_test == 0).sum())
        scenarios = []
        for cut in [0.01, 0.05, 0.10]:
            k = max(1, int(round(len(test_ids) * cut)))
            top = order_t[:k]
            tp = int((y[top] == 1).sum())
            fp = int((y[top] == 0).sum())
            scenarios.append({
                'cut': cut, 'n': int(k), 'tp': tp,
                'recall':    tp / n_fraud_test  if n_fraud_test  > 0 else None,
                'precision': tp / (tp + fp)     if (tp + fp) > 0 else None,
                'fpr':       fp / n_normal_test if n_normal_test > 0 else None,
            })
        metrics = {
            'auc': auc,
            'totalFraud': n_fraud_test,
            'totalNormal': n_normal_test,
            'smallSample': n_fraud_test < SMALL_SAMPLE_THRESHOLD,
            'smallSampleThreshold': SMALL_SAMPLE_THRESHOLD,
            'scenarios': scenarios,
        }

    feature_importance = []
    if trained:
        feature_importance = _feature_importance(model, flag_keys, flag_label,
                                                 X[test_mask], y[test_mask].astype(int))

    # 행별 주요 요인
    #  - 범주형/분개: 발생한(값=1) 규칙 플래그 전부. 모델 중요도가 높은 순으로 정렬
    #  - 연속형: z-score 절댓값이 큰(평소와 가장 다른) 상위 3개 특징
    if profile == 'continuous':
        factor_order = None
    else:
        if feature_importance:
            rank = {f['key']: i for i, f in enumerate(feature_importance)}
            factor_order = sorted(range(len(flag_keys)), key=lambda j: rank.get(flag_keys[j], 99))
        else:
            factor_order = list(range(len(flag_keys)))

    def factors_of(i):
        if profile == 'continuous':
            return [flag_keys[j] for j in top_factors_idx[i]]
        return [flag_keys[j] for j in factor_order if X[i, j] == 1]

    # 위험 요인별 비율: 고위험+주의 전체를 대상으로 서버에서 집계 (행을 다 보내지 않으므로)
    flagged = np.where(risk_levels != 'Low')[0]
    if profile == 'continuous':
        counts_by_factor = np.bincount(top_factors_idx[flagged].ravel(), minlength=len(flag_keys))
    else:
        counts_by_factor = X[flagged].sum(axis=0)
    factor_breakdown = [
        {'factor': flag_label.get(flag_keys[j], flag_keys[j]), 'n': int(counts_by_factor[j]),
         'share': float(counts_by_factor[j] / len(flagged)) if len(flagged) else 0.0}
        for j in np.argsort(-counts_by_factor) if counts_by_factor[j] > 0
    ][:10]

    amt_v = amounts.to_numpy(dtype=float, na_value=np.nan)
    hour_v = pd.to_numeric(hour_series, errors='coerce').to_numpy(dtype=float, na_value=np.nan)
    def _num(v):
        return None if np.isnan(v) else float(v)

    result_rows = []
    for i in order[:MAX_RESULT_ROWS]:
        result_rows.append({
            'id': int(i),
            'amount': _num(amt_v[i]),
            'hour': _num(hour_v[i]),
            'score': float(scores[i]),
            'riskLevel': str(risk_levels[i]),
            'topFactors': [flag_label.get(k, k) for k in factors_of(i)],
            'actualClass': None if (y is None or np.isnan(y[i])) else int(y[i]),
            'isTestRow': bool(test_mask[i]) if trained else None,
        })

    counts = {lvl: int((risk_levels == lvl).sum()) for lvl in ['High', 'Medium', 'Low']}

    return {
        'rows': result_rows,
        'totalRows': n_total,
        'counts': counts,
        'metrics': metrics,
        'featureImportance': feature_importance,
        'factorBreakdown': factor_breakdown,
        'modelLabel': MODEL_LABEL.get(model_name, model_name),
        'modelKey': model_name,
        'trained': trained,
        'hasClass': has_label,
        'auc': auc,
        'profile': profile,
        'mappingSource': mapping.get('mappingSource', 'rule'),
        'mapping': {k: v for k, v in mapping.items() if k != 'featureCols' and k != 'mappingSource' and v},
        'currency': bundle['currency'],
    }


def analyze(df: pd.DataFrame, model_name: str = 'random_forest') -> dict:
    """
    편의 함수: 캐싱 없이 prepare_features + train_and_score를 한 번에 실행.
    캐싱을 활용하려면 main.py처럼 prepare_features()/train_and_score()를 직접 호출하세요.
    """
    bundle = prepare_features(df)
    return train_and_score(bundle, model_name)
