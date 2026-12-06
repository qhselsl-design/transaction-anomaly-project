"""
detector.py 단위 테스트 — 외부 데이터·API 없이 합성 데이터로 검증.
실행: cd backend && python -m pytest
"""

import numpy as np
import pandas as pd
import pytest

import detector
from detector import (
    UnsupportedDataError, parse_amount, parse_hour, parse_label, prepare_features,
    train_and_score, detect_currency, _weekend_from_dow, MAX_RESULT_ROWS,
)


@pytest.fixture(autouse=True)
def no_llm(monkeypatch):
    """테스트는 항상 규칙 기반 매핑으로 (Gemini 호출 금지)."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)


def make_credit_df(n=2000, n_fraud=60, seed=0):
    rng = np.random.default_rng(seed)
    fraud = np.zeros(n, dtype=bool)
    fraud[rng.choice(n, n_fraud, replace=False)] = True
    hours = np.where(fraud, rng.integers(0, 5, n), rng.integers(8, 21, n))
    chip = np.where(fraud, "Online Transaction", rng.choice(["Swipe Transaction", "Chip Transaction"], n))
    return pd.DataFrame({
        "Year": 2020, "Month": rng.integers(1, 13, n), "Day": rng.integers(1, 28, n),
        "Time": [f"{h:02d}:{m:02d}" for h, m in zip(hours, rng.integers(0, 60, n))],
        "Amount": [f"${a:.2f}" for a in rng.gamma(2, 40, n)],
        "Use Chip": chip,
        "Merchant Name": rng.integers(0, 50, n),
        "MCC": rng.choice([5411, 5300, 5812], n),
        "Errors?": np.where(rng.random(n) < 0.02, "Bad PIN", None),
        "Is Fraud?": np.where(fraud, "Yes", "No"),
    })


def make_journal_df(n=2000, n_anom=100, seed=1):
    rng = np.random.default_rng(seed)
    anom = np.zeros(n, dtype=int)
    anom[rng.choice(n, n_anom, replace=False)] = 1
    return pd.DataFrame({
        "journal_id": [f"JE{i:06d}" for i in range(n)],
        "entry_date": pd.Timestamp("2023-04-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D"),
        "entry_hour": np.where(anom == 1, rng.choice([2, 3, 22], n), rng.integers(9, 18, n)),
        "posted_by": rng.choice([f"USR{i:03d}" for i in range(20)], n),
        "user_risk_level": np.where(anom == 1, "high", rng.choice(["low", "medium"], n)),
        "debit_account": rng.choice([1001, 2001, 3001], n),
        "credit_account": rng.choice([4001, 5001], n),
        "amount_inr": rng.integers(1, 500, n) * 100.0,
        "is_approved": np.where(anom == 1, False, True),
        "is_anomaly": anom,
    })


# --- 파싱 유틸 ---------------------------------------------------------------

def test_parse_amount_handles_symbols():
    out = parse_amount(pd.Series(["$1,234.50", "45", None, "₩1,000"]))
    assert out.iloc[0] == pytest.approx(1234.5)
    assert out.iloc[1] == 45
    assert np.isnan(out.iloc[2])
    assert out.iloc[3] == 1000


def test_parse_hour_hhmm_and_numeric():
    assert parse_hour(pd.Series(["14:30"])).iloc[0] == pytest.approx(14.5)
    assert parse_hour(pd.Series([7, 23])).tolist() == [7.0, 23.0]


def test_parse_label_variants():
    out = parse_label(pd.Series(["Yes", "no", True, 0, 1, "?"]))
    assert out.tolist()[:5] == [1, 0, 1, 0, 1]
    assert np.isnan(out.iloc[5])


def test_weekend_from_dow_encodings():
    assert _weekend_from_dow(pd.Series([0, 1, 2, 3, 4, 5, 6])).tolist() == [False] * 5 + [True] * 2
    assert _weekend_from_dow(pd.Series([1, 2, 3, 4, 5, 6, 7])).tolist() == [False] * 5 + [True] * 2
    assert _weekend_from_dow(pd.Series(["Mon", "Sat", "일요일"])).tolist() == [False, True, True]


def test_detect_currency():
    df = pd.DataFrame({"amount_inr": [1.0], "Amount": ["$3.00"], "value": [1.0]})
    assert detect_currency(df, "amount_inr") == "₹"
    assert detect_currency(df, "Amount") == "$"
    assert detect_currency(df, "value") == ""


# --- 프로파일 판별 / 지원하지 않는 데이터 --------------------------------------

def test_credit_profile_detected():
    bundle = prepare_features(make_credit_df())
    assert bundle["profile"] == "categorical"
    assert bundle["mapping"]["classCol"] == "Is Fraud?"
    assert bundle["currency"] == "$"


def test_journal_profile_detected():
    bundle = prepare_features(make_journal_df())
    assert bundle["profile"] == "journal"
    assert bundle["currency"] == "₹"


def test_unsupported_data_rejected():
    """매출 데이터처럼 지원 유형이 아니면 억지로 분석하지 않고 거절해야 한다."""
    df = pd.DataFrame({
        "Order ID": [f"O{i}" for i in range(200)],
        "Region": np.random.default_rng(0).choice(["East", "West"], 200),
        "Product Name": ["Pen"] * 200,
    })
    with pytest.raises(UnsupportedDataError):
        prepare_features(df)


# --- 학습·평가 ---------------------------------------------------------------

@pytest.mark.parametrize("model", list(detector.MODELS))
def test_all_models_train_and_score(model):
    result = train_and_score(prepare_features(make_credit_df()), model)
    assert result["trained"] is True
    assert result["metrics"]["auc"] > 0.8  # 합성 데이터는 신호가 뚜렷하므로 충분히 높아야 함
    shares = [f["importance"] for f in result["featureImportance"]]
    assert sum(shares) == pytest.approx(1.0)
    assert shares == sorted(shares, reverse=True)


def test_metrics_only_use_test_rows():
    bundle = prepare_features(make_journal_df())
    result = train_and_score(bundle, "logistic")
    n_test = int(bundle["test_mask"].sum())
    assert result["metrics"]["totalFraud"] + result["metrics"]["totalNormal"] == n_test
    assert n_test == pytest.approx(0.3 * len(bundle["df"]), abs=2)
    for sc in result["metrics"]["scenarios"]:
        assert sc["n"] == max(1, round(n_test * sc["cut"]))


def test_small_sample_flag():
    result = train_and_score(prepare_features(make_credit_df(n_fraud=20)), "logistic")
    assert result["metrics"]["totalFraud"] == 6
    assert result["metrics"]["smallSample"] is True


def test_unlabeled_falls_back_to_rule_score():
    df = make_journal_df().drop(columns=["is_anomaly"])
    result = train_and_score(prepare_features(df), "random_forest")
    assert result["trained"] is False
    assert result["metrics"] is None
    assert result["counts"]["High"] == round(len(df) * 0.01)


def test_result_rows_are_capped_and_sorted():
    df = make_credit_df(n=MAX_RESULT_ROWS + 500)
    result = train_and_score(prepare_features(df), "decision_tree")
    assert result["totalRows"] == len(df)
    assert len(result["rows"]) == MAX_RESULT_ROWS
    scores = [r["score"] for r in result["rows"]]
    assert scores == sorted(scores, reverse=True)
    assert sum(result["counts"].values()) == len(df)
