"""
main.py — FastAPI 서버
실행: python -m uvicorn main:app --reload --port 8000
"""

import io
import hashlib
import os
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware

load_dotenv(Path(__file__).with_name(".env"))

from detector import prepare_features, train_and_score, MODEL_LABEL, UnsupportedDataError  # noqa: E402

app = FastAPI(title="거래내역 이상탐지 API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:4173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 업로드 크기 상한 (기본 300MB, 환경변수로 조정 가능)
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "300"))

# ---------------------------------------------------------------------------
# 전처리 결과 캐시 (파일 내용 해시 -> prepare_features() 결과 번들)
# 같은 파일로 모델만 바꿔 재분석할 때, CSV 파싱·Gemini 컬럼매핑·피처엔지니어링을
# 반복하지 않기 위한 캐시. 데모/로컬 실행 기준의 단순한 인메모리 LRU 캐시.
# ---------------------------------------------------------------------------
_CACHE: dict[str, dict] = {}
_CACHE_TIMES: dict[str, float] = {}
_CACHE_MAX_ITEMS = 5


def _cache_put(key: str, bundle: dict):
    _CACHE[key] = bundle
    _CACHE_TIMES[key] = time.time()
    if len(_CACHE) > _CACHE_MAX_ITEMS:
        oldest_key = min(_CACHE_TIMES, key=_CACHE_TIMES.get)
        _CACHE.pop(oldest_key, None)
        _CACHE_TIMES.pop(oldest_key, None)


def _read_csv(contents: bytes) -> pd.DataFrame:
    """UTF-8(BOM 포함) → CP949(엑셀에서 저장한 한글 CSV) 순으로 시도."""
    last_err = None
    for enc in ("utf-8-sig", "cp949"):
        try:
            return pd.read_csv(io.BytesIO(contents), encoding=enc, low_memory=False)
        except UnicodeDecodeError as e:
            last_err = e
    raise ValueError(f"인코딩을 인식할 수 없습니다 (UTF-8 / CP949 지원): {last_err}")


@app.get("/")
def root():
    return {"status": "ok", "models": list(MODEL_LABEL.keys())}


@app.get("/models")
def get_models():
    return [{"key": k, "label": v} for k, v in MODEL_LABEL.items()]


# 무거운 동기 연산(pandas/sklearn)을 하므로 async가 아닌 일반 def로 둔다.
# FastAPI가 스레드풀에서 실행해, 분석 중에도 서버의 다른 요청이 막히지 않는다.
@app.post("/analyze")
def analyze_endpoint(
    file: UploadFile = File(...),
    model: str = Form(default="random_forest"),
):
    if not (file.filename or "").lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="CSV 파일만 지원합니다.")
    if model not in MODEL_LABEL:
        raise HTTPException(status_code=400, detail=f"지원하지 않는 모델: {model}")

    contents = file.file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if len(contents) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"파일이 너무 큽니다 (최대 {MAX_UPLOAD_MB}MB).")

    file_hash = hashlib.md5(contents).hexdigest()
    cached = file_hash in _CACHE

    if cached:
        # 같은 파일을 이미 분석한 적 있음 -> 무거운 전처리(파싱/Gemini매핑/피처엔지니어링) 재사용
        bundle = _CACHE[file_hash]
        _CACHE_TIMES[file_hash] = time.time()  # LRU 갱신
    else:
        try:
            df = _read_csv(contents)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"CSV 파싱 오류: {e}")

        if len(df) == 0:
            raise HTTPException(status_code=400, detail="빈 파일입니다.")

        try:
            bundle = prepare_features(df)
        except UnsupportedDataError as e:
            raise HTTPException(status_code=422, detail=str(e))
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"전처리 오류: {e}")

        _cache_put(file_hash, bundle)

    try:
        result = train_and_score(bundle, model_name=model)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"분석 오류: {e}")

    result["cached"] = cached  # 참고용: 전처리 캐시를 재사용했는지
    return result
