# 거래내역 이상탐지 AI 어시스턴트

CSV 거래내역을 업로드하면, 데이터 성격(연속형 수치 특징 / 신용카드류 범주형 / ERP 분개 전표)을 **자동으로 판별**해 이상 거래를 탐지하고, 실제 라벨과 비교해 탐지 성능을 검증합니다. 컬럼 매핑은 Gemini API가 컬럼명·샘플값의 의미를 해석해 처리하며(실패 시 규칙 기반으로 자동 전환), 로지스틱 회귀·의사결정나무·랜덤포레스트·그래디언트 부스팅 4가지 모델을 선택해 비교할 수 있습니다.

![모델 선택, 데이터 유형 자동 판별, 탐지 성능 검증 화면](docs/images/overview.png)

<details>
<summary>화면 더 보기 — 피처 중요도·위험 요인 / 위험순 거래 목록</summary>

![피처 중요도, 위험등급 분포, 위험 요인별 비율](docs/images/importance.png)

![위험순 거래 목록 (학습/검증 구분 표시)](docs/images/transactions.png)

</details>

<sub>예시 화면: `sample_data/journal_entries.csv`(ERP 분개 전표 10,040행) · 랜덤포레스트</sub>

---

## 지원 데이터 3종 (자동 판별)

| 유형 | 설명 | 예시 |
|---|---|---|
| 연속형 | 익명화된 연속형 수치 특징(PCA류)이 많은 데이터 | Kaggle Credit Card Fraud Detection (V1~V28) |
| 신용카드(범주형) | 가맹점·업종코드·결제방식 등 구조적 정보 위주 | IBM Synthetic Credit Card Transactions |
| ERP 분개(JET) | 차변/대변 계정, 승인여부, 작성자 등이 있는 회계 거래 기록 | 사내 분개 전표 데이터 |

컬럼명이 무엇이든(한글/영어/약어 상관없이) 별도 설정 없이 CSV만 올리면 됩니다. 세 유형 중 어디에도 해당하지 않는 데이터(예: 매출 데이터)는 억지로 분석하지 않고, 부족한 정보를 알려주며 거절합니다.

---

## 검증 결과

모두 학습에 쓰지 않은 검증 데이터(held-out 30%, 층화 추출, 시드 42 고정) 기준입니다.

| 데이터 | 행 수 (검증셋 이상건) | 모델 | AUC | 상위 1% 검토 시 정밀도 | 상위 10% 검토 시 적발률 |
|---|---|---|---|---|---|
| ERP 분개 전표 (가상기업 JET 데이터) | 10,040 (151) | 그래디언트 부스팅 | 0.924 | 90% | 74% |
| ERP 분개 전표 | 10,040 (151) | 로지스틱 회귀 | 0.923 | 87% | 72% |
| Kaggle Credit Card Fraud (V1~V28) | 284,807 (148) | 랜덤포레스트 | 0.977 | 15% | 91% |
| Kaggle Credit Card Fraud | 284,807 (148) | 로지스틱 회귀 | 0.970 | 15% | 93% |
| IBM Synthetic (User0) ⚠ | 19,963 (8) | 그래디언트 부스팅 | 0.847 | 3% | 75% |

> ⚠ IBM User0 파일은 사기 거래가 전체 27건(검증셋 8건)뿐이라 지표가 몇 건 차이로 크게 흔들립니다. 화면에서도 검증셋 이상건이 30건 미만이면 경고를 띄웁니다. 성능 비교에는 ERP 분개나 Kaggle 데이터를 권장합니다.

ERP 분개 데이터에서는 **야간/이른시간 · 고위험 사용자 · 미승인** 규칙이 4개 모델 모두에서 상위 3개 요인으로 나왔습니다.

---

## 빠른 시작

### 사전 요구사항

| 항목 | 권장 버전 | 확인 명령 |
|------|-----------|-----------|
| Python | 3.10 이상 | `python --version` |
| Node.js | 18 이상 | `node --version` |
| Git | 아무 버전 | `git --version` |

### 1. 클론

```bash
git clone https://github.com/qhselsl-design/transaction-anomaly-project.git
cd transaction-anomaly-project
```

### 2. 백엔드 실행 (터미널 1)

```bash
cd backend
pip install -r requirements.txt
python -m uvicorn main:app --reload --port 8000
```

> `http://localhost:8000` 에서 `{"status":"ok"}` 응답이 오면 성공.

**(선택) Gemini 기반 컬럼 매핑을 쓰려면** `backend/.env.example`을 `backend/.env`로 복사하고 키를 넣습니다:
```
GEMINI_API_KEY=발급받은_키
```
키는 [Google AI Studio](https://aistudio.google.com)에서 무료로 발급받을 수 있습니다. **키가 없어도 서비스는 정상 동작**하며, 이 경우 컬럼명 패턴 기반 규칙 매핑으로 자동 전환됩니다.

#### 데이터 외부 전송에 대해
Gemini에는 데이터 전체가 아니라 **컬럼명 · 자료형 · 고유값 개수 · 컬럼당 샘플 값 최대 5개**만 전송됩니다. 실제 고객 데이터처럼 외부 전송이 곤란한 경우 `.env`에서 끌 수 있습니다.

| 설정 | 동작 |
|---|---|
| `LLM_MAPPING=off` | Gemini를 호출하지 않음 (규칙 기반 매핑만 사용, 외부 전송 없음) |
| `LLM_SEND_SAMPLES=off` | 샘플 값은 빼고 컬럼명·자료형·고유값 개수만 전송 |

### 3. 프론트엔드 실행 (터미널 2)

```bash
cd frontend
npm install
npm run dev
```

> 브라우저에서 `http://localhost:5173` 접속.

### 4. 데이터 준비

**바로 실행해보려면** `sample_data/` 폴더의 CSV를 화면에 업로드하세요. 별도 다운로드가 필요 없습니다.

| 파일 | 유형 | 규모 |
|---|---|---|
| `sample_data/journal_entries.csv` | ERP 분개(JET) | 10,040행, 이상 502건 — **추천** |
| `sample_data/User0_credit_card_transactions.csv` | 신용카드(범주형) | 19,963행, 사기 27건 (소표본 경고가 뜨는 예시) |

연속형 데이터인 [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)(`creditcard.csv`, 약 150MB)은 GitHub 파일 크기 제한(100MB)을 넘어서 포함하지 않았습니다. 링크에서 받아 업로드하면 됩니다. IBM 데이터 전체는 [IBM Synthetic Credit Card Transactions](https://www.kaggle.com/datasets/ealtman2019/credit-card-transactions)에서 받을 수 있습니다.

UTF-8과 CP949(엑셀에서 저장한 한글 CSV) 인코딩을 모두 지원합니다.

### 5. 테스트 (선택)

```bash
cd backend
pip install -r requirements-dev.txt
python -m pytest
```
외부 데이터나 API 키 없이 합성 데이터로 파싱·프로파일 판별·지원 외 데이터 거절·4개 모델 학습·지표 계산을 검증합니다.

---

## 자주 겪는 오류

### PowerShell에서 npm이 안 될 때
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### `npm : ... npm.ps1 파일을 로드할 수 없습니다` (보안 오류)
위와 동일한 명령으로 실행 정책을 바꾸면 해결됩니다. 또는 VS Code 터미널을 Command Prompt로 전환해서 실행해도 됩니다.

### `uvicorn` 명령을 못 찾을 때
```bash
python -m uvicorn main:app --reload --port 8000
```
처럼 `python -m`을 앞에 붙여 모듈로 실행하면 PATH 문제와 무관하게 동작합니다.

### `[llm_mapper] Gemini 호출 실패` 로그가 뜰 때
- `.env` 파일이 `backend` 폴더 바로 안에 있는지, 파일명이 정확히 `.env`인지 확인 (`.env.txt`처럼 확장자가 붙어있지 않은지 파일 탐색기에서 "파일 확장명 표시" 켜서 확인)
- 키 형식 확인: `GEMINI_API_KEY=키값` (따옴표·공백 없이)
- 그래도 실패해도 규칙 기반 매핑으로 자동 전환되어 서비스는 계속 동작합니다.

### 첫 분석은 느리고 모델을 바꾸면 빨라질 때
정상입니다. 모델을 바꾸면 이미 올린 파일로 자동 재분석하는데, 서버가 전처리 결과(컬럼 매핑, 피처 엔지니어링)를 캐싱해 재사용합니다. 28만 행 데이터 기준 첫 분석은 30초~1분 반 정도 걸립니다.

### "지원하지 않는 데이터 형식입니다" 오류
금액·시각·결제방식(신용카드), 승인여부·차대변 계정·위험등급(분개) 같은 핵심 컬럼을 찾지 못한 경우입니다. 메시지에 부족한 정보가 표시되니 컬럼 구성을 확인하세요.

---

## 프로젝트 구조

```
transaction-anomaly-project/
├── backend/
│   ├── main.py          # FastAPI 서버 (POST /analyze), 전처리 결과 캐싱
│   ├── detector.py      # 프로파일 판별 + 피처 엔지니어링 + 4종 모델 학습
│   ├── llm_mapper.py    # Gemini API 기반 컬럼 시맨틱 매핑 (규칙 기반 폴백 포함)
│   ├── tests/           # pytest 단위 테스트 (합성 데이터)
│   ├── requirements.txt
│   ├── requirements-dev.txt
│   └── .env.example     # 환경변수 예시 (.env는 git에 포함 안 됨)
├── frontend/
│   ├── src/
│   │   └── App.jsx      # React UI (fetch만, ML 로직 없음)
│   ├── vite.config.js   # /api → localhost:8000 프록시
│   └── package.json
├── sample_data/         # 바로 실행해볼 수 있는 샘플 CSV 2종
├── docs/images/         # README 스크린샷
└── README.md
```

---

## 탐지 방식

### 연속형 데이터
V1~V28류 수치 특징을 그대로 모델에 투입. 라벨이 있으면 지도학습(로지스틱 회귀 등), 없으면 z-score 기반 통계적 이상치 탐지로 자동 전환.

### 신용카드(범주형) 데이터 — 7+4개 피처
| 피처 | 판단 기준 |
|------|-----------|
| 심야 거래 | 22:00 ~ 06:00 |
| 온라인 거래 | Use Chip = "Online Transaction" |
| 주말 거래 | 토·일요일 |
| 라운드넘버 | 금액이 100 단위 정수 |
| 오류 발생 | Errors? 컬럼 non-empty |
| 희귀 가맹점 | 데이터 내 등장 횟수 ≤ 2 |
| 고액 거래 | 업종(MCC) 내 z-score > 2 |
| 교호작용 4개 | 온라인×고액, 심야×온라인, 온라인×희귀가맹점, 온라인×주말 |

### ERP 분개(JET) 데이터 — 7개 감사 규칙
미승인 · 중복전표 · 희귀 계정조합 · 고위험 사용자 · 주말 전표 · 야간/이른시간 · 라운드넘버.
실제 감사 기법(Journal Entry Testing)을 규칙화한 것으로, 라벨이 있으면 규칙별 가중치를 로지스틱 회귀로 데이터 기반 학습합니다.

---

## 참고 지표

탐지 성능은 "점수 상위 몇 %를 검토하느냐"(상위 1% / 5% / 10%) 기준으로 3단계 시나리오를 제공합니다. 감사인이 검토할 수 있는 건수가 한정돼 있다는 실무 제약을 반영한 방식입니다. 위험등급도 같은 기준으로 상위 1%는 고위험, 상위 1~5%는 주의로 표시합니다.

| 지표 | 의미 |
|---|---|
| 적발률 (Recall) | 실제 이상거래 중 몇 %를 잡았나 |
| 정밀도 (Precision) | 고위험 판정 중 몇 %가 진짜였나 |
| 오인확률 (FPR) | 정상거래를 잘못 분류한 비율 |

성능 지표는 항상 모델 학습에 쓰지 않은 held-out 30% 데이터로만 계산합니다. 거래 목록에는 학습/검증 구분이 표시되며, "검증 데이터만 보기"로 걸러볼 수 있습니다.

피처 중요도는 모델별로 계산 방식이 다릅니다 — 로지스틱 회귀는 표준화 계수 크기(▲▼로 방향 표시), 의사결정나무·랜덤포레스트는 Gini 불순도 감소량, 그래디언트 부스팅은 검증 데이터 기준 permutation importance. 모두 합이 100%가 되도록 정규화해 표시합니다.

---

## 한계 및 다음 단계

- 중복전표·희귀 계정조합·희귀 가맹점·업종 내 고액 여부는 **모집단 전체**의 빈도/통계로 계산합니다. 라벨은 쓰지 않으므로 정답 누수는 아니지만, 검증 데이터의 분포 정보가 피처에 일부 반영됩니다. (감사인이 모집단 전체를 대상으로 JET을 수행하는 방식과 같다고 보고 이렇게 설계했습니다.)
- 학습/검증을 무작위로 나눕니다. 실제 운영처럼 "과거로 학습해 미래를 예측"하는 시간 순 분할은 아직 적용하지 않았습니다.
- 응답에는 위험 점수 상위 1,000건만 담습니다 (수십만 행을 모두 보내면 응답이 수십 MB가 되어 화면이 멈춤). 등급별 건수와 요인별 비율은 전체 기준으로 집계합니다.
- 서버 캐시는 인메모리 방식이라 서버를 재시작하면 사라집니다 (데모·로컬 실행용).
- 계정ID·우편번호 등 익명화된 값의 실제 의미까지는 추정하지 않음 (근거 없는 추정은 신뢰도를 해친다고 판단해 의도적으로 제외)
