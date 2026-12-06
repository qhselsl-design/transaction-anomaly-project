import React, { useState, useMemo, useRef } from "react";
import {
  ResponsiveContainer, BarChart, Bar, XAxis, YAxis,
  CartesianGrid, Tooltip, Cell,
} from "recharts";

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------
const RISK_COLOR  = { High: "#B23A48", Medium: "#C98A2B", Low: "#2E7D6B", "N/A": "#9CA3AF" };
const RISK_LABEL  = { High: "고위험", Medium: "주의", Low: "정상" };

const PROFILE_LABEL = {
  continuous: "연속형 수치 특징 (예: PCA 변수)",
  categorical: "신용카드 거래 (범주형)",
  journal: "ERP 분개(전표) 데이터",
};

const MODELS = [
  { key: "logistic",          label: "로지스틱 회귀",    desc: "해석 가능한 선형 모델. 각 플래그의 기여도를 계수로 확인할 수 있어 감사 보고서 작성에 유리." },
  { key: "decision_tree",     label: "의사결정나무",     desc: "규칙을 트리 구조로 학습. '온라인이면서 고액이면 → 위험' 같은 IF-THEN 규칙으로 설명 가능." },
  { key: "random_forest",     label: "랜덤포레스트",     desc: "다수 결정나무의 앙상블. 단일 트리보다 안정적이며 과적합에 강함. Feature Importance로 요인 중요도 제공." },
  { key: "gradient_boosting", label: "그래디언트 부스팅", desc: "순차적으로 오차를 보정하는 부스팅 앙상블(히스토그램 기반이라 대용량에도 빠름). 해석가능성은 다소 낮음." },
];

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
function pctFmt(n) {
  if (n == null || isNaN(n)) return "—";
  return `${(n * 100).toFixed(1)}%`;
}
function fmt(n, digits = 2) {
  if (n == null || isNaN(n)) return "—";
  return new Intl.NumberFormat("ko-KR", { maximumFractionDigits: digits }).format(n);
}
function moneyFmt(n, currency) {
  if (n == null || isNaN(n)) return "—";
  return `${currency || ""}${fmt(n)}`;
}
function hourLabel(h) {
  if (h == null) return "—";
  const hh = Math.floor(h), mm = Math.round((h - hh) * 60);
  return `${String(hh).padStart(2,"0")}:${String(mm).padStart(2,"0")}`;
}

// ---------------------------------------------------------------------------
// UI atoms
// ---------------------------------------------------------------------------
function RiskChip({ level }) {
  return (
    <span className="fa-sans" style={{
      display: "inline-block", fontSize: 11.5, fontWeight: 600,
      padding: "2px 8px", borderRadius: 3, color: "#fff",
      background: RISK_COLOR[level] || "#9CA3AF",
    }}>
      {RISK_LABEL[level] || level}
    </span>
  );
}

function Tag({ children }) {
  return (
    <span className="fa-sans" style={{
      fontSize: 10.5, padding: "1px 6px", marginLeft: 4, borderRadius: 3,
      border: "1px solid #D8DCE1", color: "#6B7280",
    }}>{children}</span>
  );
}

function StatBlock({ label, value, accent, sub }) {
  return (
    <div>
      <div className="fa-sans" style={{ fontSize: 11.5, color: "#6B7280", marginBottom: 4 }}>{label}</div>
      <div className="fa-num" style={{ fontSize: 22, fontWeight: 700, color: accent ? "#2E7D6B" : "#1C2541" }}>{value}</div>
      {sub && <div className="fa-sans" style={{ fontSize: 11, color: "#9CA3AF", marginTop: 2 }}>{sub}</div>}
    </div>
  );
}

function Spinner() {
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 10, padding: "20px 0" }}>
      <div style={{
        width: 20, height: 20, border: "2px solid #D8DCE1",
        borderTop: "2px solid #1C2541", borderRadius: "50%",
        animation: "spin 0.8s linear infinite",
      }} />
      <span className="fa-sans" style={{ fontSize: 13, color: "#6B7280" }}>분석 중...</span>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Main Component
// ---------------------------------------------------------------------------
export default function TransactionAnomalyAssistant() {
  const [selectedModel, setSelectedModel] = useState("random_forest");
  const [loading, setLoading]   = useState(false);
  const [error, setError]       = useState("");
  const [sourceLabel, setSourceLabel] = useState(null);
  const [result, setResult]     = useState(null);
  const [showAll, setShowAll]   = useState(false);
  const [testOnly, setTestOnly] = useState(false);
  const [currentFile, setCurrentFile] = useState(null);
  const fileInputRef = useRef(null);

  async function runAnalysis(file, modelKey) {
    setError(""); setShowAll(false);
    const formData = new FormData();
    formData.append("file", file);
    formData.append("model", modelKey);

    setLoading(true);
    try {
      const res = await fetch("/api/analyze", { method: "POST", body: formData });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `서버 오류 (${res.status})`);
      }
      const data = await res.json();
      setResult(data);
      setSourceLabel(`${file.name} (${data.totalRows.toLocaleString()}행)`);
    } catch (err) {
      setResult(null);
      setSourceLabel(null);
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  function handleFile(e) {
    const file = e.target.files?.[0];
    e.target.value = ""; // input 초기화 (같은 파일 재업로드 가능)
    if (!file) return;
    setCurrentFile(file);
    setResult(null);
    runAnalysis(file, selectedModel);
  }

  // 모델을 바꾸면 이미 올린 파일로 자동 재분석 (서버가 전처리 결과를 캐시해 빠름)
  function handleModelChange(key) {
    if (loading || key === selectedModel) return;
    setSelectedModel(key);
    if (currentFile) runAnalysis(currentFile, key);
  }

  const visibleRows = useMemo(() => {
    if (!result) return [];
    return testOnly ? result.rows.filter(r => r.isTestRow) : result.rows;
  }, [result, testOnly]);
  const displayRows = showAll ? visibleRows : visibleRows.slice(0, 60);
  const currency = result?.currency || "";

  const chartData = result
    ? ["High", "Medium", "Low"].map(lvl => ({ label: RISK_LABEL[lvl], key: lvl, count: result.counts[lvl] || 0 }))
    : [];

  // 위험 요인별 비율은 서버가 고위험·주의 전체를 대상으로 집계해서 보내준다
  const factorBreakdown = result?.factorBreakdown || [];

  const noData = !result;
  const topImportance = result?.featureImportance?.[0]?.importance || 0;

  return (
    <div style={{ minHeight: "100%", background: "#F4F6F5", color: "#1C2541", fontFamily: "'Georgia','Noto Serif KR',ui-serif,serif" }}>
      <style>{`
        * { box-sizing: border-box; }
        .fa-sans { font-family: -apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans KR',system-ui,sans-serif; }
        .fa-num  { font-variant-numeric: tabular-nums; font-feature-settings: "tnum"; }
        .fa-rule      { border-top: 1px solid #1C2541; }
        .fa-rule-thin { border-top: 1px solid #E5E7EB; }
        .fa-btn { font-family: inherit; font-size: 13px; padding: 8px 14px; border-radius: 3px; border: 1px solid #1C2541; background: #1C2541; color: #F4F6F5; cursor: pointer; transition: opacity .15s; }
        .fa-btn:hover { opacity: .85; }
        .fa-btn-ghost { background: transparent; color: #1C2541; }
        .fa-card { background: #fff; border: 1px solid #D8DCE1; border-radius: 4px; }
        tbody tr:hover { background: #FAFBFB; }
        @keyframes spin { to { transform: rotate(360deg); } }
        .model-card { border: 1.5px solid #D8DCE1; border-radius: 4px; padding: 12px 14px; cursor: pointer; transition: border-color .15s, background .15s; }
        .model-card:hover { border-color: #1C2541; }
        .model-card.active { border-color: #1C2541; background: #F0F4F3; }
        .model-card.disabled { cursor: wait; opacity: .6; }
        .fa-btn:disabled { cursor: wait; opacity: .6; }
      `}</style>

      {/* Header */}
      <header style={{ borderBottom: "3px double #1C2541", padding: "28px 32px 20px", background: "#fff" }}>
        <div style={{ maxWidth: 1120, margin: "0 auto" }}>
          <div className="fa-sans" style={{ fontSize: 11, letterSpacing: "0.12em", color: "#6B7280", marginBottom: 6 }}>
            PORTFOLIO PROJECT · FRAUD & ANOMALY REVIEW
          </div>
          <h1 style={{ fontSize: 28, margin: 0, fontWeight: 600, letterSpacing: "-.01em" }}>
            거래내역 이상탐지 AI 어시스턴트
          </h1>
          <p className="fa-sans" style={{ fontSize: 13.5, color: "#4B5563", marginTop: 8, maxWidth: 680 }}>
            신용카드 거래내역·ERP 분개 전표 등 거래 데이터를 업로드하면 이상 거래를 자동 탐지하고,
            정답 라벨이 있으면 학습에 쓰지 않은 검증 데이터로 탐지 성능을 검증합니다.
          </p>
        </div>
      </header>

      <main style={{ maxWidth: 1120, margin: "0 auto", padding: "28px 32px 60px" }}>

        {/* 01 모델 선택 */}
        <section className="fa-card" style={{ padding: "20px 24px", marginBottom: 20 }}>
          <div className="fa-sans" style={{ fontSize: 12, letterSpacing: "0.08em", color: "#6B7280", marginBottom: 14 }}>
            01 · 탐지 모델 선택
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit,minmax(220px,1fr))", gap: 10, marginBottom: 6 }}>
            {MODELS.map(m => (
              <div
                key={m.key}
                className={`model-card${selectedModel === m.key ? " active" : ""}${loading ? " disabled" : ""}`}
                onClick={() => handleModelChange(m.key)}
              >
                <div className="fa-sans" style={{ fontSize: 13, fontWeight: 600, marginBottom: 5 }}>
                  {selectedModel === m.key ? "✓ " : ""}{m.label}
                </div>
                <div className="fa-sans" style={{ fontSize: 11.5, color: "#6B7280", lineHeight: 1.5 }}>{m.desc}</div>
              </div>
            ))}
          </div>
          {currentFile && (
            <p className="fa-sans" style={{ fontSize: 11.5, color: "#6B7280", marginTop: 10 }}>
              모델을 바꾸면 업로드한 파일로 자동 재분석합니다. (서버가 전처리 결과를 캐시해 두 번째부터는 빠르게 처리돼요)
            </p>
          )}
        </section>

        {/* 02 데이터 업로드 */}
        <section className="fa-card" style={{ padding: "20px 24px", marginBottom: 20 }}>
          <div className="fa-sans" style={{ fontSize: 12, letterSpacing: "0.08em", color: "#6B7280", marginBottom: 10 }}>
            02 · 데이터 업로드
          </div>
          <p className="fa-sans" style={{ fontSize: 12, color: "#9CA3AF", marginBottom: 14, lineHeight: 1.7 }}>
            컬럼 구성을 보고 데이터 성격(연속형 수치 특징 / 신용카드류 범주형 / ERP 분개 전표)을 <strong style={{ color: "#6B7280" }}>자동으로 판별</strong>합니다.
            컬럼명이 무엇이든(한글·영어·약어 상관없이) Gemini가 컬럼명과 샘플 값의 의미를 해석해 금액·시간·라벨 등 역할을 자동 매핑하며,
            API 키가 없거나 호출에 실패하면 규칙 기반 매핑으로 자동 전환되어 항상 동작합니다. 별도 설정 없이 CSV만 올리면 됩니다.
          </p>
          <div style={{ display: "flex", gap: 12, alignItems: "center", flexWrap: "wrap" }}>
            <button className="fa-btn" onClick={() => fileInputRef.current?.click()} disabled={loading}>
              {loading ? "분석 중..." : "CSV 업로드 & 분석"}
            </button>
            <input ref={fileInputRef} type="file" accept=".csv" onChange={handleFile} style={{ display: "none" }} />
            {sourceLabel && (
              <span className="fa-sans" style={{ fontSize: 12, color: "#6B7280" }}>
                현재: <strong>{sourceLabel}</strong> · 모델: <strong>{MODELS.find(m=>m.key===selectedModel)?.label}</strong>
              </span>
            )}
          </div>
          {loading && <Spinner />}
          {error && (
            <p className="fa-sans" style={{ color: "#B23A48", fontSize: 12.5, marginTop: 10 }}>{error}</p>
          )}
          {noData && !loading && (
            <div style={{ marginTop: 16, padding: "14px 18px", background: "#F9FAFB", border: "1px dashed #D8DCE1", borderRadius: 4 }}>
              <div className="fa-sans" style={{ fontSize: 12.5, color: "#6B7280", lineHeight: 1.8 }}>
                아래 세 가지 유형의 데이터를 지원해요 — 컬럼 구성을 보고 자동으로 판별하니 어떤 걸 올려도 됩니다.
                <ul style={{ margin: "8px 0 0 18px", padding: 0 }}>
                  <li><strong>연속형 수치 특징 데이터</strong> — 예: Kaggle Credit Card Fraud Detection (V1~V28류 PCA 변수)</li>
                  <li>
                    <strong>신용카드 거래 데이터</strong> — 예:{" "}
                    <a href="https://www.kaggle.com/datasets/ealtman2019/credit-card-transactions" target="_blank" rel="noreferrer" style={{ color: "#2E7D6B" }}>
                      IBM Synthetic Credit Card Transactions
                    </a>{" "}
                    → <code>User0_credit_card_transactions.csv</code>
                  </li>
                  <li><strong>ERP 분개(전표) 데이터</strong> — 차변/대변 계정, 승인여부, 작성자 등이 있는 회계 거래 기록</li>
                </ul>
              </div>
            </div>
          )}
          {result && (
            <p className="fa-sans" style={{ fontSize: 11.5, color: "#6B7280", marginTop: 12 }}>
              감지된 데이터 유형: <strong style={{ color: "#1C2541" }}>{PROFILE_LABEL[result.profile] || result.profile || "—"}</strong>
              {result.mapping?.classCol && <> · 정답 라벨: <code>{result.mapping.classCol}</code></>}
              {" "}· 컬럼 매핑:{" "}
              <strong style={{ color: result.mappingSource === "llm" ? "#2E7D6B" : "#1C2541" }}>
                {result.mappingSource === "llm" ? "Gemini 자동 매핑" : "규칙 기반 매핑"}
              </strong>
            </p>
          )}
          {result && result.trained && (
            <p className="fa-sans" style={{ fontSize: 11.5, color: "#2E7D6B", marginTop: 4 }}>
              ✓ 지도학습 모델 적용 — 성능 지표는 학습에 쓰지 않은 held-out 30% 기준입니다.
            </p>
          )}
          {result && !result.trained && (
            <p className="fa-sans" style={{ fontSize: 11.5, color: "#C98A2B", marginTop: 4 }}>
              정답 라벨이 없어(또는 이상 사례가 너무 적어) 비지도 방식으로 점수를 매겼습니다 —
              {result.profile === "continuous" ? " 평균에서 벗어난 정도(z-score)" : " 발생한 위험 규칙 개수"} 기준이며, 선택한 모델은 적용되지 않습니다.
            </p>
          )}
        </section>

        {/* 03 모델 성능 비교 (AUC + 시나리오) */}
        {result?.metrics && (
          <section className="fa-card" style={{ padding: "20px 24px", marginBottom: 20 }}>
            <div className="fa-sans" style={{ fontSize: 12, letterSpacing: "0.08em", color: "#6B7280", marginBottom: 4 }}>
              03 · 탐지 성능 검증
            </div>
            <div className="fa-sans" style={{ fontSize: 11.5, color: "#9CA3AF", marginBottom: 16 }}>
              모델: <strong style={{ color: "#1C2541" }}>{result.modelLabel}</strong>
              {result.metrics.auc != null && (
                <> &nbsp;·&nbsp; AUC: <strong style={{ color: "#2E7D6B" }}>{result.metrics.auc.toFixed(4)}</strong></>
              )}
              &nbsp;·&nbsp; 검증셋 이상 {result.metrics.totalFraud.toLocaleString()}건 / 정상 {result.metrics.totalNormal.toLocaleString()}건
            </div>
            {result.metrics.smallSample && (
              <div className="fa-sans" style={{
                fontSize: 12, color: "#8A5A12", background: "#FBF3E4", border: "1px solid #EBD3A6",
                borderRadius: 4, padding: "10px 12px", marginBottom: 16, lineHeight: 1.6,
              }}>
                ⚠ 검증셋의 이상거래가 {result.metrics.totalFraud}건뿐이라 (기준 {result.metrics.smallSampleThreshold}건 미만)
                아래 지표는 몇 건 차이로도 크게 흔들립니다. 참고용으로만 보고, 이상거래가 더 많은 데이터로 검증하는 것을 권장합니다.
              </div>
            )}
            {result.metrics.scenarios.map((sc, i) => (
              <div key={sc.cut} style={{ marginBottom: i < 2 ? 18 : 0 }}>
                <div className="fa-sans" style={{ fontSize: 11.5, fontWeight: 600, color: "#1C2541", marginBottom: 8 }}>
                  03-{i+1} · 상위 {pctFmt(sc.cut)} 검토 ({sc.n.toLocaleString()}건)
                </div>
                <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit,minmax(160px,1fr))", gap: 16 }}>
                  <StatBlock label="적발률 (Recall)" value={pctFmt(sc.recall)} accent
                    sub={`${sc.tp.toLocaleString()} / ${result.metrics.totalFraud.toLocaleString()}건 적발`} />
                  <StatBlock label="정밀도 (Precision)" value={pctFmt(sc.precision)} />
                  <StatBlock label="오인확률 (FPR)" value={pctFmt(sc.fpr)} />
                </div>
              </div>
            ))}
          </section>
        )}

        {/* 04 Feature Importance */}
        {result?.featureImportance?.length > 0 && (
          <section className="fa-card" style={{ padding: "20px 24px", marginBottom: 20 }}>
            <div className="fa-sans" style={{ fontSize: 12, letterSpacing: "0.08em", color: "#6B7280", marginBottom: 4 }}>
              04 · 피처 중요도
            </div>
            <p className="fa-sans" style={{ fontSize: 11.5, color: "#9CA3AF", marginBottom: 16 }}>
              {result.modelKey === "logistic"
                ? "표준화된 계수 크기의 비중입니다. ▲는 위험을 높이는 방향, ▼는 낮추는 방향입니다."
                : result.modelKey === "gradient_boosting"
                ? "검증 데이터에서 각 피처 값을 무작위로 섞었을 때 AUC가 떨어지는 정도(permutation importance)의 비중입니다."
                : "각 피처가 트리 분할로 불순도(Gini)를 줄인 정도의 비중입니다."}
            </p>
            <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              {result.featureImportance.map(f => (
                <div key={f.key} style={{ display: "flex", alignItems: "center", gap: 12 }}>
                  <div className="fa-sans" style={{ width: 120, fontSize: 12.5, color: "#1C2541", flexShrink: 0 }}>
                    {f.direction != null && (
                      <span style={{ color: f.direction > 0 ? "#B23A48" : "#2E7D6B", marginRight: 4 }}>
                        {f.direction > 0 ? "▲" : "▼"}
                      </span>
                    )}
                    {f.label}
                  </div>
                  <div style={{ flex: 1, background: "#F4F6F5", borderRadius: 3, height: 14, overflow: "hidden" }}>
                    <div style={{
                      width: `${topImportance > 0 ? Math.min(100, f.importance / topImportance * 100) : 0}%`,
                      background: "#1C2541", height: "100%",
                    }} />
                  </div>
                  <div className="fa-num fa-sans" style={{ width: 60, fontSize: 12, color: "#6B7280", textAlign: "right", flexShrink: 0 }}>
                    {(f.importance * 100).toFixed(1)}%
                  </div>
                </div>
              ))}
            </div>
          </section>
        )}

        {/* 05 위험등급 분포 */}
        {result && (
          <section className="fa-card" style={{ padding: "20px 24px", marginBottom: 20 }}>
            <div className="fa-sans" style={{ fontSize: 12, letterSpacing: "0.08em", color: "#6B7280", marginBottom: 14 }}>
              05 · 위험등급별 분포
            </div>
            <div style={{ height: 200 }}>
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
                  <CartesianGrid stroke="#E5E7EB" vertical={false} />
                  <XAxis dataKey="label" tick={{ fontSize: 12, fill: "#6B7280" }} axisLine={{ stroke: "#D8DCE1" }} tickLine={false} />
                  <YAxis tick={{ fontSize: 11, fill: "#6B7280" }} axisLine={false} tickLine={false} />
                  <Tooltip contentStyle={{ fontSize: 12.5, borderRadius: 4, border: "1px solid #D8DCE1" }} />
                  <Bar dataKey="count" name="건수" radius={[2,2,0,0]} barSize={64}>
                    {chartData.map((d, i) => <Cell key={i} fill={RISK_COLOR[d.key]} />)}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </section>
        )}

        {/* 06 위험 요인별 비율 */}
        {result && factorBreakdown.length > 0 && (
          <section className="fa-card" style={{ padding: "20px 24px", marginBottom: 20 }}>
            <div className="fa-sans" style={{ fontSize: 12, letterSpacing: "0.08em", color: "#6B7280", marginBottom: 4 }}>
              06 · 위험 요인별 비율
            </div>
            <p className="fa-sans" style={{ fontSize: 11.5, color: "#9CA3AF", marginBottom: 16 }}>
              고위험·주의 등급 {((result.counts.High||0)+(result.counts.Medium||0)).toLocaleString()}건 중 각 요인이 등장한 비율
            </p>
            <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              {factorBreakdown.map(f => (
                <div key={f.factor} style={{ display: "flex", alignItems: "center", gap: 12 }}>
                  <div className="fa-sans" style={{ width: 120, fontSize: 12.5, color: "#1C2541", flexShrink: 0 }}>{f.factor}</div>
                  <div style={{ flex: 1, background: "#F4F6F5", borderRadius: 3, height: 14, overflow: "hidden" }}>
                    <div style={{ width: `${Math.min(100, f.share*100)}%`, background: "#1C2541", height: "100%" }} />
                  </div>
                  <div className="fa-num fa-sans" style={{ width: 96, fontSize: 12, color: "#6B7280", textAlign: "right", flexShrink: 0 }}>
                    {f.n.toLocaleString()}건 ({pctFmt(f.share)})
                  </div>
                </div>
              ))}
            </div>
          </section>
        )}

        {/* 07 위험순 거래 목록 */}
        {result && (
          <section className="fa-card" style={{ padding: "20px 24px" }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 14, flexWrap: "wrap", gap: 8 }}>
              <div className="fa-sans" style={{ fontSize: 12, letterSpacing: "0.08em", color: "#6B7280" }}>
                07 · 위험순 거래 목록 ({showAll ? `상위 ${visibleRows.length.toLocaleString()}건` : `상위 ${Math.min(60, visibleRows.length)}건`}
                {result.totalRows > result.rows.length && ` / 전체 ${result.totalRows.toLocaleString()}건 중 위험 상위 ${result.rows.length.toLocaleString()}건만 표시`})
              </div>
              <div style={{ display: "flex", gap: 12, alignItems: "center" }}>
                {result.trained && (
                  <label className="fa-sans" style={{ fontSize: 12, color: "#6B7280", cursor: "pointer" }}>
                    <input type="checkbox" checked={testOnly} onChange={e => setTestOnly(e.target.checked)} style={{ marginRight: 4 }} />
                    검증 데이터만 보기
                  </label>
                )}
                <button className="fa-btn fa-btn-ghost" style={{ fontSize: 12 }} onClick={() => setShowAll(s => !s)}>
                  {showAll ? "상위 60건만 보기" : `상위 ${visibleRows.length.toLocaleString()}건 모두 보기`}
                </button>
              </div>
            </div>
            {result.trained && (
              <p className="fa-sans" style={{ fontSize: 11.5, color: "#9CA3AF", margin: "0 0 10px" }}>
                '학습' 표시 행은 모델이 학습 때 정답을 본 거래라, 실제 라벨과 맞는 것이 성능의 근거가 되지 않습니다. 성능 판단은 '검증' 행 기준으로 하세요.
              </p>
            )}
            <div style={{ overflowX: "auto", maxHeight: 480, overflowY: "auto" }}>
              <table className="fa-num" style={{ width: "100%", borderCollapse: "collapse", fontSize: 13 }}>
                <thead>
                  <tr className="fa-rule">
                    <th style={th}>#</th>
                    <th style={{ ...th, textAlign: "left" }}>위험등급</th>
                    <th style={th}>금액</th>
                    <th style={th}>시간</th>
                    <th style={th}>점수</th>
                    <th style={{ ...th, textAlign: "left" }}>주요 요인</th>
                    {result.hasClass && <th style={th}>실제 라벨</th>}
                    {result.trained && <th style={th}>구분</th>}
                  </tr>
                </thead>
                <tbody>
                  {displayRows.length === 0 && (
                    <tr><td colSpan={8} style={{ ...td, textAlign: "center", color: "#9CA3AF" }}>표시할 거래가 없습니다.</td></tr>
                  )}
                  {displayRows.map(r => (
                    <tr key={r.id} className="fa-rule-thin">
                      <td style={td}>{r.id}</td>
                      <td style={{ ...td, textAlign: "left" }}><RiskChip level={r.riskLevel} /></td>
                      <td style={td}>{moneyFmt(r.amount, currency)}</td>
                      <td style={td}>{hourLabel(r.hour)}</td>
                      <td style={td}>{r.score != null ? r.score.toFixed(3) : "—"}</td>
                      <td style={{ ...td, textAlign: "left", color: "#6B7280", fontSize: 12 }}>
                        {(r.topFactors||[]).join(", ") || "—"}
                      </td>
                      {result.hasClass && (
                        <td style={td}>
                          {r.actualClass === 1
                            ? <span style={{ color: "#B23A48", fontWeight: 700 }}>사기</span>
                            : r.actualClass === 0
                            ? <span style={{ color: "#9CA3AF" }}>정상</span>
                            : "—"}
                        </td>
                      )}
                      {result.trained && (
                        <td style={{ ...td, fontSize: 11.5, color: r.isTestRow ? "#1C2541" : "#9CA3AF" }}>
                          {r.isTestRow ? "검증" : "학습"}
                        </td>
                      )}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}
      </main>
    </div>
  );
}

const th = { textAlign: "right", padding: "8px 10px", fontWeight: 600, fontFamily: "-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans KR',system-ui,sans-serif", fontSize: 12, color: "#6B7280" };
const td = { textAlign: "right", padding: "8px 10px" };
