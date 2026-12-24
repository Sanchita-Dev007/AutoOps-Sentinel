\import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import time

from src.log_generator import generate_production_logs
from src.anomaly_detector import SentinelAnomalyDetector
from src.rag_copilot import IncidentRAGCopilot

# 1. Page Configuration
st.set_page_config(
    page_title="AutoOps Sentinel | Autonomous AI Observability",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 2. Complete Obsidian Dark CSS (Eliminates all white boxes, dim tabs & labels)
st.markdown("""
<style>
    /* Remove Streamlit's default top header bar & toolbar */
    header[data-testid="stHeader"],
    div[data-testid="stToolbar"],
    div[data-testid="stDecoration"] {
        display: none !important;
        height: 0 !important;
    }

    .stApp {
        background-color: #0B0F19 !important;
        color: #F8FAFC !important;
    }

    .block-container {
        padding-top: 1.8rem !important;
        padding-bottom: 2rem !important;
        max-width: 1450px;
    }

    /* Sidebar dark obsidian match */
    [data-testid="stSidebar"] {
        background-color: #0E1420 !important;
        border-right: 1px solid #1E293B;
    }
    [data-testid="stSidebar"] * {
        color: #E2E8F0;
    }

    /* Fix all widget labels (Select Flagged Log ID, Select Incident Preset, etc.) */
    label, [data-testid="stWidgetLabel"] p {
        color: #CBD5E1 !important;
        font-weight: 500 !important;
    }

    /* Fix white Selectbox / Dropdowns */
    div[data-baseweb="select"] > div {
        background-color: #161F30 !important;
        border: 1px solid #334155 !important;
        color: #F8FAFC !important;
    }
    div[data-baseweb="select"] span,
    div[data-baseweb="select"] svg {
        color: #F8FAFC !important;
        fill: #F8FAFC !important;
    }
    ul[role="listbox"] {
        background-color: #111827 !important;
        border: 1px solid #334155 !important;
    }
    ul[role="listbox"] li {
        color: #F8FAFC !important;
        background-color: #111827 !important;
    }
    ul[role="listbox"] li:hover {
        background-color: #1E293B !important;
    }

    /* Fix white st.json viewer */
    div[data-testid="stJson"],
    div[data-testid="stJson"] > div,
    .react-json-view {
        background-color: #111827 !important;
        border: 1px solid #1E293B !important;
        border-radius: 10px !important;
        padding: 12px !important;
        color: #E2E8F0 !important;
    }
    div[data-testid="stJson"] span {
        color: #E2E8F0 !important;
    }

    /* Fix white inline code badges (e.g., db_connection_pool.md, 0.5897) */
    code {
        background-color: #1E293B !important;
        color: #60A5FA !important;
        border: 1px solid #334155 !important;
        padding: 2px 6px !important;
        border-radius: 6px !important;
    }

    /* Fix white delta pill under Estimated Monthly Savings */
    [data-testid="stMetricDelta"] {
        background-color: rgba(16, 185, 129, 0.16) !important;
        border: 1px solid rgba(16, 185, 129, 0.45) !important;
        color: #34D399 !important;
        padding: 3px 10px !important;
        border-radius: 999px !important;
        width: fit-content !important;
        font-weight: 600 !important;
    }
    [data-testid="stMetricDelta"] svg {
        fill: #34D399 !important;
    }

    /* Fix white number_input box (Simulation Seed) */
    [data-testid="stNumberInput"] input {
        background-color: #161F30 !important;
        color: #F8FAFC !important;
        border: 1px solid #334155 !important;
    }
    [data-testid="stNumberInput"] button {
        background-color: #1E293B !important;
        color: #F8FAFC !important;
        border-color: #334155 !important;
    }

    /* Bright, high-contrast tabs */
    div[data-testid="stTabs"] button[role="tab"],
    div[data-testid="stTabs"] button[role="tab"] * {
        color: #CBD5E1 !important;
        opacity: 1 !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
    }
    div[data-testid="stTabs"] button[role="tab"]:hover,
    div[data-testid="stTabs"] button[role="tab"]:hover * {
        color: #FFFFFF !important;
    }
    div[data-testid="stTabs"] button[role="tab"][aria-selected="true"],
    div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] * {
        color: #60A5FA !important;
    }
    div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        border-bottom: 2px solid #60A5FA !important;
    }

    /* KPI Card styling */
    .kpi-card {
        background: #111827;
        border: 1px solid #1E293B;
        border-radius: 10px;
        padding: 18px 20px;
        min-height: 118px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    .kpi-card.blue   { border-top: 3px solid #3B82F6; }
    .kpi-card.red    { border-top: 3px solid #EF4444; }
    .kpi-card.green  { border-top: 3px solid #10B981; }
    .kpi-card.purple { border-top: 3px solid #8B5CF6; }

    .kpi-label {
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        color: #94A3B8;
        text-transform: uppercase;
        margin-bottom: 6px;
    }
    .kpi-value {
        font-size: 1.85rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.15;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #94A3B8;
        margin-top: 6px;
    }

    /* Hero header */
    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        color: #F8FAFC;
        line-height: 1.2;
        margin-bottom: 4px;
    }
    .hero-sub {
        font-size: 0.95rem;
        color: #94A3B8;
        margin-bottom: 14px;
    }
    .status-pill {
        display: inline-block;
        background: rgba(16, 185, 129, 0.14);
        border: 1px solid rgba(16, 185, 129, 0.45);
        color: #34D399;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        padding: 5px 12px;
        border-radius: 999px;
        white-space: nowrap;
    }
    .sidebar-section {
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        color: #94A3B8;
        text-transform: uppercase;
        margin-top: 8px;
        margin-bottom: 4px;
    }
    .chart-title {
        font-size: 1.05rem;
        font-weight: 600;
        color: #F8FAFC;
        margin-bottom: 8px;
        white-space: nowrap;
    }
</style>
""", unsafe_allow_html=True)

# 3. Cached Pipeline Loaders
@st.cache_data(show_spinner=False)
def load_and_triage(num_records: int, contamination: float, seed: int):
    df = generate_production_logs(num_records=num_records, anomaly_ratio=contamination, seed=seed)
    detector = SentinelAnomalyDetector(contamination=contamination)
    detector.fit(df)
    scored_df, telemetry = detector.predict(df)
    return scored_df, telemetry, detector

@st.cache_resource(show_spinner=False)
def load_copilot():
    return IncidentRAGCopilot(runbooks_dir="data/runbooks", similarity_threshold=0.30)

# 4. Sidebar — Control Plane & ROI Estimator
with st.sidebar:
    st.markdown('<div class="sidebar-section">CONTROL PLANE</div>', unsafe_allow_html=True)
    st.caption("Tune ML triage sensitivity & traffic volume")

    num_records = st.slider("Telemetry Window (Logs)", min_value=200, max_value=3000, value=1000, step=100)
    contamination = st.slider("Isolation Forest Contamination", min_value=0.02, max_value=0.20, value=0.08, step=0.01)
    seed = st.number_input("Simulation Seed", min_value=1, max_value=9999, value=42, step=1)

    st.markdown("---")
    st.markdown('<div class="sidebar-section">ROI ESTIMATOR</div>', unsafe_allow_html=True)
    monthly_logs_m = st.slider("Monthly Prod Logs (Millions)", min_value=1, max_value=50, value=10, step=1)
    cost_per_1k = 0.25

    naive_cost = monthly_logs_m * 1000 * cost_per_1k
    sentinel_cost = naive_cost * contamination
    monthly_savings = naive_cost - sentinel_cost

    st.metric("Naive LLM Monthly Cost", f"${naive_cost:,.0f}")
    st.metric("AutoOps Sentinel Cost", f"${sentinel_cost:,.0f}")
    st.metric("Estimated Monthly Savings", f"${monthly_savings:,.0f}", delta=f"{(1 - contamination) * 100:.1f}% saved")

# Run pipeline
scored_df, telemetry, detector = load_and_triage(num_records, contamination, int(seed))
copilot = load_copilot()

# 5. Hero Header
col_title, col_badge = st.columns([3.8, 1.8])
with col_title:
    st.markdown('<div class="hero-title">AutoOps Sentinel</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Autonomous Two-Stage ML Triage &amp; Grounded RAG Incident Response Platform</div>', unsafe_allow_html=True)
with col_badge:
    st.markdown('<div style="text-align:right; margin-top:12px;"><span class="status-pill">SYSTEM OPERATIONAL • STAGE 1 + 2 ACTIVE</span></div>', unsafe_allow_html=True)

# 6. KPI Strip
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(f"""
    <div class="kpi-card blue">
        <div class="kpi-label">LOGS PROCESSED</div>
        <div class="kpi-value">{len(scored_df):,}</div>
        <div class="kpi-sub">8 engineered telemetry features</div>
    </div>
    """, unsafe_allow_html=True)

with k2:
    flagged_count = int(scored_df["predicted_anomaly"].sum())
    flagged_pct = (flagged_count / len(scored_df)) * 100
    st.markdown(f"""
    <div class="kpi-card red">
        <div class="kpi-label">ANOMALIES FLAGGED</div>
        <div class="kpi-value">{flagged_count}</div>
        <div class="kpi-sub">{flagged_pct:.1f}% escalated to Stage-2 RAG</div>
    </div>
    """, unsafe_allow_html=True)

with k3:
    saved_pct = telemetry.get("llm_calls_saved_pct", (1 - contamination) * 100)
    st.markdown(f"""
    <div class="kpi-card green">
        <div class="kpi-label">LLM CALLS SAVED</div>
        <div class="kpi-value">{saved_pct:.1f}%</div>
        <div class="kpi-sub">Est. ${monthly_savings:,.0f}/mo saved at {monthly_logs_m}M logs</div>
    </div>
    """, unsafe_allow_html=True)

with k4:
    batch_ms = telemetry.get("inference_time_ms", 62.71)
    per_log_ms = batch_ms / max(len(scored_df), 1)
    st.markdown(f"""
    <div class="kpi-card purple">
        <div class="kpi-label">STAGE-1 ML LATENCY</div>
        <div class="kpi-value">{batch_ms:.2f} ms</div>
        <div class="kpi-sub">~{per_log_ms:.3f} ms per log on CPU</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

# 7. Main Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "Observability Overview",
    "Live Incident Simulator",
    "RAG Incident Copilot",
    "System Evaluation & Benchmarks"
])

# --- TAB 1: OBSERVABILITY OVERVIEW (2x2 GRID) ---
with tab1:
    normal_df = scored_df[scored_df["predicted_anomaly"] == 0]
    anom_df = scored_df[scored_df["predicted_anomaly"] == 1]

    # Row 1: API Latency Stream + Incident Signature Breakdown
    r1_left, r1_right = st.columns([2.1, 1.15])

    with r1_left:
        st.markdown('<div class="chart-title">API Latency Telemetry Stream (Anomaly Overlay)</div>', unsafe_allow_html=True)
        fig_line = go.Figure()
        fig_line.add_trace(go.Scatter(
            x=normal_df.index,
            y=normal_df["latency_ms"],
            mode="lines",
            name="Healthy Baseline",
            line=dict(color="#38BDF8", width=1.2)
        ))
        fig_line.add_trace(go.Scatter(
            x=anom_df.index,
            y=anom_df["latency_ms"],
            mode="markers",
            name="Flagged Anomaly",
            marker=dict(color="#EF4444", size=7, line=dict(color="#FCA5A5", width=1))
        ))
        fig_line.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0F172A",
            plot_bgcolor="#0F172A",
            font=dict(color="#E2E8F0"),
            height=330,
            margin=dict(l=20, r=20, t=42, b=35),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(color="#E2E8F0")),
            xaxis=dict(color="#CBD5E1", gridcolor="rgba(148,163,184,0.15)", title_font=dict(color="#E2E8F0"), tickfont=dict(color="#CBD5E1")),
            yaxis=dict(color="#CBD5E1", gridcolor="rgba(148,163,184,0.15)", title_font=dict(color="#E2E8F0"), tickfont=dict(color="#CBD5E1")),
            xaxis_title="Log Sequence Index",
            yaxis_title="Latency (ms)"
        )
        st.plotly_chart(fig_line, use_container_width=True, config={"displayModeBar": True})

    with r1_right:
        st.markdown('<div class="chart-title">Incident Signature Breakdown</div>', unsafe_allow_html=True)
        if "incident_type" in anom_df.columns and len(anom_df) > 0:
            counts = anom_df["incident_type"].value_counts().reset_index()
            counts.columns = ["Incident", "Count"]
            counts = counts.sort_values("Count", ascending=True)

            fig_bar = px.bar(
                counts,
                x="Count",
                y="Incident",
                orientation="h",
                text="Count",
                color="Incident",
                color_discrete_sequence=["#3B82F6", "#F59E0B", "#EF4444"]
            )
            fig_bar.update_traces(textposition="outside", cliponaxis=False, textfont=dict(color="#F8FAFC"))
            fig_bar.update_layout(
                template="plotly_dark",
                paper_bgcolor="#0F172A",
                plot_bgcolor="#0F172A",
                font=dict(color="#E2E8F0"),
                height=330,
                showlegend=False,
                margin=dict(l=10, r=45, t=20, b=35),
                xaxis=dict(color="#CBD5E1", gridcolor="rgba(148,163,184,0.15)", title_font=dict(color="#E2E8F0"), tickfont=dict(color="#CBD5E1")),
                yaxis=dict(color="#CBD5E1", tickfont=dict(color="#E2E8F0")),
                xaxis_title="Count",
                yaxis_title=""
            )
            st.plotly_chart(fig_bar, use_container_width=True, config={"displayModeBar": True})
        else:
            st.info("No anomalies flagged in current window.")

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    # Row 2: Compute Saturation Map (CPU vs Memory) + Priority Incident Queue
    r2_left, r2_right = st.columns([1.2, 2.0])

    with r2_left:
        st.markdown('<div class="chart-title">Compute Saturation Map (CPU vs Memory)</div>', unsafe_allow_html=True)
        fig_sat = go.Figure()
        fig_sat.add_trace(go.Scatter(
            x=normal_df["cpu_usage"],
            y=normal_df["memory_mb"],
            mode="markers",
            name="Normal",
            marker=dict(color="#475569", size=5, opacity=0.55)
        ))
        fig_sat.add_trace(go.Scatter(
            x=anom_df["cpu_usage"],
            y=anom_df["memory_mb"],
            mode="markers",
            name="Anomaly",
            marker=dict(color="#EF4444", size=7, line=dict(color="#FCA5A5", width=0.8))
        ))
        fig_sat.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0F172A",
            plot_bgcolor="#0F172A",
            font=dict(color="#E2E8F0"),
            height=330,
            margin=dict(l=20, r=20, t=30, b=35),
            legend=dict(orientation="v", yanchor="top", y=0.98, xanchor="right", x=0.98, font=dict(color="#E2E8F0")),
            xaxis=dict(color="#CBD5E1", gridcolor="rgba(148,163,184,0.15)", title_font=dict(color="#E2E8F0"), tickfont=dict(color="#CBD5E1")),
            yaxis=dict(color="#CBD5E1", gridcolor="rgba(148,163,184,0.15)", title_font=dict(color="#E2E8F0"), tickfont=dict(color="#CBD5E1")),
            xaxis_title="CPU Usage (%)",
            yaxis_title="Memory (MB)"
        )
        st.plotly_chart(fig_sat, use_container_width=True, config={"displayModeBar": True})

    with r2_right:
        st.markdown('<div class="chart-title">Priority Incident Queue (Top Critical Events)</div>', unsafe_allow_html=True)
        queue_cols = [c for c in ["log_id", "endpoint", "status_code", "latency_ms", "cpu_usage", "memory_mb", "anomaly_score", "incident_type"] if c in anom_df.columns]
        st.dataframe(
            anom_df[queue_cols].sort_values("anomaly_score", ascending=False).head(15),
            use_container_width=True,
            hide_index=True,
            height=330
        )

# --- TAB 2: LIVE INCIDENT SIMULATOR ---
with tab2:
    st.markdown("#### Inject Synthetic Production Event")
    st.caption("Test Stage-1 ML Triage & Stage-2 FAISS RAG escalation in real time.")

    preset = st.selectbox("Select Incident Preset", [
        "DB Pool Exhaustion (HTTP 504)",
        "API Rate Limit Spike (HTTP 429)",
        "Memory Leak / OOM Kill (HTTP 502)",
        "Healthy Baseline Traffic (HTTP 200)"
    ])

    if st.button("Run Live Triage & RCA", type="primary"):
        if "DB Pool" in preset:
            sample = {
                "endpoint": "/api/v1/checkout", "status_code": 504,
                "latency_ms": 4850.0, "cpu_usage": 64.0, "memory_mb": 2350.0, "payload_kb": 180.0,
                "message": "ERROR: TimeoutError: QueuePool limit of size 20 overflow 10 reached on /api/v1/checkout"
            }
        elif "Rate Limit" in preset:
            sample = {
                "endpoint": "/api/v1/search", "status_code": 429,
                "latency_ms": 980.0, "cpu_usage": 38.0, "memory_mb": 1450.0, "payload_kb": 120.0,
                "message": "WARN: 429 Too Many Requests from upstream gateway; rate limit threshold exceeded"
            }
        elif "Memory Leak" in preset:
            sample = {
                "endpoint": "/api/v1/ingest", "status_code": 502,
                "latency_ms": 3100.0, "cpu_usage": 91.0, "memory_mb": 3890.0, "payload_kb": 640.0,
                "message": "CRITICAL: Container OOMKilled after heap allocation exceeded 3.8GB limit"
            }
        else:
            sample = {
                "endpoint": "/api/v1/health", "status_code": 200,
                "latency_ms": 42.0, "cpu_usage": 21.0, "memory_mb": 920.0, "payload_kb": 14.0,
                "message": "INFO: Request processed normally"
            }

        test_df = pd.concat([scored_df.iloc[:100][["endpoint", "status_code", "latency_ms", "cpu_usage", "memory_mb", "payload_kb", "message"]], pd.DataFrame([sample])], ignore_index=True)
        res_df, _ = detector.predict(test_df)
        latest = res_df.iloc[-1]

        if latest["predicted_anomaly"] == 1:
            st.error(f"ANOMALY FLAGGED — Anomaly Score: `{latest['anomaly_score']:.4f}` | Escalating to Stage-2 RAG...")
            rca = copilot.generate_rca(sample)
            st.success(f"Matched Runbook: `{rca['matched_runbook']}` | Cosine Similarity: `{rca['similarity_score']:.4f}`")
            st.markdown(rca.get("rca_summary", rca.get("runbook_excerpt", "")))
        else:
            st.success(f"HEALTHY TRAFFIC — Anomaly Score: `{latest['anomaly_score']:.4f}` | Filtered at Stage-1 ($0 LLM Cost)")

# --- TAB 3: RAG INCIDENT COPILOT ---
with tab3:
    st.markdown("#### Grounded RAG Runbook Lookup")
    if len(anom_df) > 0:
        selected_id = st.selectbox("Select Flagged Log ID", anom_df["log_id"].tolist())
        selected_row = anom_df[anom_df["log_id"] == selected_id].iloc[0].to_dict()

        c1, c2 = st.columns([1, 1.4])
        with c1:
            st.markdown("**Raw Telemetry Snapshot**")
            st.json({k: selected_row[k] for k in ["log_id", "endpoint", "status_code", "latency_ms", "cpu_usage", "memory_mb", "message"] if k in selected_row})
        with c2:
            rca = copilot.generate_rca(selected_row)
            st.markdown(f"**Matched Runbook:** `{rca['matched_runbook']}` (Similarity: `{rca['similarity_score']:.4f}`)")
            st.markdown(rca.get("rca_summary", rca.get("runbook_excerpt", "")))
    else:
        st.info("No anomalies available to inspect.")

# --- TAB 4: SYSTEM EVALUATION & BENCHMARKS ---
with tab4:
    st.markdown("#### Live Pipeline Evaluation")
    m1, m2, m3 = st.columns(3)
    m1.metric("Stage-1 Precision", f"{telemetry.get('precision', 1.0):.2f}")
    m2.metric("Stage-1 Recall", f"{telemetry.get('recall', 1.0):.2f}")
    m3.metric("Stage-1 F1 Score", f"{telemetry.get('f1_score', 1.0):.2f}")

    if st.button("Run Live RAG Evaluation (30 Samples)", type="primary"):
        with st.spinner("Evaluating FAISS retrieval hit rate & latency..."):
            eval_samples = anom_df.head(30) if len(anom_df) > 0 else scored_df.head(30)
            latencies, sims, hits = [], [], 0
            expected_map = {
                "DB_Pool_Exhaustion": "db_connection_pool.md",
                "Rate_Limit_Spike": "api_rate_limit_503.md",
                "Memory_Leak_OOM": "memory_leak_oom.md",
            }
            for _, row in eval_samples.iterrows():
                t0 = time.perf_counter()
                res = copilot.generate_rca(row.to_dict())
                latencies.append((time.perf_counter() - t0) * 1000)
                sims.append(res.get("similarity_score", 0.0))
                inc = row.get("incident_type", "")
                if inc in expected_map and res.get("matched_runbook") == expected_map[inc]:
                    hits += 1
            st.json({
                "samples_evaluated": len(eval_samples),
                "rag_top1_hit_rate_pct": round((hits / max(len(eval_samples), 1)) * 100, 2),
                "avg_cosine_similarity": round(float(np.mean(sims)), 4),
                "avg_retrieval_latency_ms": round(float(np.mean(latencies)), 2),
            })