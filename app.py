import time
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from src.log_generator import generate_production_logs
from src.anomaly_detector import SentinelAnomalyDetector
from src.rag_copilot import IncidentRAGCopilot
from src.evaluator import SentinelEvaluator

st.set_page_config(
    page_title="AutoOps Sentinel | Autonomous SRE & RAG Platform",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- INDUSTRY-GRADE DARK SLATE OBSIDIAN UI (FIXED CONTRAST) ---
st.markdown("""
    <style>
    /* Global Dark Canvas */
    .stApp {
        background-color: #0B0F19;
        color: #F1F5F9;
    }
    /* Fix top white header strip */
    header[data-testid="stHeader"] {
        background-color: #0B0F19 !important;
    }
    /* Sidebar crisp text & contrast */
    section[data-testid="stSidebar"] {
        background-color: #111827 !important;
        border-right: 1px solid #1F2937;
    }
    section[data-testid="stSidebar"] * {
        color: #E2E8F0 !important;
    }
    section[data-testid="stSidebar"] .stCaption,
    section[data-testid="stSidebar"] small {
        color: #94A3B8 !important;
    }
    section[data-testid="stSidebar"] div[data-testid="stMetricValue"] {
        color: #F8FAFC !important;
        font-weight: 700;
    }
    /* Fix Number Input / Selectbox / +/- buttons dark styling */
    div[data-baseweb="input"] input,
    div[data-baseweb="select"] > div {
        background-color: #1E293B !important;
        color: #F8FAFC !important;
        border-color: #334155 !important;
    }
    div[data-testid="stNumberInput"] button {
        background-color: #1E293B !important;
        color: #F8FAFC !important;
        border-color: #334155 !important;
    }
    /* Main Tabs visibility */
    button[data-baseweb="tab"] {
        color: #94A3B8 !important;
        font-weight: 600 !important;
        font-size: 0.92rem !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #60A5FA !important;
    }
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1400px;
    }
    /* Custom Hero Banner */
    .hero-box {
        background: linear-gradient(135deg, #111827 0%, #1E293B 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1.25rem 1.6rem;
        margin-bottom: 1.2rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .hero-title {
        font-size: 1.9rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .hero-sub {
        font-size: 0.92rem;
        color: #94A3B8;
        margin-top: 4px;
    }
    .status-pill {
        background-color: rgba(16, 185, 129, 0.14);
        color: #34D399;
        border: 1px solid rgba(16, 185, 129, 0.4);
        padding: 6px 14px;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        letter-spacing: 0.04em;
    }
    /* Custom KPI Cards */
    .kpi-card {
        background-color: #111827;
        border: 1px solid #1E293B;
        border-top: 3px solid #3B82F6;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.8rem;
    }
    .kpi-card.green { border-top-color: #10B981; }
    .kpi-card.red { border-top-color: #EF4444; }
    .kpi-card.purple { border-top-color: #8B5CF6; }
    .kpi-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        margin-bottom: 4px;
    }
    .kpi-val {
        font-size: 1.85rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.15;
    }
    .kpi-delta {
        font-size: 0.78rem;
        color: #94A3B8;
        margin-top: 6px;
    }
    /* RCA Output Panel */
    .rca-panel {
        background-color: #0F172A;
        border: 1px solid #334155;
        border-left: 4px solid #3B82F6;
        border-radius: 8px;
        padding: 1.1rem 1.3rem;
        color: #E2E8F0;
        font-size: 0.92rem;
        line-height: 1.55;
        white-space: pre-wrap;
    }
    .badge-critical {
        background-color: rgba(239, 68, 68, 0.18);
        color: #F87171;
        border: 1px solid rgba(239, 68, 68, 0.45);
        padding: 2px 10px;
        border-radius: 6px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_rag_copilot():
    return IncidentRAGCopilot(runbooks_dir="data/runbooks", similarity_threshold=0.30)


@st.cache_data
def run_triage_pipeline(num_logs: int, contamination: float, seed: int):
    raw_df = generate_production_logs(num_records=num_logs, anomaly_ratio=0.08, seed=seed)
    detector = SentinelAnomalyDetector(contamination=contamination)
    detector.fit(raw_df)
    scored_df, telemetry = detector.predict(raw_df)
    return scored_df, telemetry, detector


# --- SIDEBAR CONTROLS ---
st.sidebar.markdown("### CONTROL PLANE")
st.sidebar.caption("Tune ML triage sensitivity & traffic volume")

num_logs = st.sidebar.slider("Telemetry Window (Logs)", 500, 2000, 1000, step=250)
contamination = st.sidebar.slider("Isolation Forest Contamination", 0.04, 0.15, 0.08, step=0.01)
seed = st.sidebar.number_input("Simulation Seed", 1, 999, 42)

st.sidebar.divider()
st.sidebar.markdown("### ROI ESTIMATOR")
monthly_logs_m = st.sidebar.slider("Monthly Prod Logs (Millions)", 1, 50, 10)
cost_per_1k_llm = 0.25  # approx $0.25 per 1k LLM calls (conservative estimate)

# Run Pipeline
scored_df, telemetry, detector = run_triage_pipeline(num_logs, contamination, int(seed))
anomalies_df = scored_df[scored_df["predicted_anomaly"] == 1].sort_values("anomaly_score", ascending=False)

saved_pct = telemetry["llm_calls_saved_pct"]
naive_cost = monthly_logs_m * 1000 * cost_per_1k_llm
sentinel_cost = naive_cost * (1 - saved_pct / 100.0)
monthly_savings = naive_cost - sentinel_cost

st.sidebar.metric("Naive LLM Monthly Cost", f"${naive_cost:,.0f}")
st.sidebar.metric("With AutoOps Sentinel", f"${sentinel_cost:,.0f}", delta=f"-${monthly_savings:,.0f} saved")

st.sidebar.divider()
st.sidebar.markdown("**Pipeline Architecture**")
st.sidebar.caption(
    "1. RobustScaler Feature Engine\n"
    "2. Isolation Forest Triage (Stage 1)\n"
    "3. FAISS + MiniLM Vector Search\n"
    "4. Guardrailed SOP Synthesis (Stage 2)"
)

# --- HERO HEADER ---
st.markdown("""
<div class="hero-box">
    <div>
        <div class="hero-title">AutoOps Sentinel</div>
        <div class="hero-sub">Autonomous Two-Stage ML Triage &amp; Grounded RAG Incident Response Platform</div>
    </div>
    <div class="status-pill">SYSTEM OPERATIONAL &nbsp;•&nbsp; STAGE 1 + 2 ACTIVE</div>
</div>
""", unsafe_allow_html=True)

# --- CUSTOM KPI CARDS ---
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Logs Processed</div>
        <div class="kpi-val">{telemetry['total_logs_processed']:,}</div>
        <div class="kpi-delta">8 engineered telemetry features</div>
    </div>""", unsafe_allow_html=True)
with k2:
    st.markdown(f"""
    <div class="kpi-card red">
        <div class="kpi-label">Anomalies Flagged</div>
        <div class="kpi-val">{telemetry['anomalies_detected']}</div>
        <div class="kpi-delta">{round((telemetry['anomalies_detected']/telemetry['total_logs_processed'])*100, 1)}% escalated to Stage-2 RAG</div>
    </div>""", unsafe_allow_html=True)
with k3:
    st.markdown(f"""
    <div class="kpi-card green">
        <div class="kpi-label">LLM Calls Saved</div>
        <div class="kpi-val">{telemetry['llm_calls_saved_pct']}%</div>
        <div class="kpi-delta">Est. ${monthly_savings:,.0f}/mo saved at {monthly_logs_m}M logs</div>
    </div>""", unsafe_allow_html=True)
with k4:
    st.markdown(f"""
    <div class="kpi-card purple">
        <div class="kpi-label">Stage-1 ML Latency</div>
        <div class="kpi-val">{telemetry['inference_time_ms']} ms</div>
        <div class="kpi-delta">~{round(telemetry['inference_time_ms']/telemetry['total_logs_processed'], 3)} ms per log on CPU</div>
    </div>""", unsafe_allow_html=True)

# --- MAIN NAVIGATION TABS ---
tab_overview, tab_live, tab_copilot, tab_eval = st.tabs([
    "Observability Overview",
    "Live Incident Simulator",
    "RAG Incident Copilot",
    "System Evaluation & Benchmarks"
])

PLOT_BG = "#111827"
GRID_COL = "#1F2937"

with tab_overview:
    c1, c2 = st.columns([1.85, 1])

    with c1:
        st.markdown("##### API Latency Telemetry Stream (Anomaly Overlay)")
        fig_lat = go.Figure()
        normal_df = scored_df[scored_df["predicted_anomaly"] == 0]
        fig_lat.add_trace(go.Scatter(
            x=normal_df.index, y=normal_df["latency_ms"],
            mode="lines", name="Healthy Baseline",
            line=dict(color="#38BDF8", width=1.6), opacity=0.85
        ))
        fig_lat.add_trace(go.Scatter(
            x=anomalies_df.index, y=anomalies_df["latency_ms"],
            mode="markers", name="Flagged Anomaly",
            marker=dict(color="#EF4444", size=9, line=dict(width=1, color="#FCA5A5"))
        ))
        fig_lat.update_layout(
            height=340, paper_bgcolor=PLOT_BG, plot_bgcolor=PLOT_BG,
            font=dict(color="#F1F5F9", size=12),
            margin=dict(l=20, r=20, t=35, b=20),
            xaxis=dict(title="Log Sequence Index", gridcolor=GRID_COL, tickfont=dict(color="#CBD5E1")),
            yaxis=dict(title="Latency (ms)", gridcolor=GRID_COL, tickfont=dict(color="#CBD5E1")),
            legend=dict(
                orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
                font=dict(color="#F8FAFC", size=12)
            )
        )
        st.plotly_chart(fig_lat, use_container_width=True)

    with c2:
        st.markdown("##### Incident Signature Breakdown")
        inc_counts = anomalies_df["incident_type"].value_counts().reset_index()
        inc_counts.columns = ["Incident Type", "Count"]
        fig_bar = px.bar(
            inc_counts, x="Count", y="Incident Type", orientation="h",
            text="Count",
            color="Incident Type",
            color_discrete_sequence=["#EF4444", "#F59E0B", "#3B82F6"]
        )
        fig_bar.update_traces(
            textposition="outside",
            textfont=dict(color="#F8FAFC", size=13)
        )
        fig_bar.update_layout(
            height=340, paper_bgcolor=PLOT_BG, plot_bgcolor=PLOT_BG,
            font=dict(color="#F1F5F9", size=12),
            margin=dict(l=15, r=35, t=20, b=20),
            xaxis=dict(gridcolor=GRID_COL, tickfont=dict(color="#CBD5E1")),
            yaxis=dict(title="", tickfont=dict(color="#F1F5F9")),
            showlegend=False
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    c3, c4 = st.columns([1.2, 1.8])
    with c3:
        st.markdown("##### Compute Saturation Map (CPU vs Memory)")
        fig_scat = px.scatter(
            scored_df, x="cpu_usage", y="memory_mb",
            color=scored_df["predicted_anomaly"].map({0: "Normal", 1: "Anomaly"}),
            color_discrete_map={"Normal": "#475569", "Anomaly": "#EF4444"},
            hover_data=["endpoint", "status_code", "latency_ms", "anomaly_score"],
            opacity=0.88
        )
        fig_scat.update_layout(
            height=300, paper_bgcolor=PLOT_BG, plot_bgcolor=PLOT_BG,
            font=dict(color="#F1F5F9", size=12),
            margin=dict(l=15, r=15, t=30, b=15),
            xaxis=dict(title="CPU Usage (%)", gridcolor=GRID_COL, tickfont=dict(color="#CBD5E1")),
            yaxis=dict(title="Memory (MB)", gridcolor=GRID_COL, tickfont=dict(color="#CBD5E1")),
            legend=dict(
                title="", orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
                font=dict(color="#F8FAFC", size=12)
            )
        )
        st.plotly_chart(fig_scat, use_container_width=True)

    with c4:
        st.markdown("##### Priority Incident Queue (Top Critical Events)")
        cols = ["log_id", "endpoint", "status_code", "latency_ms", "cpu_usage", "memory_mb", "anomaly_score", "severity"]
        st.dataframe(anomalies_df[cols].head(12), use_container_width=True, hide_index=True, height=300)

with tab_live:
    st.markdown("##### Real-Time Production Incident Simulator")
    st.caption("Trigger a live log event through Stage-1 ML Triage and Stage-2 FAISS RAG in real time.")

    event_choice = st.selectbox(
        "Choose Live Event Type to Inject",
        ["DB Pool Exhaustion (HTTP 504)", "Rate Limit / Bot Burst (HTTP 429)", "Worker Memory Leak (HTTP 502)", "Normal Healthy Request (HTTP 200)"]
    )

    if st.button("Inject Live Log Event & Run Autonomous Pipeline", type="primary"):
        if "DB Pool" in event_choice:
            live_log = {"log_id": "LIVE-901", "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "endpoint": "/api/v1/checkout", "status_code": 504, "latency_ms": 5120.4, "cpu_usage": 66.8, "memory_mb": 2380.0, "payload_kb": 29.5, "message": "ERROR: TimeoutError: QueuePool limit of size 20 overflow 10 reached on /api/v1/checkout"}
        elif "Rate Limit" in event_choice:
            live_log = {"log_id": "LIVE-902", "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "endpoint": "/api/v1/auth", "status_code": 429, "latency_ms": 680.2, "cpu_usage": 39.4, "memory_mb": 1620.0, "payload_kb": 11.2, "message": "WARN: Burst threshold exceeded; upstream gateway returning 429 on /api/v1/auth"}
        elif "Memory Leak" in event_choice:
            live_log = {"log_id": "LIVE-903", "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "endpoint": "/api/v1/report-export", "status_code": 502, "latency_ms": 2940.7, "cpu_usage": 94.1, "memory_mb": 3980.5, "payload_kb": 840.0, "message": "CRITICAL: Worker memory threshold >90% exceeded; OOMKill imminent on /api/v1/report-export"}
        else:
            live_log = {"log_id": "LIVE-900", "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "endpoint": "/api/v1/users", "status_code": 200, "latency_ms": 132.4, "cpu_usage": 31.2, "memory_mb": 1410.0, "payload_kb": 18.0, "message": "INFO: Request processed successfully on /api/v1/users"}

        live_df = pd.DataFrame([live_log])
        res_df, live_stats = detector.predict(live_df)
        is_anom = int(res_df["predicted_anomaly"].iloc[0])
        score = float(res_df["anomaly_score"].iloc[0])

        lc1, lc2, lc3 = st.columns(3)
        lc1.metric("Stage-1 ML Verdict", "ANOMALY FLAGGED" if is_anom else "HEALTHY (FILTERED)")
        lc2.metric("Anomaly Score", f"{score:.4f}")
        lc3.metric("Triage Latency", f"{live_stats['inference_time_ms']} ms")

        if is_anom:
            with st.spinner("Escalating to Stage-2 FAISS RAG Copilot..."):
                copilot = load_rag_copilot()
                rca = copilot.generate_rca(live_log)
            st.success(f"Matched Runbook: `{rca['matched_runbook']}` | Cosine Similarity: `{rca['similarity_score']}` | RAG Latency: `{rca['rag_latency_ms']} ms`")
            st.markdown(f'<div class="rca-panel">{rca["rca_response"]}</div>', unsafe_allow_html=True)
        else:
            st.info("Healthy baseline event filtered out by Stage-1 ML. Stage-2 RAG was NOT invoked (0 LLM cost).")

with tab_copilot:
    st.markdown("##### Automated Root Cause Analysis & Remediation")
    if anomalies_df.empty:
        st.info("No anomalies detected.")
    else:
        selected_id = st.selectbox("Select Flagged Log ID for Deep-Dive RCA", anomalies_df["log_id"].tolist())
        selected_row = anomalies_df[anomalies_df["log_id"] == selected_id].iloc[0].to_dict()

        col_l, col_r = st.columns([1, 1.35])
        with col_l:
            st.markdown(f'<span class="badge-critical">{selected_row["severity"]} &nbsp;•&nbsp; SCORE {selected_row["anomaly_score"]}</span>', unsafe_allow_html=True)
            st.markdown("")
            st.json({
                "log_id": selected_row["log_id"],
                "endpoint": selected_row["endpoint"],
                "status_code": int(selected_row["status_code"]),
                "latency_ms": selected_row["latency_ms"],
                "cpu_usage_pct": selected_row["cpu_usage"],
                "memory_mb": selected_row["memory_mb"],
                "message": selected_row["message"]
            })

        with col_r:
            if st.button("Generate Grounded RCA", type="primary", use_container_width=True):
                with st.spinner("Retrieving verified SOP runbook via FAISS..."):
                    copilot = load_rag_copilot()
                    result = copilot.generate_rca(selected_row)

                m1, m2, m3 = st.columns(3)
                m1.metric("Runbook", result["matched_runbook"])
                m2.metric("Similarity", result["similarity_score"])
                m3.metric("Latency", f"{result['rag_latency_ms']} ms")
                st.markdown(f'<div class="rca-panel">{result["rca_response"]}</div>', unsafe_allow_html=True)
                st.caption(f"Execution Mode: `{result['mode']}`")

with tab_eval:
    st.markdown("##### Stage-1 ML & Stage-2 RAG Evaluation Benchmark")
    e1, e2 = st.columns(2)
    with e1:
        st.markdown("**Stage-1: Isolation Forest (Unsupervised)**")
        st.metric("Precision", telemetry.get("precision", "N/A"))
        st.metric("Recall", telemetry.get("recall", "N/A"))
        st.metric("F1 Score", telemetry.get("f1_score", "N/A"))
    with e2:
        st.markdown("**Stage-2: FAISS Runbook Retrieval**")
        if st.button("Run Live RAG Evaluation (30 Samples)", use_container_width=True):
            with st.spinner("Benchmarking vector search accuracy..."):
                copilot = load_rag_copilot()
                evaluator = SentinelEvaluator(copilot)
                rag_m = evaluator.evaluate_retrieval(anomalies_df, max_samples=30)
            st.metric("Retrieval Hit Rate", f"{rag_m['retrieval_hit_rate_pct']}%")
            st.metric("Avg Cosine Similarity", rag_m["avg_cosine_similarity"])
            st.metric("Avg Retrieval Latency", f"{rag_m['avg_retrieval_latency_ms']} ms")