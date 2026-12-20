# AutoOps Sentinel

**Autonomous Two-Stage ML Triage & Guardrailed RAG Incident Response Platform**

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/ML-Isolation%20Forest-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![FAISS](https://img.shields.io/badge/Vector%20Store-FAISS%20CPU-00A67E?style=flat-square)
![Streamlit](https://img.shields.io/badge/UI-Streamlit%20%2B%20Plotly-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Container-Docker-2496ED?style=flat-square&logo=docker&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-4%2F4%20Passing-2EA44F?style=flat-square)

**Live Demo:** `https://autoops-sentinel.streamlit.app/` | **Repo:** `https://github.com/Sanchita-Dev007/AutoOps-Sentinel`

## Problem & Solution

Sending every microservice log directly to an LLM for Root Cause Analysis (RCA) is expensive, slow, and prone to hallucinations. **AutoOps Sentinel** solves this with a two-stage hybrid architecture:

1. **Stage-1 (Fast ML Triage):** Unsupervised `Isolation Forest` with `RobustScaler` filters out ~92% of healthy traffic in milliseconds at zero LLM cost.
2. **Stage-2 (Guardrailed RAG Copilot):** Only flagged anomalies hit `FAISS` vector search (`all-MiniLM-L6-v2`) to retrieve verified SOP runbooks. A `0.30` cosine similarity guardrail escalates unknown errors to L2 engineers instead of guessing.

## Key Results (Local CPU Benchmark)

Tested on `1,000` simulated microservice logs with `8%` injected failures (`DB Pool`, `Rate Limit`, `Memory Leak`):

| Metric | Value | Impact |
| :--- | :--- | :--- |
| LLM API Calls Saved | `92.0%` | Est. `~$2,300/mo` saved at `10M` logs/month |
| Stage-1 ML Latency | `51.3 – 108.0 ms` | `~0.05 – 0.11 ms` per log on CPU |
| Stage-2 RAG Hit Rate | `100.0%` (30 samples) | Correct SOP runbook retrieved in top-1 |
| Avg Cosine Similarity | `0.5567 – 0.6087` | Safely above the `0.30` hallucination guardrail |
| Test Suite (`pytest`) | `4 / 4 passing` | Covers schema, NaN handling, ML triage, and RAG |

*Note: Stage-1 triage achieves `1.0` F1 on cleanly separated simulated signatures; on noisy real-world streams, expected F1 is typically `0.85–0.92`.*

## Architecture

Raw Logs -> Feature Engineering (RobustScaler, 8 features) -> Stage-1: Isolation Forest Triage -> Normal (~92%): Filtered at 0 LLM cost | Anomaly (~8%): Stage-2 FAISS + all-MiniLM-L6-v2 -> (sim < 0.30: UNKNOWN_INCIDENT escalation | sim >= 0.30: Grounded SOP RCA & Fixes)

## Dashboard Highlights

- **Observability Overview:** KPI strip, latency stream with anomaly overlays, incident breakdown, CPU vs Memory saturation map, and priority queue.
- **Live Incident Simulator:** Inject real-time failures (`HTTP 504/429/502`) or healthy traffic to test triage and RAG live.
- **ROI Estimator:** Sidebar calculator modeling monthly LLM API savings across `1M–50M` logs/month.
- **Zero-Key Fallback:** Runs cleanly in `local_grounded_rag` mode even without a `GEMINI_API_KEY`.

## Quick Start

git clone https://github.com/Sanchita-Dev007/AutoOps-Sentinel.git && cd AutoOps-Sentinel && pip install -r requirements.txt && python src/log_generator.py && python -m pytest -v && streamlit run app.py

Docker: docker build -t autoops-sentinel . && docker run -p 8501:8501 autoops-sentinel

*(Optional: set `GEMINI_API_KEY` to enable live Gemini RCA synthesis.)*

## Author

**Sanchita Kumari** — B.E. CSE (AI & ML), Chandigarh University | [@Sanchita-Dev007](https://github.com/Sanchita-Dev007)