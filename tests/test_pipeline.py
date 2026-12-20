import pandas as pd
from src.log_generator import generate_production_logs
from src.feature_extractor import LogFeatureExtractor
from src.anomaly_detector import SentinelAnomalyDetector
from src.rag_copilot import IncidentRAGCopilot


def test_log_generator_schema_and_ratio():
    df = generate_production_logs(num_records=200, anomaly_ratio=0.10, seed=42)
    assert len(df) == 200
    assert df["true_label"].sum() == 20
    expected_cols = {
        "log_id", "timestamp", "endpoint", "status_code",
        "latency_ms", "cpu_usage", "memory_mb", "payload_kb",
        "message", "true_label", "incident_type"
    }
    assert expected_cols.issubset(set(df.columns))


def test_feature_extractor_handles_missing_values():
    df = generate_production_logs(num_records=100, anomaly_ratio=0.08, seed=7)
    df.loc[0, "latency_ms"] = None
    extractor = LogFeatureExtractor()
    X = extractor.fit_transform(df)
    assert X.shape == (100, 8)
    assert not pd.isna(X).any()


def test_anomaly_detector_triage_and_savings():
    df = generate_production_logs(num_records=300, anomaly_ratio=0.08, seed=42)
    detector = SentinelAnomalyDetector(contamination=0.08)
    detector.fit(df)
    scored_df, telemetry = detector.predict(df)
    assert "predicted_anomaly" in scored_df.columns
    assert "anomaly_score" in scored_df.columns
    assert telemetry["llm_calls_saved_pct"] >= 85.0
    assert telemetry["f1_score"] >= 0.85


def test_rag_copilot_matches_correct_runbook():
    copilot = IncidentRAGCopilot(runbooks_dir="data/runbooks", similarity_threshold=0.30)
    db_log = {
        "endpoint": "/api/v1/checkout",
        "status_code": 504,
        "latency_ms": 4800.0,
        "cpu_usage": 62.0,
        "memory_mb": 2300.0,
        "message": "ERROR: TimeoutError: QueuePool limit of size 20 overflow 10 reached on /api/v1/checkout"
    }
    result = copilot.generate_rca(db_log)
    assert result["matched_runbook"] == "db_connection_pool.md"
    assert result["similarity_score"] >= 0.30