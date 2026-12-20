import time
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score
from src.feature_extractor import LogFeatureExtractor


class SentinelAnomalyDetector:
    """
    Stage-1 Unsupervised ML Triage Engine using Isolation Forest.
    Filters out healthy baseline logs in sub-millisecond latency so expensive
    GenAI RAG inference is triggered strictly on verified anomalies.
    """

    def __init__(self, contamination: float = 0.08, n_estimators: int = 150, random_state: int = 42):
        self.extractor = LogFeatureExtractor()
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            max_samples="auto",
            random_state=random_state,
            n_jobs=-1
        )
        self.is_fitted = False

    def fit(self, df: pd.DataFrame) -> None:
        X = self.extractor.fit_transform(df)
        self.model.fit(X)
        self.is_fitted = True

    def predict(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before calling predict().")

        start_time = time.perf_counter()
        engineered_df = self.extractor.clean_and_engineer(df)
        X = self.extractor.scaler.transform(engineered_df[self.extractor.feature_columns])

        # IsolationForest outputs -1 for anomaly, +1 for normal
        raw_preds = self.model.predict(X)
        # decision_function: lower/negative scores indicate stronger anomalies
        raw_scores = self.model.decision_function(X)

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        result_df = engineered_df.copy()
        result_df["predicted_anomaly"] = (raw_preds == -1).astype(int)
        # Normalize anomaly severity score between 0 (normal) and 1 (critical anomaly)
        norm_severity = 1 - (
            (raw_scores - raw_scores.min()) / (raw_scores.max() - raw_scores.min() + 1e-8)
        )
        result_df["anomaly_score"] = np.round(norm_severity, 4)

        # Assign operational severity tier based on score
        result_df["severity"] = pd.cut(
            result_df["anomaly_score"],
            bins=[-0.01, 0.55, 0.78, 1.01],
            labels=["NORMAL", "HIGH", "CRITICAL"]
        ).astype(str)

        # Calculate LLM cost savings achieved by Stage-1 ML filtering
        total_logs = len(result_df)
        flagged_logs = int(result_df["predicted_anomaly"].sum())
        llm_calls_saved_pct = round(((total_logs - flagged_logs) / total_logs) * 100, 2)

        telemetry = {
            "total_logs_processed": total_logs,
            "anomalies_detected": flagged_logs,
            "inference_time_ms": round(elapsed_ms, 2),
            "llm_calls_saved_pct": llm_calls_saved_pct
        }

        # Evaluate against ground truth if available (for benchmarking/testing only)
        if "true_label" in result_df.columns:
            y_true = result_df["true_label"]
            y_pred = result_df["predicted_anomaly"]
            telemetry["precision"] = round(precision_score(y_true, y_pred, zero_division=0), 4)
            telemetry["recall"] = round(recall_score(y_true, y_pred, zero_division=0), 4)
            telemetry["f1_score"] = round(f1_score(y_true, y_pred, zero_division=0), 4)

        return result_df, telemetry


if __name__ == "__main__":
    logs_df = pd.read_csv("data/raw_logs.csv")
    detector = SentinelAnomalyDetector(contamination=0.08)
    detector.fit(logs_df)
    scored_df, stats = detector.predict(logs_df)
    print("Stage-1 ML Triage Telemetry:", stats)