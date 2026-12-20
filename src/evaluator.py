import time
import numpy as np
import pandas as pd
from src.rag_copilot import IncidentRAGCopilot


class SentinelEvaluator:
    """
    Benchmarks Stage-2 RAG retrieval accuracy, confidence, and latency
    across detected production anomalies.
    """

    def __init__(self, copilot: IncidentRAGCopilot):
        self.copilot = copilot
        self.expected_map = {
            "DB_Pool_Exhaustion": "db_connection_pool.md",
            "Rate_Limit_Spike": "api_rate_limit_503.md",
            "Memory_Leak_OOM": "memory_leak_oom.md"
        }

    def evaluate_retrieval(self, anomalies_df: pd.DataFrame, max_samples: int = 30) -> dict:
        if anomalies_df.empty:
            return {"hit_rate_pct": 0.0, "avg_similarity": 0.0, "avg_latency_ms": 0.0, "samples_tested": 0}

        sample_df = anomalies_df.head(max_samples)
        hits = 0
        sim_scores = []
        latencies = []

        for _, row in sample_df.iterrows():
            start = time.perf_counter()
            query = (
                f"Endpoint: {row.get('endpoint')} | Status: {row.get('status_code')} | "
                f"Latency: {row.get('latency_ms')}ms | CPU: {row.get('cpu_usage')}% | "
                f"Memory: {row.get('memory_mb')}MB | Log: {row.get('message')}"
            )
            matched_doc, _, score = self.copilot.retrieve_sop(query, top_k=1)
            elapsed_ms = (time.perf_counter() - start) * 1000

            expected_doc = self.expected_map.get(row.get("incident_type"))
            if expected_doc and matched_doc == expected_doc:
                hits += 1

            sim_scores.append(score)
            latencies.append(elapsed_ms)

        total = len(sample_df)
        return {
            "samples_tested": total,
            "retrieval_hit_rate_pct": round((hits / total) * 100, 2),
            "avg_cosine_similarity": round(float(np.mean(sim_scores)), 4),
            "avg_retrieval_latency_ms": round(float(np.mean(latencies)), 2)
        }


if __name__ == "__main__":
    df = pd.read_csv("data/raw_logs.csv")
    anomalies = df[df["true_label"] == 1]
    copilot = IncidentRAGCopilot()
    evaluator = SentinelEvaluator(copilot)
    print("Stage-2 RAG Evaluation Metrics:", evaluator.evaluate_retrieval(anomalies, max_samples=30))