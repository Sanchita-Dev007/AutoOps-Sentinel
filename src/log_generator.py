import random
from datetime import datetime, timedelta
import pandas as pd
import numpy as np


def generate_production_logs(num_records: int = 1000, anomaly_ratio: float = 0.08, seed: int = 42) -> pd.DataFrame:
    """
    Generates realistic microservice telemetry logs with injected operational anomalies.
    """
    np.random.seed(seed)
    random.seed(seed)

    endpoints = ["/api/v1/users", "/api/v1/checkout", "/api/v1/search", "/api/v1/auth", "/api/v1/report-export"]
    base_time = datetime.now() - timedelta(minutes=num_records)
    records = []

    num_anomalies = int(num_records * anomaly_ratio)
    anomaly_indices = set(random.sample(range(50, num_records), num_anomalies))

    for i in range(num_records):
        timestamp = base_time + timedelta(seconds=i * 3)

        if i not in anomaly_indices:
            # Healthy baseline traffic
            endpoint = random.choice(endpoints)
            status_code = np.random.choice([200, 201, 204], p=[0.85, 0.10, 0.05])
            latency_ms = max(25.0, round(np.random.normal(loc=145, scale=35), 2))
            cpu_usage = round(np.random.normal(loc=34, scale=8), 2)
            memory_mb = round(np.random.normal(loc=1450, scale=180), 2)
            payload_kb = round(np.random.exponential(scale=28), 2)
            message = f"INFO: Request processed successfully on {endpoint}"
            true_label = 0
            incident_type = "Normal"
        else:
            # Inject realistic production failure signatures
            incident_choice = random.choice(["DB_POOL", "RATE_LIMIT", "MEMORY_LEAK"])
            true_label = 1

            if incident_choice == "DB_POOL":
                endpoint = "/api/v1/checkout"
                status_code = random.choice([500, 504])
                latency_ms = round(np.random.uniform(3600, 6200), 2)
                cpu_usage = round(np.random.uniform(55, 75), 2)
                memory_mb = round(np.random.uniform(2100, 2600), 2)
                payload_kb = round(np.random.uniform(15, 45), 2)
                message = "ERROR: TimeoutError: QueuePool limit of size 20 overflow 10 reached on /api/v1/checkout"
                incident_type = "DB_Pool_Exhaustion"

            elif incident_choice == "RATE_LIMIT":
                endpoint = random.choice(["/api/v1/auth", "/api/v1/search"])
                status_code = random.choice([429, 503])
                latency_ms = round(np.random.uniform(450, 1200), 2)
                cpu_usage = round(np.random.uniform(35, 48), 2)
                memory_mb = round(np.random.uniform(1500, 1850), 2)
                payload_kb = round(np.random.uniform(5, 22), 2)
                message = f"WARN: Burst threshold exceeded; upstream gateway returning {status_code} on {endpoint}"
                incident_type = "Rate_Limit_Spike"

            else:  # MEMORY_LEAK
                endpoint = "/api/v1/report-export"
                status_code = 502
                latency_ms = round(np.random.uniform(2200, 3400), 2)
                cpu_usage = round(np.random.uniform(88, 98), 2)
                memory_mb = round(np.random.uniform(3650, 4050), 2)
                payload_kb = round(np.random.uniform(520, 1200), 2)
                message = "CRITICAL: Worker memory threshold >90% exceeded; OOMKill imminent on /api/v1/report-export"
                incident_type = "Memory_Leak_OOM"

        records.append({
            "log_id": f"LOG-{10000 + i}",
            "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            "endpoint": endpoint,
            "status_code": int(status_code),
            "latency_ms": latency_ms,
            "cpu_usage": cpu_usage,
            "memory_mb": memory_mb,
            "payload_kb": payload_kb,
            "message": message,
            "true_label": true_label,
            "incident_type": incident_type
        })

    return pd.DataFrame(records)


if __name__ == "__main__":
    df = generate_production_logs(1000)
    df.to_csv("data/raw_logs.csv", index=False)
    print(f"Generated {len(df)} logs | Anomalies: {df['true_label'].sum()}")