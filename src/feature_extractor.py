import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler


class LogFeatureExtractor:
    """
    Cleans raw telemetry logs and engineers behavioral features for anomaly detection.
    Uses RobustScaler so extreme outlier spikes do not distort baseline scaling.
    """

    def __init__(self):
        self.scaler = RobustScaler()
        self.feature_columns = [
            "status_code",
            "latency_ms",
            "cpu_usage",
            "memory_mb",
            "payload_kb",
            "is_error_status",
            "rolling_latency_ratio",
            "resource_pressure_idx"
        ]

    def clean_and_engineer(self, df: pd.DataFrame) -> pd.DataFrame:
        data = df.copy()

        # 1. Defensive Data Cleaning: handle corrupt/missing numeric telemetry
        numeric_cols = ["status_code", "latency_ms", "cpu_usage", "memory_mb", "payload_kb"]
        for col in numeric_cols:
            data[col] = pd.to_numeric(data[col], errors="coerce")
            data[col] = data[col].fillna(data[col].median())

        # 2. Domain Feature 1: Binary Error Signal (4xx/5xx HTTP status codes)
        data["is_error_status"] = (data["status_code"] >= 400).astype(int)

        # 3. Domain Feature 2: Relative Latency Spike (Current vs Rolling 15-request Median)
        rolling_med = data["latency_ms"].rolling(window=15, min_periods=1).median()
        data["rolling_latency_ratio"] = (data["latency_ms"] / (rolling_med + 1e-5)).round(3)

        # 4. Domain Feature 3: Combined Hardware Saturation Index (assuming 4096MB RAM limit)
        data["resource_pressure_idx"] = (
            0.5 * (data["cpu_usage"] / 100.0) + 0.5 * (data["memory_mb"] / 4096.0)
        ).round(4)

        return data

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        engineered = self.clean_and_engineer(df)
        return self.scaler.fit_transform(engineered[self.feature_columns])

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        engineered = self.clean_and_engineer(df)
        return self.scaler.transform(engineered[self.feature_columns])