"""Inference traffic generator against the monitored Telco Churn MLflow endpoint."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import pandas as pd
import requests


def parse_args() -> argparse.Namespace:
    default_csv = (
        Path(__file__).resolve().parent.parent
        / "MLProject"
        / "telco_churn_preprocessing"
        / "test_data.csv"
    )
    parser = argparse.ArgumentParser(description="Send inference requests to Prometheus exporter.")
    parser.add_argument("--url", type=str, default="http://127.0.0.1:8005/predict")
    parser.add_argument("--test-csv", type=Path, default=default_csv)
    parser.add_argument("--iterations", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--delay", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.test_csv)
    feature_df = df.drop(columns=["Churn"], errors="ignore")
    columns = list(feature_df.columns)

    print(f"Loaded {len(feature_df)} test samples with {len(columns)} features.")
    print(f"Sending {args.iterations} requests to {args.url} ...")

    for i in range(1, args.iterations + 1):
        # Periodically send a malformed payload to test error monitoring
        if i % 20 == 0:
            resp = requests.post(args.url, json={"invalid": True}, timeout=10)
            print(f"[{i:03d}/{args.iterations}] Malformed test -> HTTP {resp.status_code}")
            time.sleep(args.delay)
            continue

        sample = feature_df.sample(n=args.batch_size, random_state=42 + i)
        payload = {
            "dataframe_split": {
                "columns": columns,
                "data": sample.values.tolist(),
            }
        }
        try:
            resp = requests.post(args.url, json=payload, timeout=10)
            body = resp.json()
            print(
                f"[{i:03d}/{args.iterations}] HTTP {resp.status_code} | "
                f"predictions={body.get('predictions')} | "
                f"latency={body.get('latency_seconds')}s"
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[{i:03d}/{args.iterations}] Request failed: {exc}")

        time.sleep(args.delay)

    print("Inference traffic generation completed.")


if __name__ == "__main__":
    main()
