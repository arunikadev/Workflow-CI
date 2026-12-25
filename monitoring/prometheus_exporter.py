"""Prometheus metrics exporter & inference gateway for Telco Churn MLflow model."""

from __future__ import annotations

import os
import threading
import time
from collections import deque

from flask import Flask, Response, jsonify, request
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, generate_latest
import psutil
import requests

MLFLOW_SERVE_URL = os.getenv("MLFLOW_SERVE_URL", "http://127.0.0.1:5002/invocations")
EXPORTER_HOST = os.getenv("EXPORTER_HOST", "0.0.0.0")
EXPORTER_PORT = int(os.getenv("EXPORTER_PORT", "8005"))

app = Flask(__name__)

# 10 Custom Prometheus Metrics
HTTP_REQUESTS_TOTAL = Counter(
    "http_requests_total",
    "Total HTTP requests received by the ML inference gateway",
)
HTTP_REQUEST_ERRORS_TOTAL = Counter(
    "http_request_errors_total",
    "Total failed HTTP inference requests",
)
MODEL_INFERENCE_LATENCY_SECONDS = Gauge(
    "model_inference_latency_seconds",
    "Latest ML model inference response latency in seconds",
)
MODEL_THROUGHPUT_RPM = Gauge(
    "model_throughput_requests_per_min",
    "Rolling count of inference requests served in the last 60 seconds",
)
MODEL_PREDICTIONS_TOTAL = Counter(
    "model_predictions_total",
    "Total individual predictions produced by the ML model",
)
MODEL_CHURN_POSITIVE_TOTAL = Counter(
    "model_churn_positive_total",
    "Total predictions classified as Churn (1)",
)
MODEL_CHURN_NEGATIVE_TOTAL = Counter(
    "model_churn_negative_total",
    "Total predictions classified as Not Churn (0)",
)
MODEL_PAYLOAD_SIZE_BYTES = Gauge(
    "model_payload_size_bytes",
    "Payload size of the latest incoming inference request in bytes",
)
SYSTEM_CPU_USAGE_PERCENT = Gauge(
    "system_cpu_usage_percent",
    "Host system CPU usage percentage",
)
SYSTEM_RAM_USAGE_PERCENT = Gauge(
    "system_ram_usage_percent",
    "Host system RAM usage percentage",
)

_request_timestamps: deque[float] = deque()
_lock = threading.Lock()


def _update_throughput() -> None:
    now = time.time()
    cutoff = now - 60.0
    with _lock:
        while _request_timestamps and _request_timestamps[0] < cutoff:
            _request_timestamps.popleft()
        MODEL_THROUGHPUT_RPM.set(len(_request_timestamps))


def _system_metrics_worker() -> None:
    while True:
        SYSTEM_CPU_USAGE_PERCENT.set(psutil.cpu_percent(interval=1))
        SYSTEM_RAM_USAGE_PERCENT.set(psutil.virtual_memory().percent)
        _update_throughput()
        time.sleep(1)


@app.route("/health", methods=["GET"])
def health() -> tuple[Response, int]:
    return jsonify({"status": "ok", "mlflow_target": MLFLOW_SERVE_URL}), 200


@app.route("/metrics", methods=["GET"])
def metrics() -> Response:
    _update_throughput()
    return Response(generate_latest(), mimetype=CONTENT_TYPE_LATEST)


@app.route("/predict", methods=["POST"])
def predict() -> tuple[Response, int]:
    start_time = time.perf_counter()
    HTTP_REQUESTS_TOTAL.inc()

    with _lock:
        _request_timestamps.append(time.time())
    _update_throughput()

    raw_body = request.get_data() or b""
    MODEL_PAYLOAD_SIZE_BYTES.set(len(raw_body))

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or (
        "dataframe_split" not in payload and "instances" not in payload
    ):
        HTTP_REQUEST_ERRORS_TOTAL.inc()
        MODEL_INFERENCE_LATENCY_SECONDS.set(time.perf_counter() - start_time)
        return jsonify({"error": "Invalid payload; expected dataframe_split or instances"}), 400

    try:
        upstream = requests.post(
            MLFLOW_SERVE_URL,
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=15,
        )
        latency = time.perf_counter() - start_time
        MODEL_INFERENCE_LATENCY_SECONDS.set(latency)

        if upstream.status_code != 200:
            HTTP_REQUEST_ERRORS_TOTAL.inc()
            return jsonify({"error": "Upstream model error", "details": upstream.text}), upstream.status_code

        result = upstream.json()
        predictions = result.get("predictions", [])
        if isinstance(predictions, list):
            MODEL_PREDICTIONS_TOTAL.inc(len(predictions))
            for pred in predictions:
                if int(pred) == 1:
                    MODEL_CHURN_POSITIVE_TOTAL.inc()
                else:
                    MODEL_CHURN_NEGATIVE_TOTAL.inc()

        return jsonify({"predictions": predictions, "latency_seconds": round(latency, 5)}), 200
    except Exception as exc:  # noqa: BLE001
        HTTP_REQUEST_ERRORS_TOTAL.inc()
        MODEL_INFERENCE_LATENCY_SECONDS.set(time.perf_counter() - start_time)
        return jsonify({"error": str(exc)}), 502


if __name__ == "__main__":
    bg_thread = threading.Thread(target=_system_metrics_worker, daemon=True)
    bg_thread.start()
    print(f"Starting Prometheus ML Exporter on http://{EXPORTER_HOST}:{EXPORTER_PORT}")
    print(f"Forwarding /predict requests to {MLFLOW_SERVE_URL}")
    from waitress import serve

    serve(app, host=EXPORTER_HOST, port=EXPORTER_PORT, threads=8)
