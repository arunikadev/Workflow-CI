# Telco Customer Churn – End-to-End MLOps Pipeline

[![MLflow CI Model Retraining](https://github.com/arunikadev/Workflow-CI/actions/workflows/ci.yml/badge.svg)](https://github.com/arunikadev/Workflow-CI/actions/workflows/ci.yml)
![Python 3.12.7](https://img.shields.io/badge/Python-3.12.7-3776AB?logo=python&logoColor=white)
![MLflow 2.19.0](https://img.shields.io/badge/MLflow-2.19.0-0194E2?logo=mlflow&logoColor=white)
![scikit-learn 1.5.2](https://img.shields.io/badge/scikit--learn-1.5.2-F7931E?logo=scikitlearn&logoColor=white)
![Prometheus](https://img.shields.io/badge/Prometheus-E6522C?logo=prometheus&logoColor=white)
![Grafana](https://img.shields.io/badge/Grafana-F46800?logo=grafana&logoColor=white)

An end-to-end MLOps pipeline for **Telco Customer Churn** binary classification, covering hyperparameter tuning, MLflow experiment tracking, automated Continuous Integration (CI) model retraining via **MLflow Projects** and **GitHub Actions**, and production-style model serving monitored with **Prometheus** and **Grafana**.

This repository builds on the automated data preprocessing pipeline in [arunikadev/Eksperimen_SML_Akhmad-Hidayat](https://github.com/arunikadev/Eksperimen_SML_Akhmad-Hidayat).

## Architecture Overview

1. **Automated Data Preprocessing** ([Eksperimen_SML_Akhmad-Hidayat](https://github.com/arunikadev/Eksperimen_SML_Akhmad-Hidayat)) — Cleans raw IBM Telco Customer Churn data (IQR outlier clipping, tenure binning, one-hot encoding, leakage-free `StandardScaler`, 80:20 stratified split) via GitHub Actions.
2. **Hyperparameter Tuning & Experiment Tracking** (`MLProject/modelling_tuning.py`) — Evaluates 16 `RandomForestClassifier` configurations with 5-fold stratified cross-validation, logging parameters, train/CV/test metrics, model signatures, ROC curves, confusion matrices, and feature importances to MLflow.
3. **CI Model Retraining** (`.github/workflows/ci.yml` + `MLProject/`) — Automatically retrains the model via `mlflow run` on every push to `main` (excluding `model_artifacts/**`) or manual `workflow_dispatch`, versions artifacts in `model_artifacts/latest_run/`, and uploads them as GitHub Actions Artifacts.
4. **Model Serving, Monitoring & Alerting** (`monitoring/`) — Serves the MLflow model behind a Flask/Waitress inference gateway that exposes 10 custom Prometheus metrics, visualized in Grafana with automated email alerting via Docker Compose.

## Repository Structure

```text
Workflow-CI/
├── .github/
│   └── workflows/
│       └── ci.yml                              # GitHub Actions workflow for automated CI retraining
├── MLProject/
│   ├── MLProject                               # MLflow Project entry point and hyperparameters
│   ├── conda.yaml                              # Conda/pip environment specification
│   ├── modelling.py                            # CI RandomForest training & MLflow logging script
│   ├── modelling_tuning.py                     # 5-fold CV hyperparameter tuning & diagnostic logging
│   └── telco_churn_preprocessing/
│       ├── train_data.csv                      # Training split (5,616 rows, 33 features + target)
│       └── test_data.csv                       # Test split (1,405 rows, 33 features + target)
├── model_artifacts/
│   └── latest_run/                             # Versioned artifacts from the latest CI run
│       ├── model/                              # scikit-learn MLmodel, model.pkl, signature & input example
│       ├── estimator.html                      # Interactive HTML representation of the fitted estimator
│       ├── metric_info.json                    # Train and test evaluation metrics summary
│       ├── run_id.txt                          # Latest MLflow run ID
│       └── training_confusion_matrix.png       # Training confusion matrix plot
├── monitoring/
│   ├── prometheus_exporter.py                  # Flask/Waitress inference gateway + 10 Prometheus metrics
│   ├── inference.py                            # Synthetic traffic generator (including malformed payload tests)
│   ├── prometheus.yml                          # Prometheus scrape configuration
│   ├── docker-compose.yml                      # Prometheus, Grafana, and Mailpit SMTP stack
│   └── requirements.txt                        # Monitoring gateway & traffic generator dependencies
├── docs/
│   └── images/                                 # MLflow, Grafana dashboard, and alerting previews
└── README.md
```

## CI Model & Latest Evaluation Metrics

`MLProject/modelling.py` trains a `RandomForestClassifier` (`class_weight="balanced"`, `random_state=42`) on the 33 engineered features. Configurable MLflow Project parameters:

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `n_estimators` | `int` | `150` | Number of trees in the Random Forest |
| `max_depth` | `int` | `10` | Maximum tree depth |
| `min_samples_split` | `int` | `5` | Minimum samples required to split an internal node |
| `dataset_dir` | `str` | `telco_churn_preprocessing` | Dataset directory relative to `MLProject/` |

Metrics from the latest CI run (`model_artifacts/latest_run/metric_info.json`, Run ID `4e8e224cc71b4b149d351d2208967357`):

| Metric | Train | Test |
| :--- | ---: | ---: |
| Accuracy | 0.8406 | 0.7744 |
| F1 Score | 0.7465 | 0.6292 |
| Precision | 0.6442 | 0.5569 |
| Recall | 0.8875 | 0.7231 |
| ROC-AUC | 0.9309 | 0.8384 |
| Log Loss | 0.3564 | 0.4591 |

### MLflow Experiment Tracking Preview

![MLflow Experiment Tracking Dashboard](docs/images/mlflow_dashboard.jpg)

## Serving, Monitoring & Alerting

`monitoring/prometheus_exporter.py` proxies `/predict` requests to the MLflow model server (`http://127.0.0.1:5002/invocations`) and exports **10 custom metrics** at `/metrics`:

| Metric | Type | Description |
| :--- | :--- | :--- |
| `http_requests_total` | Counter | Total HTTP inference requests received |
| `http_request_errors_total` | Counter | Total failed or malformed inference requests |
| `model_inference_latency_seconds` | Gauge | Latest inference response latency (seconds) |
| `model_throughput_requests_per_min` | Gauge | Rolling request count over the last 60 seconds |
| `model_predictions_total` | Counter | Total individual predictions produced |
| `model_churn_positive_total` | Counter | Total predictions classified as Churn (`1`) |
| `model_churn_negative_total` | Counter | Total predictions classified as Not Churn (`0`) |
| `model_payload_size_bytes` | Gauge | Incoming request payload size in bytes |
| `system_cpu_usage_percent` | Gauge | Host CPU utilization (%) |
| `system_ram_usage_percent` | Gauge | Host RAM utilization (%) |

### Grafana Dashboard & Alerting Previews

![Grafana Monitoring Dashboard](docs/images/grafana_dashboard.png)

![Grafana Alert Notification](docs/images/grafana_alert.png)

## Quick Start

### 1. Set Up Python Environment

Python `3.12.7` is recommended:

```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate

pip install mlflow==2.19.0 sqlalchemy==2.0.36 scikit-learn==1.5.2 pandas==2.2.3 numpy==2.1.3 matplotlib==3.9.2 seaborn==0.13.2 joblib==1.4.2 scipy==1.14.1
pip install -r monitoring/requirements.txt
```

### 2. Run CI MLflow Project Locally

```bash
mlflow run MLProject --env-manager=local --experiment-name telco-churn-ci
```

Override hyperparameters with `-P`:

```bash
mlflow run MLProject --env-manager=local --experiment-name telco-churn-ci \
  -P n_estimators=200 \
  -P max_depth=12 \
  -P min_samples_split=4
```

### 3. Run Hyperparameter Tuning with MLflow Tracking

Start a local MLflow tracking server, then run the 16-trial grid search with 5-fold stratified CV:

```bash
mlflow server --host 127.0.0.1 --port 5000
# In another terminal:
python MLProject/modelling_tuning.py
```

### 4. Serve Model & Launch Monitoring Stack

1. Serve the latest trained model artifact:
   ```bash
   mlflow models serve -m model_artifacts/latest_run/model -p 5002 --no-conda
   ```
2. Start Prometheus, Grafana (`http://localhost:3000`, `admin`/`admin`), and Mailpit (`http://localhost:8025`):
   ```bash
   docker compose -f monitoring/docker-compose.yml up -d
   ```
3. Launch the Flask/Waitress Prometheus exporter (`http://127.0.0.1:8005`):
   ```bash
   python monitoring/prometheus_exporter.py
   ```
4. Generate inference traffic (including periodic malformed payloads to verify error tracking):
   ```bash
   python monitoring/inference.py --iterations 60 --batch-size 3 --delay 1.0
   ```

## Related Repository

- **Data Exploration & Automated Preprocessing CI**: [arunikadev/Eksperimen_SML_Akhmad-Hidayat](https://github.com/arunikadev/Eksperimen_SML_Akhmad-Hidayat)
