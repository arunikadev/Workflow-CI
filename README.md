# Workflow-CI

Repositori Workflow CI untuk re-training otomatis model klasifikasi **Telco Customer Churn** menggunakan **MLflow Project** dan **GitHub Actions** (Kriteria 3 — Membangun Sistem Machine Learning, Dicoding).

## Struktur Repositori
```text
Workflow-CI/
├── .github/workflows/ci.yml
├── MLProject/
│   ├── MLProject
│   ├── conda.yaml
│   ├── modelling.py
│   └── telco_churn_preprocessing/
│       ├── train_data.csv
│       └── test_data.csv
├── model_artifacts/
│   └── latest_run/         # Artefak model hasil CI otomatis
└── README.md
```

## Cara Kerja Workflow CI
Setiap kali ada `push` ke branch `main` atau trigger manual (`workflow_dispatch`), GitHub Actions akan:
1. Menyiapkan Python 3.12.7 dan seluruh dependensi (`mlflow==2.19.0`).
2. Menjalankan `mlflow run MLProject --env-manager=local`.
3. Mengambil `run_id` terbaru beserta seluruh artefak model (`model/`, `estimator.html`, `metric_info.json`, `training_confusion_matrix.png`).
4. Menyimpan artefak hasil training ke **GitHub Actions Artifacts** dan commit langsung ke folder `model_artifacts/latest_run/` di repositori ini.
