# Workflow-CI

[![MLflow CI Model Retraining](https://github.com/arunikadev/Workflow-CI/actions/workflows/ci.yml/badge.svg)](https://github.com/arunikadev/Workflow-CI/actions/workflows/ci.yml)
![Python 3.12.7](https://img.shields.io/badge/Python-3.12.7-3776AB?logo=python&logoColor=white)
![MLflow 2.19.0](https://img.shields.io/badge/MLflow-2.19.0-0194E2?logo=mlflow&logoColor=white)
![scikit-learn 1.5.2](https://img.shields.io/badge/scikit--learn-1.5.2-F7931E?logo=scikitlearn&logoColor=white)

Pipeline Continuous Integration (CI) untuk pelatihan ulang (*retraining*) otomatis model klasifikasi **Telco Customer Churn** menggunakan **MLflow Project** dan **GitHub Actions**. Repositori ini merupakan bagian dari proyek **Membangun Sistem Machine Learning (Dicoding), Kriteria 3**, yang melanjutkan tahap preprocessing dari [Eksperimen_SML_Akhmad-Hidayat](https://github.com/arunikadev/Eksperimen_SML_Akhmad-Hidayat).

## Ringkasan Pipeline

Setiap kali terjadi `push` ke branch `main` (di luar direktori `model_artifacts/**`) atau pemicuan manual melalui `workflow_dispatch`, workflow [`.github/workflows/ci.yml`](.github/workflows/ci.yml) menjalankan tahapan berikut pada runner `ubuntu-24.04`:

1. Menyiapkan lingkungan Python `3.12.7` dan menginstal dependensi (`mlflow==2.19.0`, `scikit-learn==1.5.2`, `pandas==2.2.3`, dan dependensi pendukung lain).
2. Mengatur `MLFLOW_TRACKING_URI` ke direktori lokal runner (`file://<workspace>/mlruns`).
3. Menjalankan MLflow Project melalui perintah `mlflow run MLProject --env-manager=local --experiment-name telco-churn-ci`.
4. Mengambil `run_id` terbaru beserta seluruh artefak pelatihan (`model/`, `estimator.html`, `metric_info.json`, dan `training_confusion_matrix.png`) lalu menyalinnya ke `model_artifacts/latest_run/` bersama berkas `run_id.txt`.
5. Mengunggah artefak ke **GitHub Actions Artifacts** (`mlflow-model-<RUN_ID>`) dan melakukan commit otomatis ke `model_artifacts/latest_run/` dengan penanda `[skip ci]`.

## Struktur Repositori

```text
Workflow-CI/
├── .github/
│   └── workflows/
│       └── ci.yml                          # Workflow GitHub Actions untuk retraining otomatis
├── MLProject/
│   ├── MLProject                           # Definisi entry point dan parameter MLflow Project
│   ├── conda.yaml                          # Spesifikasi lingkungan Conda/pip
│   ├── modelling.py                        # Skrip pelatihan RandomForest dan logging MLflow
│   └── telco_churn_preprocessing/
│       ├── train_data.csv                  # Data latih (5.616 baris, 34 kolom)
│       └── test_data.csv                   # Data uji (1.405 baris, 34 kolom)
├── model_artifacts/
│   └── latest_run/                         # Artefak model dari eksekusi CI terbaru
│       ├── model/                          # Model scikit-learn (MLmodel, model.pkl, signature, input_example)
│       ├── estimator.html                  # Representasi HTML estimator scikit-learn
│       ├── metric_info.json                # Ringkasan metrik train dan test
│       ├── run_id.txt                      # ID eksekusi MLflow terbaru
│       └── training_confusion_matrix.png   # Visualisasi confusion matrix data latih
├── .gitattributes                          # Mengecualikan artefak generated dari statistik bahasa GitHub
└── README.md
```

## Model dan Parameter MLflow Project

Skrip [`MLProject/modelling.py`](MLProject/modelling.py) melatih `RandomForestClassifier` dengan `class_weight="balanced"` dan `random_state=42` pada dataset Telco Customer Churn yang telah diproses (33 fitur + 1 target `Churn`).

Parameter yang dapat dikonfigurasi lewat [`MLProject/MLProject`](MLProject/MLProject):

| Parameter | Tipe | Nilai Default | Keterangan |
| :--- | :--- | :--- | :--- |
| `n_estimators` | `int` | `150` | Jumlah pohon keputusan dalam Random Forest |
| `max_depth` | `int` | `10` | Kedalaman maksimum tiap pohon |
| `min_samples_split` | `int` | `5` | Jumlah sampel minimum untuk memecah node |
| `dataset_dir` | `str` | `telco_churn_preprocessing` | Direktori dataset relatif terhadap folder `MLProject/` |

## Hasil Evaluasi CI Terbaru

Metrik berikut diambil dari [`model_artifacts/latest_run/metric_info.json`](model_artifacts/latest_run/metric_info.json) (Run ID: `4e8e224cc71b4b149d351d2208967357`) menggunakan konfigurasi parameter default:

| Metrik | Train | Test |
| :--- | ---: | ---: |
| Accuracy | 0.8406 | 0.7744 |
| F1 Score | 0.7465 | 0.6292 |
| Precision | 0.6442 | 0.5569 |
| Recall | 0.8875 | 0.7231 |
| ROC AUC | 0.9309 | 0.8384 |
| Log Loss | 0.3564 | 0.4591 |

## Menjalankan Secara Lokal

### 1. Siapkan Lingkungan

Disarankan menggunakan Python `3.12.7`:

```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate

pip install mlflow==2.19.0 sqlalchemy==2.0.36 scikit-learn==1.5.2 pandas==2.2.3 numpy==2.1.3 matplotlib==3.9.2 seaborn==0.13.2 joblib==1.4.2 scipy==1.14.1
```

### 2. Jalankan MLflow Project

Dengan parameter default:

```bash
mlflow run MLProject --env-manager=local --experiment-name telco-churn-ci
```

Atau dengan mengganti hyperparameter melalui flag `-P`:

```bash
mlflow run MLProject --env-manager=local --experiment-name telco-churn-ci \
  -P n_estimators=200 \
  -P max_depth=12 \
  -P min_samples_split=4
```

### 3. Lihat Hasil Tracking di MLflow UI

```bash
mlflow ui --backend-store-uri ./mlruns
```

## Repositori Terkait

- **Eksperimen & Otomatisasi Preprocessing**: [arunikadev/Eksperimen_SML_Akhmad-Hidayat](https://github.com/arunikadev/Eksperimen_SML_Akhmad-Hidayat)
