"""MLflow Project training entrypoint for CI automated retraining (Kriteria 3)."""

import argparse
import json
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
from mlflow.models.signature import infer_signature
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.utils import estimator_html_repr


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Telco Churn classifier via MLflow Project.")
    parser.add_argument("--n_estimators", type=int, default=150)
    parser.add_argument("--max_depth", type=int, default=10)
    parser.add_argument("--min_samples_split", type=int, default=5)
    parser.add_argument("--dataset_dir", type=str, default="telco_churn_preprocessing")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_dir = Path(__file__).resolve().parent
    data_dir = project_dir / args.dataset_dir

    train_df = pd.read_csv(data_dir / "train_data.csv")
    test_df = pd.read_csv(data_dir / "test_data.csv")

    X_train = train_df.drop(columns=["Churn"])
    y_train = train_df["Churn"]
    X_test = test_df.drop(columns=["Churn"])
    y_test = test_df["Churn"]

    with mlflow.start_run() as run:
        model = RandomForestClassifier(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            min_samples_split=args.min_samples_split,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)

        y_train_pred = model.predict(X_train)
        y_train_proba = model.predict_proba(X_train)[:, 1]
        y_test_pred = model.predict(X_test)
        y_test_proba = model.predict_proba(X_test)[:, 1]

        metrics = {
            "training_accuracy_score": float(accuracy_score(y_train, y_train_pred)),
            "training_f1_score": float(f1_score(y_train, y_train_pred, zero_division=0)),
            "training_precision_score": float(precision_score(y_train, y_train_pred, zero_division=0)),
            "training_recall_score": float(recall_score(y_train, y_train_pred, zero_division=0)),
            "training_roc_auc": float(roc_auc_score(y_train, y_train_proba)),
            "training_log_loss": float(log_loss(y_train, y_train_proba)),
            "test_accuracy": float(accuracy_score(y_test, y_test_pred)),
            "test_f1_score": float(f1_score(y_test, y_test_pred, zero_division=0)),
            "test_precision": float(precision_score(y_test, y_test_pred, zero_division=0)),
            "test_recall": float(recall_score(y_test, y_test_pred, zero_division=0)),
            "test_roc_auc": float(roc_auc_score(y_test, y_test_proba)),
            "test_log_loss": float(log_loss(y_test, y_test_proba)),
        }

        mlflow.log_params(
            {
                "n_estimators": args.n_estimators,
                "max_depth": args.max_depth,
                "min_samples_split": args.min_samples_split,
                "class_weight": "balanced",
                "random_state": 42,
            }
        )
        mlflow.log_metrics(metrics)

        signature = infer_signature(X_train, y_train_pred)
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            input_example=X_train.iloc[:5],
            signature=signature,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)

            est_path = tmp_path / "estimator.html"
            est_path.write_text(estimator_html_repr(model), encoding="utf-8")
            mlflow.log_artifact(str(est_path))

            info_path = tmp_path / "metric_info.json"
            info_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            mlflow.log_artifact(str(info_path))

            cm = confusion_matrix(y_train, y_train_pred)
            fig, ax = plt.subplots(figsize=(6, 5))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
            ax.set_title("Training Confusion Matrix (CI Run)")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            plt.tight_layout()
            cm_path = tmp_path / "training_confusion_matrix.png"
            fig.savefig(cm_path, dpi=150)
            plt.close(fig)
            mlflow.log_artifact(str(cm_path))

        print(f"CI MLflow Run ID: {run.info.run_id}")
        print(f"Test Accuracy   : {metrics['test_accuracy']:.4f}")
        print(f"Test F1 Score   : {metrics['test_f1_score']:.4f}")
        print(f"Test ROC AUC    : {metrics['test_roc_auc']:.4f}")


if __name__ == "__main__":
    main()
