"""Hyperparameter-tuned model training with manual MLflow logging per trial."""

import itertools
import json
import os
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
from mlflow.models.signature import infer_signature
import numpy as np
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
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.utils import estimator_html_repr


def plot_confusion_matrix(y_true: pd.Series, y_pred: np.ndarray, out_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Churn (0)", "Churn (1)"],
        yticklabels=["No Churn (0)", "Churn (1)"],
        ax=ax,
    )
    ax.set_title("Training Confusion Matrix - RandomForest (Best Tuned)")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_roc_curve(y_true: pd.Series, y_proba: np.ndarray, out_path: Path) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc_val = roc_auc_score(y_true, y_proba)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="#2a9d8f", lw=2, label=f"ROC Curve (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], color="#6c757d", lw=1.2, linestyle="--", label="Random Classifier")
    ax.set_title("Test ROC Curve - RandomForest (Best Tuned)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_feature_importance(model: RandomForestClassifier, feature_names: list[str], out_path: Path) -> None:
    importances = (
        pd.Series(model.feature_importances_, index=feature_names)
        .sort_values(ascending=False)
        .head(15)
    )
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(
        x=importances.values,
        y=importances.index,
        hue=importances.index,
        palette="viridis",
        legend=False,
        ax=ax,
    )
    ax.set_title("Top 15 Feature Importances - RandomForest (Best Tuned)")
    ax.set_xlabel("Importance Score")
    ax.set_ylabel("Feature")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / "telco_churn_preprocessing"

    train_df = pd.read_csv(data_dir / "train_data.csv")
    test_df = pd.read_csv(data_dir / "test_data.csv")

    X_train = train_df.drop(columns=["Churn"])
    y_train = train_df["Churn"]
    X_test = test_df.drop(columns=["Churn"])
    y_test = test_df["Churn"]

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000/")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("Telco_Churn_Tuning")

    param_grid = {
        "n_estimators": [100, 150],
        "max_depth": [6, 10],
        "min_samples_split": [2, 5],
        "class_weight": [None, "balanced"],
    }

    combinations = list(
        itertools.product(
            param_grid["n_estimators"],
            param_grid["max_depth"],
            param_grid["min_samples_split"],
            param_grid["class_weight"],
        )
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    best_score = -1.0
    best_run_id = ""
    best_model: RandomForestClassifier | None = None
    best_params: dict[str, object] = {}
    best_metrics: dict[str, float] = {}
    best_train_pred: np.ndarray | None = None
    best_test_proba: np.ndarray | None = None

    print(f"Running hyperparameter tuning across {len(combinations)} configurations...")

    for n_est, depth, min_split, cw in combinations:
        cw_tag = "balanced" if cw == "balanced" else "none"
        run_name = f"rf_n{n_est}_d{depth}_s{min_split}_{cw_tag}"

        model = RandomForestClassifier(
            n_estimators=n_est,
            max_depth=depth,
            min_samples_split=min_split,
            class_weight=cw,
            random_state=42,
            n_jobs=-1,
        )
        cv_f1 = float(cross_val_score(model, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1).mean())
        model.fit(X_train, y_train)

        y_train_pred = model.predict(X_train)
        y_train_proba = model.predict_proba(X_train)[:, 1]
        y_test_pred = model.predict(X_test)
        y_test_proba = model.predict_proba(X_test)[:, 1]

        metrics = {
            # Standard autolog-equivalent training metrics
            "training_accuracy_score": float(accuracy_score(y_train, y_train_pred)),
            "training_f1_score": float(f1_score(y_train, y_train_pred, zero_division=0)),
            "training_precision_score": float(precision_score(y_train, y_train_pred, zero_division=0)),
            "training_recall_score": float(recall_score(y_train, y_train_pred, zero_division=0)),
            "training_roc_auc": float(roc_auc_score(y_train, y_train_proba)),
            "training_log_loss": float(log_loss(y_train, y_train_proba)),
            "training_score": float(model.score(X_train, y_train)),
            # Cross-validation & test metrics
            "cv_f1_score": cv_f1,
            "test_accuracy": float(accuracy_score(y_test, y_test_pred)),
            "test_f1_score": float(f1_score(y_test, y_test_pred, zero_division=0)),
            "test_precision": float(precision_score(y_test, y_test_pred, zero_division=0)),
            "test_recall": float(recall_score(y_test, y_test_pred, zero_division=0)),
            "test_roc_auc": float(roc_auc_score(y_test, y_test_proba)),
            "test_log_loss": float(log_loss(y_test, y_test_proba)),
        }

        with mlflow.start_run(run_name=run_name) as run:
            params_to_log = {k: str(v) for k, v in model.get_params().items()}
            params_to_log["cv_folds"] = "5"
            params_to_log["cv_scoring"] = "f1"
            mlflow.log_params(params_to_log)
            mlflow.log_metrics(metrics)

            signature = infer_signature(X_train, y_train_pred)
            mlflow.sklearn.log_model(
                sk_model=model,
                artifact_path="model",
                input_example=X_train.iloc[:5],
                signature=signature,
            )

            print(
                f"  [{run_name}] cv_f1={cv_f1:.4f} | test_f1={metrics['test_f1_score']:.4f} "
                f"| test_acc={metrics['test_accuracy']:.4f} | test_auc={metrics['test_roc_auc']:.4f}"
            )

            if cv_f1 > best_score:
                best_score = cv_f1
                best_run_id = run.info.run_id
                best_model = model
                best_params = {
                    "n_estimators": n_est,
                    "max_depth": depth,
                    "min_samples_split": min_split,
                    "class_weight": cw,
                }
                best_metrics = metrics
                best_train_pred = y_train_pred
                best_test_proba = y_test_proba

    assert best_model is not None and best_train_pred is not None and best_test_proba is not None

    # Attach full diagnostic artifacts to the best tuning run
    with mlflow.start_run(run_id=best_run_id):
        mlflow.set_tag("best_model", "true")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)

            estimator_html_path = tmp_path / "estimator.html"
            estimator_html_path.write_text(estimator_html_repr(best_model), encoding="utf-8")
            mlflow.log_artifact(str(estimator_html_path))

            metric_info_path = tmp_path / "metric_info.json"
            metric_info = {"best_params": best_params, "metrics": best_metrics}
            metric_info_path.write_text(json.dumps(metric_info, indent=2), encoding="utf-8")
            mlflow.log_artifact(str(metric_info_path))

            cm_path = tmp_path / "training_confusion_matrix.png"
            plot_confusion_matrix(y_train, best_train_pred, cm_path)
            mlflow.log_artifact(str(cm_path))

            roc_path = tmp_path / "roc_curve.png"
            plot_roc_curve(y_test, best_test_proba, roc_path)
            mlflow.log_artifact(str(roc_path))

            fi_path = tmp_path / "feature_importance.png"
            plot_feature_importance(best_model, list(X_train.columns), fi_path)
            mlflow.log_artifact(str(fi_path))

    print("\nBest Tuning Run Summary:")
    print(f"  Best Run ID   : {best_run_id}")
    print(f"  Best Params   : {best_params}")
    print(f"  Best CV F1    : {best_metrics['cv_f1_score']:.4f}")
    print(f"  Test Accuracy : {best_metrics['test_accuracy']:.4f}")
    print(f"  Test F1 Score : {best_metrics['test_f1_score']:.4f}")
    print(f"  Test ROC AUC  : {best_metrics['test_roc_auc']:.4f}")
    print(f"  Model URI     : runs:/{best_run_id}/model")


if __name__ == "__main__":
    main()
