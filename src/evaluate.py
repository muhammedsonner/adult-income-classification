from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from src.config import METRICS_PATH


def evaluate_models(
    trained_pipelines: dict[str, Pipeline],
    X_test,
    y_test,
) -> pd.DataFrame:
    results = []
    for name, pipe in trained_pipelines.items():
        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]
        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision (>50K)": precision_score(y_test, y_pred),
            "Recall (>50K)": recall_score(y_test, y_pred),
            "F1 (>50K)": f1_score(y_test, y_pred),
            "ROC-AUC": roc_auc_score(y_test, y_proba),
        })

    return (
        pd.DataFrame(results)
        .sort_values("ROC-AUC", ascending=False)
        .round(4)
        .reset_index(drop=True)
    )


def select_best_model_name(results_df: pd.DataFrame) -> str:
    return str(results_df.iloc[0]["Model"])


def save_metrics(results_df: pd.DataFrame, path: Path = METRICS_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(path, index=False)
    return path
