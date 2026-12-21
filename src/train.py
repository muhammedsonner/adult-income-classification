from pathlib import Path

import joblib
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from src.config import BEST_MODEL_PATH, RANDOM_STATE


def build_models(random_state: int = RANDOM_STATE) -> dict:
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            random_state=random_state,
            n_jobs=-1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            random_state=random_state,
        ),
        "MLP (Neural Net)": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            max_iter=300,
            early_stopping=True,
            random_state=random_state,
        ),
    }


def train_models(
    models: dict,
    preprocessor: ColumnTransformer,
    X_train,
    y_train,
) -> dict[str, Pipeline]:
    trained_pipelines = {}
    for name, clf in models.items():
        pipe = Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("classifier", clf),
        ])
        pipe.fit(X_train, y_train)
        trained_pipelines[name] = pipe
    return trained_pipelines


def save_model(pipeline: Pipeline, path: Path = BEST_MODEL_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    return path
