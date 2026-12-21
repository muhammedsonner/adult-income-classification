import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OrdinalEncoder,
    StandardScaler,
    TargetEncoder,
)

from src.config import (
    BINARY_COLS,
    NORMAL_NUM_COLS,
    RANDOM_STATE,
    SKEWED_NUM_COLS,
    TARGET_ENC_COLS,
)


def build_preprocessor() -> ColumnTransformer:
    skewed_pipeline = Pipeline([
        ("log", FunctionTransformer(np.log1p, validate=False)),
        ("scaler", StandardScaler()),
    ])

    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("target_enc", TargetEncoder(target_type="binary", random_state=RANDOM_STATE)),
        ("scaler", StandardScaler()),
    ])

    return ColumnTransformer([
        ("num", StandardScaler(), NORMAL_NUM_COLS),
        ("skewed", skewed_pipeline, SKEWED_NUM_COLS),
        ("bin", OrdinalEncoder(), BINARY_COLS),
        ("cat", cat_pipeline, TARGET_ENC_COLS),
    ])
