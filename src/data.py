from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import DATA_PATH, POSITIVE_CLASS, RANDOM_STATE, TARGET_COL, TEST_SIZE


def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path, index_col=0)


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    X = df.drop(columns=TARGET_COL)
    y = (df[TARGET_COL] == POSITIVE_CLASS).astype(int)
    return X, y


def split_train_test(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
):
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
