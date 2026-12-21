from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "raw" / "adult_income_dataset.csv"
MODELS_DIR = BASE_DIR / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
REPORTS_DIR = BASE_DIR / "reports"
METRICS_PATH = REPORTS_DIR / "model_comparison.csv"

TARGET_COL = "class"
POSITIVE_CLASS = ">50K"

TEST_SIZE = 0.2
RANDOM_STATE = 1903

NORMAL_NUM_COLS = ["age", "education-num", "hours-per-week"]
SKEWED_NUM_COLS = ["capital-gain", "capital-loss"]
BINARY_COLS = ["sex"]
TARGET_ENC_COLS = [
    "workclass",
    "occupation",
    "relationship",
    "marital-status",
    "race",
    "native-country",
]
