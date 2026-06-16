from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

RAW_TRAIN_PATH = RAW_DIR / "train.csv"
RAW_TEST_PATH = RAW_DIR / "test.csv"
PROCESSED_TRAIN_PATH = PROCESSED_DIR / "train_processed.csv"
PROCESSED_TEST_PATH = PROCESSED_DIR / "test_processed.csv"

PRIMARY_MODEL_PATH = MODELS_DIR / "gui_xgb_upgrade_model.pkl"
LEGACY_GUI_MODEL_PATH = MODELS_DIR / "gui_xgb_model.pkl"
XGB_MODEL_PATH = MODELS_DIR / "xgb_model.pkl"
MODEL_COMPARISON_CACHE = MODELS_DIR / "model_comparison_cache.pkl"

PREDICTION_FEATURES = [
    "Neighborhood",
    "OverallQual",
    "GarageCars",
    "TotalSF",
    "TotalBath",
    "HouseAge",
    "PoolArea",
]

PRICE_BUCKETS = (
    (160000, "Cheap"),
    (260000, "Medium"),
    (400000, "Expensive"),
)

XGB_MODEL_PARAMS = {
    "objective": "reg:squarederror",
    "colsample_bytree": 0.8,
    "learning_rate": 0.05,
    "max_depth": 4,
    "n_estimators": 500,
    "random_state": 42,
    "subsample": 0.8,
}

