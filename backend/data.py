from __future__ import annotations

import pandas as pd

from backend.config import PROCESSED_TRAIN_PATH, RAW_TRAIN_PATH


def load_raw_train_data() -> pd.DataFrame:
    return pd.read_csv(RAW_TRAIN_PATH)


def load_processed_train_data() -> pd.DataFrame:
    return pd.read_csv(PROCESSED_TRAIN_PATH)

