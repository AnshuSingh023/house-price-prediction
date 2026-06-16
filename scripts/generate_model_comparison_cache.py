from pathlib import Path

import pandas as pd

from backend.config import MODEL_COMPARISON_CACHE
from backend.data import load_raw_train_data
from backend.model_comparison import build_model_comparison_cv, summarize_model_comparison
from backend.model_cache import save_model_comparison_results


def main() -> None:
    raw_df = load_raw_train_data()
    cv_results = build_model_comparison_cv(raw_df)
    summary = summarize_model_comparison(cv_results)
    save_model_comparison_results(cv_results, summary)
    print(f"Saved model comparison cache to {MODEL_COMPARISON_CACHE}")


if __name__ == "__main__":
    main()
