from __future__ import annotations

import joblib
from pathlib import Path

from backend.config import MODEL_COMPARISON_CACHE, PRIMARY_MODEL_PATH


def load_saved_model_comparison_results() -> dict:
    if not MODEL_COMPARISON_CACHE.exists():
        raise FileNotFoundError(
            f"Model comparison cache not found at {MODEL_COMPARISON_CACHE}. "
            "Run the cache generation script to precompute metrics before starting the app."
        )

    saved = joblib.load(MODEL_COMPARISON_CACHE)
    if saved.get("model_path") != str(PRIMARY_MODEL_PATH):
        raise RuntimeError(
            "Cached model comparison metrics are stale: the cached model path does not match the active model path. "
            "Regenerate the cache with the current trained model."
        )

    current_mtime = Path(PRIMARY_MODEL_PATH).stat().st_mtime
    if saved.get("model_mtime") != current_mtime:
        raise RuntimeError(
            "Cached model comparison metrics are stale: the trained model artifact has changed. "
            "Regenerate the cache with the current trained model."
        )

    return saved


def save_model_comparison_results(cv_results: dict[str, any], comparison_summary: object) -> None:
    payload = {
        "model_path": str(PRIMARY_MODEL_PATH),
        "model_mtime": Path(PRIMARY_MODEL_PATH).stat().st_mtime,
        "cv_results": cv_results,
        "comparison_summary": comparison_summary,
    }
    MODEL_COMPARISON_CACHE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, MODEL_COMPARISON_CACHE)
