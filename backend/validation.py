from __future__ import annotations

from typing import Iterable


class MissingColumnsError(ValueError):
    """Raised when required columns are absent from a dataframe."""


def ensure_required_columns(columns: Iterable[str], required: Iterable[str]) -> None:
    missing = sorted(set(required) - set(columns))
    if missing:
        raise MissingColumnsError(
            f"Missing required columns: {', '.join(missing)}"
        )

