"""Feature engineering for OpenFPL-style models."""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable

import pandas as pd

ROLLING_WINDOWS = [1, 3, 5, 10, 38]


def normalize_text(value: str | None) -> str:
    """Normalize names for joins (lowercase, alnum only)."""
    if value is None:
        return ""
    value = unicodedata.normalize("NFKD", value)
    value = "".join(ch for ch in value if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def normalize_text_light(value: str | None) -> str:
    """Light normalization for fuzzy matching (lowercase, strip diacritics, keep spaces)."""
    if value is None:
        return ""
    value = unicodedata.normalize("NFKD", value)
    value = "".join(ch for ch in value if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", value.lower()).strip()


def availability_bucket(value: float) -> float:
    """Map chance_of_playing to the closest FPL availability bucket."""
    buckets = [0.0, 0.25, 0.5, 0.75, 1.0]
    return min(buckets, key=lambda b: abs(b - value))


def add_availability_bucket(df: pd.DataFrame, col: str = "chance_of_playing") -> pd.Series:
    if col not in df.columns:
        return pd.Series([1.0] * len(df), index=df.index)
    return df[col].fillna(1.0).astype(float).map(availability_bucket)


def compute_rolling_means(
    df: pd.DataFrame,
    group_cols: list[str],
    value_cols: Iterable[str],
    windows: Iterable[int] = ROLLING_WINDOWS,
    prefix: str = "",
    min_periods: int = 1,
) -> pd.DataFrame:
    """Compute rolling mean features for value_cols within each group.

    Features are computed using prior matches only (shifted by 1).
    """
    result = df.copy()
    value_cols = [c for c in value_cols if c in result.columns]
    if not value_cols:
        return result

    result = result.sort_values(group_cols + ["date"])
    grouped = result.groupby(group_cols, sort=False)

    feature_blocks = []
    for window in windows:
        rolled = (
            grouped[value_cols]
            .shift(1)
            .rolling(window=window, min_periods=min_periods)
            .mean()
        )
        # Drop group_cols from index if present (pandas version dependent)
        if isinstance(rolled.index, pd.MultiIndex):
            rolled = rolled.reset_index(level=group_cols, drop=True)
        block = pd.DataFrame(
            {
                f"{prefix}{col}_mean_{window}": rolled[col].to_numpy()
                for col in value_cols
            },
            index=result.index,
        )
        feature_blocks.append(block)

    if feature_blocks:
        result = pd.concat([result, *feature_blocks], axis=1)

    return result
