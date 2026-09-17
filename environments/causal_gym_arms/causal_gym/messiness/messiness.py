"""Deterministic, analyst-style imperfections for sampled data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MessinessConfig:
    missingness: str = "none"
    missing_rate: float = 0.0
    outlier_rate: float = 0.0
    dup_rate: float = 0.0
    unit_error_cols: int = 0
    int_cast_cols: int = 0

    def __post_init__(self) -> None:
        if self.missingness not in {"none", "mcar", "mar", "mnar"}:
            raise ValueError("missingness must be 'none', 'mcar', 'mar', or 'mnar'")
        for name in ("missing_rate", "outlier_rate", "dup_rate"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        if self.unit_error_cols < 0 or self.int_cast_cols < 0:
            raise ValueError("column counts must be non-negative")


def _weighted_mask(
    values: pd.Series, count: int, rng: np.random.Generator
) -> np.ndarray:
    """Draw an exact-size mask whose odds increase with ``values``."""

    mask = np.zeros(len(values), dtype=bool)
    if count == 0:
        return mask
    ranks = values.rank(pct=True, method="average").fillna(0.5).to_numpy()
    weights = np.exp(4.0 * ranks)
    mask[
        rng.choice(len(values), size=count, replace=False, p=weights / weights.sum())
    ] = True
    return mask


def apply_messiness(
    df: pd.DataFrame,
    config: MessinessConfig,
    seed: int,
    protect: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Return a corrupted copy of ``df``, reproducibly for ``seed``."""

    unknown = set(protect) - set(df.columns)
    if unknown:
        raise KeyError(f"protected columns not found: {sorted(unknown)}")

    result = df.copy(deep=True)
    rng = np.random.default_rng(seed)
    candidates = [
        column
        for column in result.columns
        if column not in protect and pd.api.types.is_numeric_dtype(result[column])
    ]
    continuous = [
        column for column in candidates if result[column].nunique(dropna=True) > 2
    ]
    if config.unit_error_cols > len(candidates) or config.int_cast_cols > len(
        continuous
    ):
        raise ValueError("requested column count exceeds eligible numeric columns")

    if config.outlier_rate and candidates and len(result):
        cells = len(result) * len(candidates)
        chosen = rng.choice(
            cells, size=round(cells * config.outlier_rate), replace=False
        )
        multipliers = rng.choice((10, 100), size=len(chosen))
        for flat, multiplier in zip(chosen, multipliers):
            row, column = divmod(int(flat), len(candidates))
            result.iat[row, result.columns.get_loc(candidates[column])] *= multiplier

    if config.unit_error_cols and len(result):
        for column in rng.choice(
            candidates, size=config.unit_error_cols, replace=False
        ):
            length = int(rng.integers(1, len(result) + 1))
            start = int(rng.integers(0, len(result) - length + 1))
            result.iloc[start : start + length, result.columns.get_loc(column)] *= 1000

    if config.int_cast_cols:
        columns = rng.choice(continuous, size=config.int_cast_cols, replace=False)
        for column in columns:
            result[column] = result[column].round().astype(int)

    if (
        config.missingness != "none"
        and config.missing_rate
        and candidates
        and len(result)
    ):
        count = round(len(result) * config.missing_rate)
        if config.missingness == "mcar":
            cells = len(result) * len(candidates)
            mask = np.zeros(cells, dtype=bool)
            mask[
                rng.choice(
                    cells, size=round(cells * config.missing_rate), replace=False
                )
            ] = True
            for index, column in enumerate(candidates):
                result.loc[mask[index :: len(candidates)], column] = np.nan
        else:
            source = result.copy(deep=True)
            for index, column in enumerate(candidates):
                driver = (
                    column
                    if config.missingness == "mnar"
                    else candidates[(index + 1) % len(candidates)]
                )
                result.loc[_weighted_mask(source[driver], count, rng), column] = np.nan

    if config.dup_rate and len(result):
        count = round(len(result) * config.dup_rate)
        sampled = result.iloc[rng.integers(0, len(result), size=count)]
        result = pd.concat((result, sampled), ignore_index=True)

    return result
