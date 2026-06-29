"""Training-only numeric scaling and categorical vocabularies."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class FeaturePreprocessor:
    numeric_columns: tuple[str, ...]
    categorical_columns: tuple[str, ...]
    numeric_means: dict[str, float]
    numeric_scales: dict[str, float]
    vocabularies: dict[str, dict[str, int]]

    @classmethod
    def fit(
        cls,
        frame: pd.DataFrame,
        *,
        numeric_columns: tuple[str, ...],
        categorical_columns: tuple[str, ...],
    ) -> "FeaturePreprocessor":
        means = {column: float(frame[column].mean()) for column in numeric_columns}
        scales = {
            column: float(frame[column].std(ddof=0)) or 1.0 for column in numeric_columns
        }
        vocabularies = {
            column: {
                value: index
                for index, value in enumerate(
                    sorted(frame[column].dropna().astype(str).unique()), start=1
                )
            }
            for column in categorical_columns
        }
        return cls(numeric_columns, categorical_columns, means, scales, vocabularies)

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        transformed = frame.copy()
        for column in self.numeric_columns:
            transformed[f"{column}_scaled"] = (
                transformed[column].astype(float) - self.numeric_means[column]
            ) / self.numeric_scales[column]
        for column in self.categorical_columns:
            transformed[f"{column}_code"] = (
                transformed[column].astype(str).map(self.vocabularies[column]).fillna(0).astype(int)
            )
        return transformed

