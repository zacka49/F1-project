"""Strong tabular baselines and chronological holdout evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from f1_strategy.evaluation.metrics import EvaluationReport, evaluate_predictions
from f1_strategy.features.builder import MODEL_FEATURE_COLUMNS
from f1_strategy.features.splits import SplitManifest


@dataclass(frozen=True)
class BaselineEvaluation:
    split: str
    race_count: int
    row_count: int
    model: EvaluationReport
    naive_pace_mae: float
    pit_event_rate: float
    promoted: bool
    promotion_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["model"] = asdict(self.model)
        return payload


class TabularStrategyBaseline:
    """Gradient-boosted baseline that fits only on designated training races."""

    model_name = "hist-gradient-boosting-baseline"
    model_version = "1.1.0"

    def __init__(self, *, random_state: int = 7) -> None:
        self.pace_model = HistGradientBoostingRegressor(
            max_iter=120, learning_rate=0.06, max_leaf_nodes=15, random_state=random_state
        )
        self.pit_model: HistGradientBoostingClassifier | DummyClassifier | None = None
        self._fitted = False

    def fit(self, featured: pd.DataFrame, race_ids: tuple[str, ...]) -> TabularStrategyBaseline:
        rows = _model_rows(featured, race_ids)
        if rows.empty:
            raise ValueError("training split has no finite target rows")
        x = rows.loc[:, MODEL_FEATURE_COLUMNS].to_numpy(dtype=float)
        pace_change = (
            rows["next_lap_pace_delta_seconds"] - rows["pace_delta_seconds"]
        ).to_numpy(dtype=float)
        self.pace_model.fit(x, pace_change)
        pit = rows["pit_within_3_laps"].to_numpy(dtype=int)
        if np.unique(pit).size < 2:
            pit_model: HistGradientBoostingClassifier | DummyClassifier = DummyClassifier(
                strategy="prior"
            )
        else:
            pit_model = HistGradientBoostingClassifier(
                max_iter=120, learning_rate=0.06, max_leaf_nodes=15, random_state=7
            )
        pit_model.fit(x, pit)
        self.pit_model = pit_model
        self._fitted = True
        return self

    def predict(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        if not self._fitted or self.pit_model is None:
            raise RuntimeError("baseline must be fitted before prediction")
        x = rows.loc[:, MODEL_FEATURE_COLUMNS].fillna(0.0).to_numpy(dtype=float)
        pace = rows["pace_delta_seconds"].to_numpy(dtype=float) + self.pace_model.predict(x)
        probabilities = self.pit_model.predict_proba(x)
        classes = list(self.pit_model.classes_)
        pit = probabilities[:, classes.index(1)] if 1 in classes else np.zeros(len(rows))
        return np.asarray(pace, dtype=float), np.asarray(pit, dtype=float)

    def evaluate(
        self, featured: pd.DataFrame, *, race_ids: tuple[str, ...], split: str
    ) -> BaselineEvaluation:
        rows = _model_rows(featured, race_ids)
        if rows.empty:
            raise ValueError(f"{split} split has no finite target rows")
        pace, pit = self.predict(rows)
        report = evaluate_predictions(
            pace_true=rows["next_lap_pace_delta_seconds"].to_numpy(dtype=float),
            pace_mean=pace,
            pit_true=rows["pit_within_3_laps"].to_numpy(dtype=float),
            pit_probability=pit,
        )
        naive_error = (
            rows["pace_delta_seconds"] - rows["next_lap_pace_delta_seconds"]
        ).abs()
        naive_mae = float(naive_error.mean())
        reasons: list[str] = []
        if report.pace_mae >= naive_mae:
            reasons.append("pace MAE does not beat the current-pace baseline")
        if report.pit_brier >= 0.25:
            reasons.append("pit Brier score is not below the uninformative 0.25 threshold")
        return BaselineEvaluation(
            split=split,
            race_count=int(rows["race_id"].nunique()),
            row_count=len(rows),
            model=report,
            naive_pace_mae=naive_mae,
            pit_event_rate=float(rows["pit_within_3_laps"].mean()),
            promoted=not reasons,
            promotion_reasons=tuple(reasons),
        )


def evaluate_chronological_baseline(
    featured: pd.DataFrame, manifest: SplitManifest
) -> dict[str, BaselineEvaluation]:
    model = TabularStrategyBaseline().fit(featured, manifest.train_races)
    return {
        "validation": model.evaluate(
            featured, race_ids=manifest.validation_races, split="validation"
        ),
        "test": model.evaluate(featured, race_ids=manifest.test_races, split="test"),
    }


def _model_rows(featured: pd.DataFrame, race_ids: tuple[str, ...]) -> pd.DataFrame:
    rows = featured.loc[featured["race_id"].isin(race_ids)].copy()
    rows = rows.loc[
        rows["next_lap_pace_delta_seconds"].notna()
        & rows["valid_lap"]
        & ~rows["pit_in"]
        & ~rows["pit_out"]
    ]
    rows.loc[:, MODEL_FEATURE_COLUMNS] = rows.loc[:, MODEL_FEATURE_COLUMNS].replace(
        [np.inf, -np.inf], np.nan
    ).fillna(0.0)
    return rows
