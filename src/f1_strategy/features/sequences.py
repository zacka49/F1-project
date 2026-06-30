"""Framework-neutral fixed-length sequence bundles."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from f1_strategy.features.builder import MODEL_FEATURE_COLUMNS

SEQUENCE_FEATURES = tuple(MODEL_FEATURE_COLUMNS)


@dataclass(frozen=True)
class SequenceSample:
    race_id: str
    driver: str
    decision_lap: int
    sequence: np.ndarray
    mask: np.ndarray
    lap_numbers: np.ndarray
    pace_target: float
    pit_target: float


@dataclass(frozen=True)
class SequenceBundle:
    samples: tuple[SequenceSample, ...]

    def sample_for(self, race_id: str, driver: str, decision_lap: int) -> SequenceSample:
        for sample in self.samples:
            if (sample.race_id, sample.driver, sample.decision_lap) == (
                race_id,
                driver,
                decision_lap,
            ):
                return sample
        raise KeyError(f"sample not found: {race_id}/{driver}/{decision_lap}")


def build_sequences(featured: pd.DataFrame, sequence_length: int = 8) -> SequenceBundle:
    """Build left-padded sequences ending at each decision lap."""

    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive")
    samples: list[SequenceSample] = []
    width = len(SEQUENCE_FEATURES)
    for (race_id, driver), group in featured.groupby(["race_id", "driver"], sort=False):
        group = group.sort_values("lap_number").reset_index(drop=True)
        values = group.loc[:, SEQUENCE_FEATURES].to_numpy(dtype=np.float32)
        laps = group["lap_number"].to_numpy(dtype=np.int32)
        for index, (_, row) in enumerate(group.iterrows()):
            start = max(0, index - sequence_length + 1)
            observed = values[start : index + 1]
            observed_laps = laps[start : index + 1]
            pad = sequence_length - len(observed)
            sequence = np.vstack([np.zeros((pad, width), dtype=np.float32), observed])
            lap_numbers = np.concatenate([np.zeros(pad, dtype=np.int32), observed_laps])
            mask = np.concatenate([np.zeros(pad, dtype=bool), np.ones(len(observed), dtype=bool)])
            samples.append(
                SequenceSample(
                    race_id=str(race_id),
                    driver=str(driver),
                    decision_lap=int(row["lap_number"]),
                    sequence=sequence,
                    mask=mask,
                    lap_numbers=lap_numbers,
                    pace_target=float(row["next_lap_pace_delta_seconds"]),
                    pit_target=float(row["pit_within_3_laps"]),
                )
            )
    return SequenceBundle(tuple(samples))
