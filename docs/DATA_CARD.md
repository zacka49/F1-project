# Data Card

## Data sources

The project supports two sources:

1. `teaching_demo`: four deterministic fictional 42-lap races with four drivers each (672 total driver-lap rows). It has low-noise tyre degradation and visible pit windows so learners can compare Keras, PyTorch, and TensorFlow workflows without external data or credentials.
2. `fastf1`: public historical race timing data loaded through the FastF1 Python package. The pipeline has been exercised on Bahrain 2024, producing 1,127 canonical driver-lap rows.

Raw FastF1 responses, derived Parquet tables, and large training artifacts are ignored by Git. The repository stores only compact demo data and provenance metadata.

## Canonical observation

One row represents one completed lap by one driver in one race. The compound key is `(race_id, driver, lap_number)`.

Fields cover:

- event identity, season, round, circuit, and total laps;
- driver, team, grid position, and race position;
- lap, stint, compound, tyre age, and lap time;
- gaps when available;
- air/track temperature, humidity, and rainfall;
- track status, pit-in/out state, validity, and source.

## Targets

`next_lap_pace_delta_seconds` is the following lap's time relative to an expanding event/driver reference. The reference is based on information available by the decision lap.

`pit_within_3_laps` records whether an observed pit event begins in the following three laps. It represents historical behaviour, not the objectively optimal action.

## Leakage controls

- Rolling pace statistics call `shift(1)` before `rolling(...)`.
- Sequences end at the decision lap and contain no later rows.
- Complete races are allocated to chronological partitions.
- Numeric transforms and categorical vocabularies are intended to be fitted on training races only.
- Tests mutate future lap times and assert that current features do not change.

## Quality handling

Canonical validation rejects missing columns, duplicate driver-laps, invalid lap numbers, negative tyre age, missing identifiers, and non-finite required numerics. Processing records invalid laps and pit in/out counts in a quality report.

Pit in/out laps and clearly invalid laps are excluded from pace-target interpretation. Track status is retained so non-green conditions are visible rather than silently blended into normal tyre degradation.

## Known limitations

- Public timing data lacks private team telemetry, exact fuel mass, car condition, tyre surface/core temperature, and strategic intent.
- Gap features are not fully populated in the first FastF1 adapter.
- Weather is currently represented at a simplified session level in the canonical adapter.
- The committed teaching dataset is useful for visualising library workflows, not sporting conclusions.
- Users must respect FastF1 and underlying data terms when publishing or deploying analyses.
