# F1 Race Strategy Intelligence — Design Specification

## Purpose

F1 Race Strategy Intelligence is a portfolio-grade machine-learning product for analysing historical Formula 1 races. It forecasts short-horizon race pace, estimates imminent pit-stop probability, and compares simple pit-window scenarios through a customer-facing web application.

The project demonstrates practical experience with Keras, native PyTorch, and native TensorFlow without pretending that the three libraries are interchangeable checkboxes. Each framework owns a distinct model family, while all models use the same versioned feature data, chronological splits, and evaluation contracts.

The product is decision support for historical analysis. It does not claim to reproduce a Formula 1 team's private simulations, predict safety cars, or identify an objectively optimal live strategy.

## Intended User

The primary user is a motorsport analyst or technically curious fan reviewing a completed race. The secondary user is a hiring reviewer assessing end-to-end data-science and machine-learning engineering skills.

The user can select a race, driver, and decision lap; inspect the stint and race context; compare `pit now` with alternative stop laps; and view model forecasts, uncertainty, assumptions, and explanations.

## Product Scope

### Core capabilities

1. Download and cache historical race-session data through FastF1.
2. Convert lap, stint, weather, timing, and race-control records into a versioned lap-level feature table.
3. Build leakage-safe rolling sequences for model training and inference.
4. Train and evaluate three model families:
   - a Keras Functional API LSTM baseline;
   - a native PyTorch multi-task temporal Transformer;
   - a native TensorFlow temporal convolutional network using `tf.data` and a custom training loop.
5. Predict next-lap pace delta and the probability of a pit stop within the next three racing laps.
6. Roll the pace model forward over a short horizon and compare explicit pit-window scenarios.
7. Serve inference through FastAPI and provide a Streamlit customer interface.
8. Package a small deterministic demo dataset and demo predictions so the application remains usable without downloading seasons or training large models.

### Deliberate exclusions

- Live-race recommendations or automated betting/trading functionality.
- Claims of globally optimal race strategy.
- Safety-car prediction.
- Full car-physics simulation.
- Raw high-frequency telemetry modelling in the first release.
- Cloud-provider-specific paid infrastructure.

These exclusions keep the first version credible, reproducible, and runnable on CPU hardware.

## Data Design

### Source

FastF1 is the primary source. It exposes session results, lap timing, tyre and stint information, weather, track status, and related race data. Downloaded responses are cached locally and never committed.

An adapter boundary will allow OpenF1 enrichment later, but OpenF1 is not required for the first release.

### Unit of observation

The canonical observation is one completed lap for one driver in one race. Each row contains identifiers, only information available by the end of that lap, targets derived strictly from later laps, and data-quality flags.

### Features

- Race: season, round, circuit, total laps, lap number, lap fraction.
- Driver context: driver code, team, current position, grid position.
- Stint: compound, tyre age, stint number, fresh-tyre indicator.
- Pace: current and lagged lap-time deltas, rolling median pace, rolling variability.
- Traffic: gap to driver ahead and behind when available.
- Environment: air temperature, track temperature, humidity, rainfall, wind speed.
- Race state: green/safety-car/virtual-safety-car/red-flag-related track status.
- Quality: pit in-lap, pit out-lap, deleted/invalid lap, missing-weather indicators.

Categorical identities are encoded through a training-only vocabulary with an unknown token. Continuous transformations are fitted only on the training partition.

### Targets

`next_lap_pace_delta_seconds` is the next valid racing lap time relative to an event-specific reference pace. Event-relative pace is used instead of raw lap time so circuits are not compared as though they have the same length.

`pit_within_3_laps` is one when the driver begins a pit event within the next three completed racing laps. It describes observed historical behaviour, not the objectively correct action.

### Filtering and flags

Pit in-laps, pit out-laps, red-flag intervals, deleted laps, and clearly invalid lap times are excluded from the pace target. Safety-car and wet-running state remain explicit inputs and evaluation slices. Rows with insufficient history are excluded from sequence models but retained in processed audit output.

### Splits

Splits are chronological and grouped by race, never random by lap. The default research split uses post-2022 regulation-era races:

- training: 2022–2023;
- validation: 2024;
- test: 2025.

A configurable rolling split is supported. The test set remains untouched until final evaluation. The demo fixture uses synthetic-but-realistic rows and a separate `demo` data-source label.

## Modelling Design

### Shared contract

Every framework consumes the same sequence tensor, context tensor, masks, targets, and split manifest. Every model returns:

- pace mean;
- pace uncertainty estimate;
- pit probability.

Shared metrics are MAE and RMSE for pace; log loss, Brier score, ROC AUC, PR AUC, and calibration error for pit probability. Metrics are also sliced by compound, wet/dry state, circuit, and tyre-age band where sample size permits.

### Keras LSTM baseline

The Keras model is the rapid, readable baseline. It uses the Functional API, masking, an LSTM sequence encoder, context features, and two output heads. It demonstrates callbacks, early stopping, checkpointing, and conventional `fit`/`evaluate` workflows.

### PyTorch temporal Transformer

The PyTorch model is the primary research model. It uses a custom `Dataset` and `DataLoader`, feature projection, positional encoding, a Transformer encoder, padding masks, multi-task loss, gradient clipping, checkpointing, and an explicit training loop.

### TensorFlow temporal convolutional network

The TensorFlow model uses dilated causal convolutions over the lap sequence, a `tf.data` pipeline, `GradientTape`, compiled train/evaluation steps, checkpoint restoration, and SavedModel export. It demonstrates lower-level TensorFlow independently of the Keras baseline.

### Comparison policy

The application will not imply that framework choice alone explains model quality because the model families differ. It will compare practical dimensions—predictive metrics, calibration, training time, artifact size, inference latency, and implementation complexity—and state this limitation explicitly.

## Scenario Engine

The scenario engine is deterministic and separate from model internals. Starting from a selected historical state, it rolls pace forecasts forward for a small horizon under candidate stop laps.

Inputs include candidate pit lap, next compound, assumed pit-lane time loss, uncertainty preference, and forecast horizon. A pit scenario adds the explicit pit loss, resets tyre age, applies a configurable cold-tyre penalty, and then uses model pace forecasts. `Stay out` retains compound and increments tyre age.

The engine ranks scenarios by expected cumulative time and shows uncertainty bands. It labels results as model-based estimates subject to simplifying assumptions. It does not use future race outcomes as features.

## Application Architecture

### Packages

- `f1_strategy.data`: FastF1 ingestion, cache management, schemas, processing, and demo data.
- `f1_strategy.features`: leakage-safe features, sequences, vocabularies, scaling, and split manifests.
- `f1_strategy.models`: shared contracts plus isolated Keras, PyTorch, and TensorFlow implementations.
- `f1_strategy.evaluation`: metrics, calibration, slices, comparison reports, and artifact metadata.
- `f1_strategy.scenarios`: pit-window simulation and assumptions.
- `f1_strategy.api`: FastAPI routes, request/response schemas, model registry, and health checks.
- `f1_strategy.app`: Streamlit pages and presentation helpers.

### Data flow

1. Ingestion writes immutable raw cache files.
2. Processing validates and writes a canonical Parquet feature table plus a quality report.
3. Feature building writes versioned arrays, vocabularies, scalers, and a split manifest.
4. Trainers load the shared bundle and write framework-specific artifacts and metrics.
5. Evaluation writes a unified comparison report.
6. FastAPI loads registered artifacts behind a common predictor interface.
7. Streamlit calls the API and renders historical context, forecasts, scenarios, and model evidence.

The demo mode bypasses heavy training and external data access by loading packaged deterministic artifacts through the same service contracts.

## Customer Experience

The Streamlit app contains four pages:

1. **Race Strategy Explorer** — select race, driver, lap, model, candidate pit laps, next compound, and pit-loss assumptions; view forecast and scenario ranking.
2. **Stint & Pace Analysis** — inspect actual historical stints, lap-time evolution, weather, track status, and model overlays.
3. **Model Comparison** — compare framework metrics, calibration, latency, artifact size, and limitations.
4. **Data & Method** — show data lineage, split policy, feature definitions, target definitions, exclusions, and responsible-use notes.

The default landing state is a packaged example that produces a useful result immediately. Missing optional models are shown as unavailable with a precise setup or training instruction instead of causing the app to fail.

## API Contract

Initial routes:

- `GET /health`
- `GET /models`
- `GET /races`
- `GET /races/{race_id}/drivers`
- `GET /races/{race_id}/drivers/{driver}/laps`
- `POST /predict`
- `POST /scenarios/compare`

Pydantic schemas validate finite numeric values, supported compounds, decision-lap bounds, model availability, and horizon limits. Responses include model name/version, data version, prediction interval, assumptions, and warnings.

## Error Handling

- Network and FastF1 failures use bounded retries and preserve previously cached data.
- Unsupported or unavailable sessions are logged and skipped with a structured reason.
- Schema violations fail processing before training.
- Missing optional ML frameworks produce actionable messages.
- Missing model artifacts never silently substitute a different model.
- API errors use structured error responses.
- Scenario inputs are bounded to credible ranges.
- The UI distinguishes data absence, model absence, invalid input, and backend unavailability.

## Testing Strategy

### Unit tests

- schema and cache-key behaviour;
- feature calculations and target alignment;
- no-future-information assertions;
- chronological split isolation;
- sequence padding and masking;
- scenario arithmetic and validation;
- metric and calibration calculations;
- API schema validation.

### Framework smoke tests

Each model trains for one or two tiny batches on deterministic demo tensors, produces finite outputs with the shared shape contract, saves an artifact, and reloads it for inference.

### Integration tests

- demo data to processed table;
- processed table to shared feature bundle;
- feature bundle to at least one quick model artifact;
- API prediction and scenario routes;
- Streamlit import/startup smoke check.

### Quality gates

- formatting and linting with Ruff;
- type checking of the framework-neutral core with mypy;
- pytest test suite;
- leakage audit;
- deterministic demo pipeline;
- Docker build smoke test where Docker is available.

## Reproducibility and Governance

The repository records Python and dependency constraints, random seeds, data-source metadata, split manifests, feature-schema hashes, training configuration, metric reports, and model cards. Generated data and model weights are ignored by Git, while compact demo fixtures and expected demo results are version controlled.

All public-facing material credits FastF1 and explains that Formula 1 marks and data rights belong to their respective owners. The project is for education, research, and portfolio demonstration.

## Deployment

Local development uses a Python 3.12 virtual environment. Docker Compose runs the FastAPI service and Streamlit application as separate processes. CPU execution is the supported baseline because the available AMD GPU is not assumed to have TensorFlow or PyTorch acceleration on Windows.

A public deployment can use precomputed demo artifacts to keep memory, startup time, and data-source traffic bounded. Full-season data preparation and training remain offline research jobs.

## Success Criteria

The first release is complete when:

1. A new user can clone the repository, install the base environment, and run the demo application using documented commands.
2. The demo web application presents at least one complete race-state scenario and model comparison without external downloads.
3. Real FastF1 races can be fetched and converted into the canonical feature schema.
4. Keras, PyTorch, and TensorFlow models each satisfy the shared output contract and pass smoke training/reload tests.
5. Evaluation uses chronological race-level splits and reports pace, calibration, latency, and uncertainty evidence.
6. The API and scenario engine return validated, versioned, explainable responses.
7. Automated tests cover leakage-sensitive logic, scenario calculations, API routes, and model contracts.
8. The README clearly communicates the customer problem, architecture, results, limitations, and framework-specific skills demonstrated.

## Delivery Order

1. Repository foundation and deterministic domain core.
2. Demo data, feature engineering, split and leakage tests.
3. Scenario engine and evaluation contracts.
4. API and immediately runnable demo web app.
5. FastF1 real-data adapter.
6. Keras baseline.
7. PyTorch Transformer.
8. TensorFlow temporal CNN and export.
9. Unified comparison, Docker packaging, documentation, and final verification.
