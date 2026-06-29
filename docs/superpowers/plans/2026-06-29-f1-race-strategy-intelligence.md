# F1 Race Strategy Intelligence Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a CPU-first, customer-facing historical F1 strategy application that prepares FastF1 race data, trains Keras/PyTorch/TensorFlow sequence models under one evaluation contract, and compares short pit-window scenarios through FastAPI and Streamlit.

**Architecture:** A framework-neutral Python core owns schemas, feature engineering, evaluation, model contracts, and deterministic scenario arithmetic. Framework adapters are isolated behind a predictor protocol, FastAPI exposes validated inference routes, and Streamlit renders a four-page customer workflow. A packaged demo bundle keeps the product runnable before external data download or full model training.

**Tech Stack:** Python 3.12, pandas, NumPy, scikit-learn, PyArrow, Pydantic, FastF1, Keras 3, PyTorch, TensorFlow, FastAPI, Streamlit, Plotly, pytest, Ruff, mypy, Docker Compose.

---

## Repository Map

```text
F1 Race Strategy Intelligence/
├── .github/workflows/ci.yml             # core tests and static checks
├── configs/demo.yaml                    # deterministic demo configuration
├── configs/research.yaml                # real-data/training configuration
├── data/demo/                            # compact committed demo rows and metadata
├── docker/api.Dockerfile                 # API image
├── docker/app.Dockerfile                 # Streamlit image
├── docs/
│   ├── MODEL_CARDS.md                    # limitations and evidence per model
│   ├── DATA_CARD.md                      # source, fields, exclusions, licence notes
│   └── superpowers/{specs,plans}/        # approved design and this plan
├── scripts/
│   ├── fetch_fastf1.py                   # download/cache historical sessions
│   ├── prepare_data.py                   # canonical rows and feature bundles
│   ├── train_keras.py                    # Keras trainer entrypoint
│   ├── train_pytorch.py                  # PyTorch trainer entrypoint
│   ├── train_tensorflow.py               # TensorFlow trainer entrypoint
│   └── evaluate_models.py                # unified comparison report
├── src/f1_strategy/
│   ├── api/{main,dependencies,schemas}.py
│   ├── app/{main,client,charts,pages}.py
│   ├── data/{demo,fastf1_adapter,processing,schemas,storage}.py
│   ├── evaluation/{calibration,metrics,reporting}.py
│   ├── features/{builder,preprocessing,sequences,splits}.py
│   ├── models/{base,demo,registry,keras_model,pytorch_model,tensorflow_model}.py
│   ├── scenarios/{engine,schemas}.py
│   ├── config.py
│   └── constants.py
├── tests/                                 # mirrors package responsibilities
├── .gitignore
├── docker-compose.yml
├── Makefile
├── pyproject.toml
└── README.md
```

Generated raw data, processed data, feature arrays, checkpoints, and trained weights live under ignored `data/` and `artifacts/` paths. Only compact demo fixtures and demo metadata are committed.

## Delivery Principles

- Use test-driven development for domain logic, feature/target alignment, scenarios, APIs, and framework contracts.
- Use chronological race-level splits and assert that no race identifier crosses partitions.
- Keep external downloads out of unit tests; FastF1 is tested through injected fake sessions.
- Keep framework imports lazy so the base application runs without installing every heavyweight framework.
- Commit after every task that leaves the repository in a passing state.
- Run the deterministic demo pipeline frequently; it is the vertical-slice acceptance test.

---

### Task 1: Repository foundation and configuration

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `README.md`
- Create: `configs/demo.yaml`
- Create: `configs/research.yaml`
- Create: `src/f1_strategy/__init__.py`
- Create: `src/f1_strategy/config.py`
- Test: `tests/test_config.py`

- [ ] **Step 1: Write the failing configuration test**

```python
from pathlib import Path

from f1_strategy.config import ProjectConfig, load_config


def test_load_demo_config_resolves_paths_from_project_root(tmp_path: Path) -> None:
    config_file = tmp_path / "demo.yaml"
    config_file.write_text("mode: demo\nrandom_seed: 17\ndata_dir: data\nartifact_dir: artifacts\n")
    config = load_config(config_file, project_root=tmp_path)
    assert config == ProjectConfig(
        mode="demo",
        random_seed=17,
        data_dir=tmp_path / "data",
        artifact_dir=tmp_path / "artifacts",
        sequence_length=8,
        forecast_horizon=3,
    )
```

- [ ] **Step 2: Run the test and confirm the import fails**

Run: `py -3.12 -m pytest tests/test_config.py -q`

Expected: FAIL because `f1_strategy.config` does not exist.

- [ ] **Step 3: Implement the typed configuration loader and packaging**

Define a frozen `ProjectConfig` dataclass, reject unsupported modes and non-positive horizons, parse YAML through `yaml.safe_load`, and resolve relative paths from the explicit project root. Configure a `src` package in `pyproject.toml`, a base dependency group, and optional `keras`, `pytorch`, `tensorflow`, `dev`, and `all` extras.

```python
@dataclass(frozen=True)
class ProjectConfig:
    mode: Literal["demo", "research"]
    random_seed: int
    data_dir: Path
    artifact_dir: Path
    sequence_length: int = 8
    forecast_horizon: int = 3
```

- [ ] **Step 4: Run configuration tests and package installation**

Run: `py -3.12 -m pip install -e ".[dev]"`

Run: `py -3.12 -m pytest tests/test_config.py -q`

Expected: PASS.

- [ ] **Step 5: Commit the repository foundation**

```powershell
git add pyproject.toml .gitignore README.md configs src/f1_strategy/__init__.py src/f1_strategy/config.py tests/test_config.py
git commit -m "build: establish project foundation"
```

---

### Task 2: Canonical race-lap schemas and deterministic demo data

**Files:**
- Create: `src/f1_strategy/data/schemas.py`
- Create: `src/f1_strategy/data/demo.py`
- Create: `src/f1_strategy/data/__init__.py`
- Create: `data/demo/race_laps.csv`
- Create: `data/demo/metadata.json`
- Test: `tests/data/test_demo.py`
- Test: `tests/data/test_schemas.py`

- [ ] **Step 1: Write failing schema and demo tests**

```python
from f1_strategy.data.demo import generate_demo_laps
from f1_strategy.data.schemas import REQUIRED_LAP_COLUMNS, validate_lap_frame


def test_demo_contains_two_drivers_and_multiple_stints() -> None:
    frame = generate_demo_laps(seed=7)
    validate_lap_frame(frame)
    assert set(REQUIRED_LAP_COLUMNS).issubset(frame.columns)
    assert frame["driver"].nunique() == 2
    assert frame.groupby("driver")["stint"].nunique().min() >= 2
    assert frame["data_source"].eq("demo").all()
```

- [ ] **Step 2: Run tests and confirm failure**

Run: `py -3.12 -m pytest tests/data -q`

Expected: FAIL because schema and generator modules are missing.

- [ ] **Step 3: Implement canonical validation and seeded demo generator**

The canonical columns include identifiers, lap/stint context, tyre compound and age, lap seconds, gaps, weather, track state, pit flags, validity, and data source. Validation must reject duplicated `(race_id, driver, lap_number)`, non-positive lap numbers, impossible tyre ages, missing identifiers, and non-finite required numerics.

Generate a fictional 58-lap race with two drivers, three compounds, gradual degradation, a pit-loss discontinuity, weather variation, and deterministic noise. Export it through a script invocation, not by hand-editing the CSV.

- [ ] **Step 4: Generate fixtures and run tests**

Run: `py -3.12 -c "from pathlib import Path; from f1_strategy.data.demo import write_demo_bundle; write_demo_bundle(Path('data/demo'), seed=7)"`

Run: `py -3.12 -m pytest tests/data -q`

Expected: PASS and stable fixture hashes across repeated generation.

- [ ] **Step 5: Commit canonical data support**

```powershell
git add src/f1_strategy/data data/demo tests/data
git commit -m "feat: add canonical lap schema and demo race"
```

---

### Task 3: Leakage-safe feature engineering and targets

**Files:**
- Create: `src/f1_strategy/features/builder.py`
- Create: `src/f1_strategy/features/preprocessing.py`
- Create: `src/f1_strategy/features/__init__.py`
- Test: `tests/features/test_builder.py`
- Test: `tests/features/test_preprocessing.py`

- [ ] **Step 1: Write target-alignment and no-future-information tests**

```python
def test_next_lap_target_uses_only_the_immediate_next_valid_racing_lap(demo_laps):
    featured = build_lap_features(demo_laps)
    row = featured.query("driver == 'NOVA' and lap_number == 10").iloc[0]
    next_row = featured.query("driver == 'NOVA' and lap_number == 11").iloc[0]
    assert row.next_lap_pace_delta_seconds == pytest.approx(next_row.pace_delta_seconds)


def test_future_lap_mutation_does_not_change_current_features(demo_laps):
    baseline = build_lap_features(demo_laps)
    changed = demo_laps.copy()
    changed.loc[changed.lap_number > 20, "lap_time_seconds"] += 99
    rebuilt = build_lap_features(changed)
    pd.testing.assert_frame_equal(
        baseline.loc[baseline.lap_number <= 20, FEATURE_COLUMNS],
        rebuilt.loc[rebuilt.lap_number <= 20, FEATURE_COLUMNS],
    )
```

- [ ] **Step 2: Run focused tests and confirm failure**

Run: `py -3.12 -m pytest tests/features/test_builder.py -q`

Expected: FAIL because the builder is missing.

- [ ] **Step 3: Implement event-relative pace, rolling features, targets, and preprocessing**

Compute reference pace from valid green-flag laps using group-local robust statistics. Rolling values must call `shift(1)` before `rolling(...)`. Derive `pit_within_3_laps` by looking forward only for the label. Fit numeric scaling and categorical vocabularies on training rows only; map unseen categories to index zero.

```python
history = group["pace_delta_seconds"].shift(1)
group["pace_rolling_median_3"] = history.rolling(3, min_periods=1).median()
group["pace_rolling_std_3"] = history.rolling(3, min_periods=2).std().fillna(0.0)
```

- [ ] **Step 4: Run feature tests and leakage audit**

Run: `py -3.12 -m pytest tests/features/test_builder.py tests/features/test_preprocessing.py -q`

Expected: PASS.

- [ ] **Step 5: Commit feature engineering**

```powershell
git add src/f1_strategy/features tests/features
git commit -m "feat: build leakage-safe lap features"
```

---

### Task 4: Chronological splits and shared sequence bundles

**Files:**
- Create: `src/f1_strategy/features/splits.py`
- Create: `src/f1_strategy/features/sequences.py`
- Test: `tests/features/test_splits.py`
- Test: `tests/features/test_sequences.py`

- [ ] **Step 1: Write failing split-isolation and masking tests**

```python
def test_race_ids_never_cross_partitions(featured_laps):
    manifest = chronological_race_split(featured_laps, train_end=2023, validation_year=2024, test_year=2025)
    assert set(manifest.train_races).isdisjoint(manifest.validation_races)
    assert set(manifest.train_races).isdisjoint(manifest.test_races)
    assert set(manifest.validation_races).isdisjoint(manifest.test_races)


def test_sequence_ends_at_decision_lap_without_future_rows(featured_laps):
    bundle = build_sequences(featured_laps, sequence_length=8)
    sample = bundle.sample_for("demo-race", "NOVA", 12)
    assert sample.lap_numbers[-1] == 12
    assert sample.mask.sum() == 8
    assert sample.sequence.shape == (8, len(SEQUENCE_FEATURES))
```

- [ ] **Step 2: Run and confirm failure**

Run: `py -3.12 -m pytest tests/features/test_splits.py tests/features/test_sequences.py -q`

Expected: FAIL.

- [ ] **Step 3: Implement immutable manifests and framework-neutral NumPy bundles**

Use dataclasses for `SplitManifest`, `SequenceSample`, and `SequenceBundle`. Preserve sample keys in parallel arrays, emit `float32` features/targets, `bool` masks, and a JSON manifest containing schema version, feature names, hashes, and race membership.

- [ ] **Step 4: Run tests and serialize/reload smoke check**

Run: `py -3.12 -m pytest tests/features -q`

Expected: PASS with exact arrays after save/reload.

- [ ] **Step 5: Commit sequence contracts**

```powershell
git add src/f1_strategy/features tests/features
git commit -m "feat: add chronological sequence bundles"
```

---

### Task 5: Deterministic pit-window scenario engine

**Files:**
- Create: `src/f1_strategy/scenarios/schemas.py`
- Create: `src/f1_strategy/scenarios/engine.py`
- Create: `src/f1_strategy/scenarios/__init__.py`
- Test: `tests/scenarios/test_engine.py`

- [ ] **Step 1: Write failing scenario arithmetic tests**

```python
def test_pit_now_adds_loss_resets_tyre_age_and_applies_cold_tyre_penalty():
    predictor = StubPredictor(pace_seconds=[91.0, 90.5, 90.2], uncertainty=[0.3, 0.3, 0.4])
    result = compare_scenarios(
        state=RaceState(lap_number=20, compound="MEDIUM", tyre_age=14),
        request=ScenarioRequest(candidate_pit_laps=(20, 22), next_compound="HARD", pit_loss_seconds=21.0, horizon=3),
        predictor=predictor,
    )
    pit_now = result.by_pit_lap(20)
    assert pit_now.steps[0].tyre_age == 0
    assert pit_now.expected_total_seconds == pytest.approx(sum([91.0, 90.5, 90.2]) + 21.0)
```

- [ ] **Step 2: Run and confirm failure**

Run: `py -3.12 -m pytest tests/scenarios/test_engine.py -q`

Expected: FAIL.

- [ ] **Step 3: Implement validated schemas and pure scenario comparison**

Bound the horizon to 1–10 laps, pit loss to 5–60 seconds, candidate laps to the simulated horizon, and compounds to `SOFT`, `MEDIUM`, `HARD`, `INTERMEDIATE`, `WET`. Return every assumption, per-step forecast, cumulative mean, cumulative uncertainty, and a stable ranking. Do not read files or network state inside the engine.

- [ ] **Step 4: Run scenario tests including invalid input and ranking ties**

Run: `py -3.12 -m pytest tests/scenarios -q`

Expected: PASS.

- [ ] **Step 5: Commit scenario engine**

```powershell
git add src/f1_strategy/scenarios tests/scenarios
git commit -m "feat: compare explicit pit-window scenarios"
```

---

### Task 6: Shared predictor, deterministic demo model, and model registry

**Files:**
- Create: `src/f1_strategy/models/base.py`
- Create: `src/f1_strategy/models/demo.py`
- Create: `src/f1_strategy/models/registry.py`
- Create: `src/f1_strategy/models/__init__.py`
- Test: `tests/models/test_registry.py`
- Test: `tests/models/test_demo_model.py`

- [ ] **Step 1: Write failing predictor-contract tests**

```python
def test_demo_predictor_returns_finite_shared_outputs(sequence_sample):
    prediction = DemoPredictor().predict(sequence_sample)
    assert math.isfinite(prediction.pace_mean_seconds)
    assert prediction.pace_std_seconds > 0
    assert 0 <= prediction.pit_probability <= 1
    assert prediction.model_name == "demo-heuristic"


def test_registry_does_not_silently_fallback_for_unknown_model():
    registry = ModelRegistry.with_demo()
    with pytest.raises(ModelUnavailableError, match="unknown"):
        registry.get("unknown")
```

- [ ] **Step 2: Run and confirm failure**

Run: `py -3.12 -m pytest tests/models/test_demo_model.py tests/models/test_registry.py -q`

Expected: FAIL.

- [ ] **Step 3: Implement protocol, predictions, metadata, and explicit registry**

Define a `Predictor` protocol, frozen `Prediction`, and `ModelMetadata`. The deterministic demo predictor uses only current state/rolling features and exposes its heuristic nature. The registry lazily loads optional frameworks and returns precise unavailable reasons.

- [ ] **Step 4: Run model-core tests**

Run: `py -3.12 -m pytest tests/models/test_demo_model.py tests/models/test_registry.py -q`

Expected: PASS.

- [ ] **Step 5: Commit model boundary**

```powershell
git add src/f1_strategy/models tests/models
git commit -m "feat: define shared predictor registry"
```

---

### Task 7: Evaluation, calibration, and comparison reporting

**Files:**
- Create: `src/f1_strategy/evaluation/metrics.py`
- Create: `src/f1_strategy/evaluation/calibration.py`
- Create: `src/f1_strategy/evaluation/reporting.py`
- Create: `src/f1_strategy/evaluation/__init__.py`
- Test: `tests/evaluation/test_metrics.py`
- Test: `tests/evaluation/test_reporting.py`

- [ ] **Step 1: Write failing numerical metric tests**

```python
def test_regression_and_probability_metrics_match_known_values():
    report = evaluate_predictions(
        pace_true=np.array([1.0, 2.0]),
        pace_mean=np.array([1.5, 1.5]),
        pit_true=np.array([0, 1]),
        pit_probability=np.array([0.25, 0.75]),
    )
    assert report.pace_mae == pytest.approx(0.5)
    assert report.pace_rmse == pytest.approx(0.5)
    assert report.pit_brier == pytest.approx(0.0625)
```

- [ ] **Step 2: Run and confirm failure**

Run: `py -3.12 -m pytest tests/evaluation -q`

Expected: FAIL.

- [ ] **Step 3: Implement finite-safe metrics, calibration bins, slices, and JSON/Markdown reports**

Return `None` with an explicit reason when ROC AUC or a slice cannot be computed. Measure inference latency after warm-up. Record model/framework version, artifact bytes, split hash, feature hash, seed, and timestamps.

- [ ] **Step 4: Run evaluation tests**

Run: `py -3.12 -m pytest tests/evaluation -q`

Expected: PASS.

- [ ] **Step 5: Commit evaluation support**

```powershell
git add src/f1_strategy/evaluation tests/evaluation
git commit -m "feat: add calibrated model evaluation"
```

---

### Task 8: FastAPI demo service

**Files:**
- Create: `src/f1_strategy/api/schemas.py`
- Create: `src/f1_strategy/api/dependencies.py`
- Create: `src/f1_strategy/api/main.py`
- Create: `src/f1_strategy/api/__init__.py`
- Test: `tests/api/test_api.py`

- [ ] **Step 1: Write failing API contract tests**

```python
def test_demo_health_models_and_scenario_flow(client):
    assert client.get("/health").json()["status"] == "ok"
    models = client.get("/models").json()
    assert any(model["name"] == "demo-heuristic" and model["available"] for model in models)
    response = client.post("/scenarios/compare", json={
        "race_id": "demo-2025-nova",
        "driver": "NOVA",
        "decision_lap": 20,
        "model_name": "demo-heuristic",
        "candidate_pit_laps": [20, 22],
        "next_compound": "HARD",
        "pit_loss_seconds": 21.0,
        "horizon": 3,
    })
    assert response.status_code == 200
    assert len(response.json()["scenarios"]) == 2
```

- [ ] **Step 2: Run and confirm failure**

Run: `py -3.12 -m pytest tests/api/test_api.py -q`

Expected: FAIL.

- [ ] **Step 3: Implement dependency-injected application factory and routes**

Create `create_app(settings, repository, registry)`. Keep singleton construction out of module import so tests can inject demo dependencies. Implement the routes in the design spec, structured 404/422/503 responses, model/data versions, and assumptions/warnings in every prediction response.

- [ ] **Step 4: Run API tests and a local health request**

Run: `py -3.12 -m pytest tests/api -q`

Run API: `py -3.12 -m uvicorn f1_strategy.api.main:app --port 8000`

Expected: `GET http://127.0.0.1:8000/health` returns HTTP 200.

- [ ] **Step 5: Commit API vertical slice**

```powershell
git add src/f1_strategy/api tests/api
git commit -m "feat: serve demo strategy predictions"
```

---

### Task 9: Streamlit customer web application

**Files:**
- Create: `src/f1_strategy/app/client.py`
- Create: `src/f1_strategy/app/charts.py`
- Create: `src/f1_strategy/app/pages.py`
- Create: `src/f1_strategy/app/main.py`
- Create: `src/f1_strategy/app/__init__.py`
- Test: `tests/app/test_client.py`
- Test: `tests/app/test_charts.py`

- [ ] **Step 1: Write failing client and chart-data tests**

```python
def test_client_raises_backend_unavailable_with_actionable_message(httpx_mock):
    httpx_mock.add_exception(httpx.ConnectError("offline"))
    with pytest.raises(BackendUnavailable, match="Start the API"):
        StrategyApiClient("http://127.0.0.1:8000").models()


def test_scenario_chart_rows_preserve_rank_and_uncertainty(scenario_response):
    rows = scenario_chart_frame(scenario_response)
    assert rows["rank"].tolist() == sorted(rows["rank"].tolist())
    assert (rows["upper_seconds"] >= rows["expected_seconds"]).all()
```

- [ ] **Step 2: Run and confirm failure**

Run: `py -3.12 -m pytest tests/app -q`

Expected: FAIL.

- [ ] **Step 3: Implement four pages and resilient API client**

Use Streamlit session state for selections, Plotly for stint/pace/scenario/calibration charts, and concise customer copy. Default to the committed demo race. Disable invalid compound/lap combinations, show spinners only around API calls, and present separate guidance for backend, data, validation, and model errors.

- [ ] **Step 4: Run tests and startup smoke check**

Run: `py -3.12 -m pytest tests/app -q`

Run: `py -3.12 -m streamlit run src/f1_strategy/app/main.py --server.headless true`

Expected: Streamlit starts and the Race Strategy Explorer loads after the API is running.

- [ ] **Step 5: Commit the customer interface**

```powershell
git add src/f1_strategy/app tests/app
git commit -m "feat: add strategy explorer web app"
```

---

### Task 10: FastF1 real-data ingestion and storage

**Files:**
- Create: `src/f1_strategy/data/storage.py`
- Create: `src/f1_strategy/data/fastf1_adapter.py`
- Create: `src/f1_strategy/data/processing.py`
- Create: `scripts/fetch_fastf1.py`
- Create: `scripts/prepare_data.py`
- Test: `tests/data/test_storage.py`
- Test: `tests/data/test_fastf1_adapter.py`
- Test: `tests/data/test_processing.py`

- [ ] **Step 1: Write failing tests with a fake FastF1 session**

```python
def test_session_adapter_maps_laps_without_network(fake_fastf1_session):
    frame = FastF1Adapter().session_to_laps(fake_fastf1_session)
    assert frame.loc[0, "compound"] == "MEDIUM"
    assert frame.loc[0, "track_status"] == "GREEN"
    assert frame.loc[0, "data_source"] == "fastf1"


def test_atomic_cache_does_not_replace_valid_file_on_write_failure(tmp_path, monkeypatch):
    store = ParquetStore(tmp_path)
    store.write_atomic("race", pd.DataFrame({"x": [1]}))
    monkeypatch.setattr(store, "_replace", Mock(side_effect=OSError("disk")))
    with pytest.raises(OSError):
        store.write_atomic("race", pd.DataFrame({"x": [2]}))
    assert store.read("race").x.tolist() == [1]
```

- [ ] **Step 2: Run and confirm failure**

Run: `py -3.12 -m pytest tests/data/test_storage.py tests/data/test_fastf1_adapter.py tests/data/test_processing.py -q`

Expected: FAIL.

- [ ] **Step 3: Implement explicit fetch, mapping, quality reporting, retries, and atomic storage**

FastF1 loading occurs only from the CLI or an injected adapter call. Enable its local cache, retry network/session-load failures with bounded exponential backoff, map timing/weather/track-status tables to canonical rows, and write a JSON quality report of skipped sessions and excluded laps. Preserve prior cache files on failure.

- [ ] **Step 4: Run fake-session tests and one small real-data smoke fetch**

Run: `py -3.12 -m pytest tests/data -q`

Run: `py -3.12 scripts/fetch_fastf1.py --season 2024 --round 1 --output data/raw`

Expected: one cached race plus metadata; a repeated command uses cache.

- [ ] **Step 5: Commit ingestion support**

```powershell
git add src/f1_strategy/data scripts/fetch_fastf1.py scripts/prepare_data.py tests/data
git commit -m "feat: ingest and validate FastF1 race data"
```

---

### Task 11: Keras multi-task LSTM baseline

**Files:**
- Create: `src/f1_strategy/models/keras_model.py`
- Create: `scripts/train_keras.py`
- Test: `tests/models/test_keras_model.py`

- [ ] **Step 1: Write a tiny-batch contract, save, and reload test**

```python
@pytest.mark.keras
def test_keras_model_trains_saves_and_reloads(tiny_sequence_bundle, tmp_path):
    predictor = KerasLstmPredictor.build(tiny_sequence_bundle.spec, seed=7)
    history = predictor.fit(tiny_sequence_bundle, epochs=2, batch_size=4)
    assert np.isfinite(history["loss"]).all()
    before = predictor.predict_batch(tiny_sequence_bundle.validation_inputs)
    predictor.save(tmp_path)
    after = KerasLstmPredictor.load(tmp_path).predict_batch(tiny_sequence_bundle.validation_inputs)
    np.testing.assert_allclose(before.pace_mean, after.pace_mean, rtol=1e-5)
```

- [ ] **Step 2: Install the Keras extra and verify the test fails for missing implementation**

Run: `py -3.12 -m pip install -e ".[keras,dev]"`

Run: `py -3.12 -m pytest tests/models/test_keras_model.py -q -m keras`

Expected: FAIL because `KerasLstmPredictor` is missing.

- [ ] **Step 3: Implement Functional API LSTM with two heads and uncertainty**

Use a mask-aware sequence input, LSTM encoder, context input, concatenation, dense block, pace mean/log-variance outputs, and pit-logit output. Optimise Gaussian negative log likelihood plus weighted binary cross entropy. Add early stopping, best-checkpoint restoration, seed control, and metadata export.

- [ ] **Step 4: Run Keras smoke and persistence tests**

Run: `py -3.12 -m pytest tests/models/test_keras_model.py -q -m keras`

Expected: PASS on CPU.

- [ ] **Step 5: Commit Keras baseline**

```powershell
git add src/f1_strategy/models/keras_model.py scripts/train_keras.py tests/models/test_keras_model.py
git commit -m "feat: train Keras LSTM baseline"
```

---

### Task 12: Native PyTorch temporal Transformer

**Files:**
- Create: `src/f1_strategy/models/pytorch_model.py`
- Create: `scripts/train_pytorch.py`
- Test: `tests/models/test_pytorch_model.py`

- [ ] **Step 1: Write tiny-batch masking, training, and checkpoint tests**

```python
@pytest.mark.pytorch
def test_pytorch_transformer_ignores_padded_values(tiny_sequence_bundle):
    model = TorchTransformerPredictor.build(tiny_sequence_bundle.spec, seed=7)
    clean, changed = tiny_sequence_bundle.masked_pair_with_different_padding()
    np.testing.assert_allclose(
        model.predict_batch(clean).pace_mean,
        model.predict_batch(changed).pace_mean,
        atol=1e-5,
    )
```

- [ ] **Step 2: Install PyTorch and verify failure**

Run: `py -3.12 -m pip install -e ".[pytorch,dev]"`

Run: `py -3.12 -m pytest tests/models/test_pytorch_model.py -q -m pytorch`

Expected: FAIL because the implementation is missing.

- [ ] **Step 3: Implement Dataset/DataLoader, positional encoding, Transformer, and trainer**

Use `nn.TransformerEncoder` with `src_key_padding_mask`, last-valid-token pooling, context concatenation, multi-head outputs, explicit multi-task loss, AdamW, gradient clipping, validation early stopping, state-dict checkpoints, CPU device fallback, and JSON metadata.

- [ ] **Step 4: Run PyTorch contract and reload tests**

Run: `py -3.12 -m pytest tests/models/test_pytorch_model.py -q -m pytorch`

Expected: PASS on CPU.

- [ ] **Step 5: Commit PyTorch model**

```powershell
git add src/f1_strategy/models/pytorch_model.py scripts/train_pytorch.py tests/models/test_pytorch_model.py
git commit -m "feat: train PyTorch temporal transformer"
```

---

### Task 13: Native TensorFlow temporal convolutional network

**Files:**
- Create: `src/f1_strategy/models/tensorflow_model.py`
- Create: `scripts/train_tensorflow.py`
- Test: `tests/models/test_tensorflow_model.py`

- [ ] **Step 1: Write tiny-batch custom-loop and SavedModel tests**

```python
@pytest.mark.tensorflow
def test_tensorflow_tcn_custom_step_and_export(tiny_sequence_bundle, tmp_path):
    predictor = TensorFlowTcnPredictor.build(tiny_sequence_bundle.spec, seed=7)
    loss = predictor.train_one_epoch(tiny_sequence_bundle, batch_size=4)
    assert math.isfinite(loss)
    predictor.export(tmp_path)
    restored = TensorFlowTcnPredictor.load(tmp_path)
    output = restored.predict_batch(tiny_sequence_bundle.validation_inputs)
    assert np.isfinite(output.pace_mean).all()
```

- [ ] **Step 2: Install TensorFlow and verify failure**

Run: `py -3.12 -m pip install -e ".[tensorflow,dev]"`

Run: `py -3.12 -m pytest tests/models/test_tensorflow_model.py -q -m tensorflow`

Expected: FAIL because the implementation is missing.

- [ ] **Step 3: Implement `tf.data`, causal dilated convolution blocks, and `GradientTape` training**

Build datasets from the shared NumPy bundle, use causal `Conv1D` blocks with increasing dilation, apply the sequence mask before pooling, concatenate context, emit the shared heads, train through an explicit `@tf.function` step, checkpoint best validation state, and export a callable SavedModel signature.

- [ ] **Step 4: Run TensorFlow contract and export tests**

Run: `py -3.12 -m pytest tests/models/test_tensorflow_model.py -q -m tensorflow`

Expected: PASS on CPU.

- [ ] **Step 5: Commit TensorFlow model**

```powershell
git add src/f1_strategy/models/tensorflow_model.py scripts/train_tensorflow.py tests/models/test_tensorflow_model.py
git commit -m "feat: train TensorFlow temporal CNN"
```

---

### Task 14: Unified research pipeline and model evidence

**Files:**
- Create: `scripts/evaluate_models.py`
- Create: `docs/MODEL_CARDS.md`
- Create: `docs/DATA_CARD.md`
- Modify: `src/f1_strategy/models/registry.py`
- Modify: `src/f1_strategy/app/pages.py`
- Test: `tests/integration/test_research_pipeline.py`

- [ ] **Step 1: Write failing integration test for comparison artifacts**

```python
@pytest.mark.integration
def test_demo_training_outputs_unified_comparison(tmp_path, tiny_sequence_bundle):
    report_path = run_demo_comparison(
        bundle=tiny_sequence_bundle,
        output_dir=tmp_path,
        enabled_models=("keras-lstm", "pytorch-transformer", "tensorflow-tcn"),
        epochs=1,
    )
    report = json.loads(report_path.read_text())
    assert {row["model_name"] for row in report["models"]} == {
        "keras-lstm", "pytorch-transformer", "tensorflow-tcn"
    }
    assert all(row["split_hash"] == report["split_hash"] for row in report["models"])
```

- [ ] **Step 2: Run and confirm failure**

Run: `py -3.12 -m pytest tests/integration/test_research_pipeline.py -q -m integration`

Expected: FAIL.

- [ ] **Step 3: Implement orchestration, registration, evidence tables, and model/data cards**

The evaluator refuses models trained on a different split or feature hash. Write JSON and Markdown reports, calibration data, latency measurements, and availability metadata. Update the web app comparison page to consume the report without loading training frameworks.

- [ ] **Step 4: Run the one-epoch all-framework demo pipeline**

Run: `py -3.12 scripts/evaluate_models.py --config configs/demo.yaml --epochs 1`

Run: `py -3.12 -m pytest tests/integration/test_research_pipeline.py -q -m integration`

Expected: all three artifacts load through the registry and appear in one report.

- [ ] **Step 5: Commit unified model evidence**

```powershell
git add scripts/evaluate_models.py src/f1_strategy/models/registry.py src/f1_strategy/app/pages.py docs tests/integration
git commit -m "feat: compare framework models consistently"
```

---

### Task 15: Docker, CI, documentation, and release verification

**Files:**
- Create: `docker/api.Dockerfile`
- Create: `docker/app.Dockerfile`
- Create: `docker-compose.yml`
- Create: `.github/workflows/ci.yml`
- Create: `Makefile`
- Modify: `README.md`
- Modify: `pyproject.toml`
- Test: `tests/integration/test_demo_pipeline.py`

- [ ] **Step 1: Write the final demo acceptance test**

```python
def test_packaged_demo_supports_customer_journey(demo_client):
    races = demo_client.get("/races").json()
    race_id = races[0]["race_id"]
    drivers = demo_client.get(f"/races/{race_id}/drivers").json()
    response = demo_client.post("/scenarios/compare", json={
        "race_id": race_id,
        "driver": drivers[0]["driver"],
        "decision_lap": 20,
        "model_name": "demo-heuristic",
        "candidate_pit_laps": [20, 22, 24],
        "next_compound": "HARD",
        "pit_loss_seconds": 21.0,
        "horizon": 5,
    })
    assert response.status_code == 200
    assert response.json()["scenarios"][0]["rank"] == 1
    assert response.json()["warnings"]
```

- [ ] **Step 2: Implement lean images, health checks, CI, and exact run documentation**

The base Docker images install only app/API dependencies and consume precomputed demo artifacts. Training remains a documented host/offline workflow. CI runs core tests on Python 3.12, Ruff, mypy, and framework smoke tests in separate optional jobs. README sections cover customer problem, screenshots, architecture, quick start, real-data workflow, training commands, evidence, limitations, licences, and CV-ready project wording.

- [ ] **Step 3: Run all available quality gates**

Run: `py -3.12 -m ruff check .`

Run: `py -3.12 -m mypy src/f1_strategy`

Run: `py -3.12 -m pytest -q`

Run: `docker compose config`

Run: `docker compose build` when Docker is available.

Expected: every installed-framework test passes; unavailable optional frameworks are explicitly skipped, not failed.

- [ ] **Step 4: Start the packaged customer experience and verify both services**

Run: `docker compose up` or the documented two-terminal local commands.

Expected: API health is green, Streamlit opens the demo race, all four pages render, and a three-option scenario comparison succeeds.

- [ ] **Step 5: Inspect repository state and commit the release candidate**

```powershell
git status --short
git diff --check
git add .
git commit -m "docs: complete F1 strategy intelligence MVP"
```

---

## Final Verification Checklist

- [ ] Design success criteria are each backed by a test or documented manual verification.
- [ ] No target, scaler, vocabulary, or split derives information from future/test races.
- [ ] The demo customer journey works without network access.
- [ ] A real FastF1 session can be cached and processed with a quality report.
- [ ] All three frameworks train, save, reload, and emit the shared prediction contract.
- [ ] Model comparison states that architectures differ and framework choice is not isolated experimentally.
- [ ] Scenario results expose pit-loss, cold-tyre, horizon, and uncertainty assumptions.
- [ ] Missing frameworks/models/data/backend each produce a distinct actionable error.
- [ ] Generated data, secrets, caches, and large artifacts are ignored by Git.
- [ ] README and model/data cards do not overclaim live strategy capability.
- [ ] The finished repository and all plans are stored under `D:\Zackary Workspace\01 AI Projects\F1 Race Strategy Intelligence`.
