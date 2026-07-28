# F1 Race Strategy Intelligence

F1 Race Strategy Intelligence is an interactive learning lab for comparing how Keras, native PyTorch, and native TensorFlow express sequence-model ideas in one shared Formula 1 example. The goal is familiarity with the libraries and clear visualisation of modelling choicesÃ¢â‚¬â€not meaningful racing predictions or a framework leaderboard.

The project deliberately separates two ideas:

- the **strategy explorer** uses a transparent deterministic degradation model, so every scenario can be explained and reproduced;
- the **learning layer** implements Keras, native PyTorch, and native TensorFlow models under the same data and output contracts.

The included F1 Teaching Dataset contains four clean fictional races, four drivers, predictable tyre-degradation patterns, and visible pit windows. Its metrics are learning aids, not real-world results. They help you inspect predictions, uncertainty, classification behaviour, and library workflows; they must not be interpreted as a real-world performance claim.

## Learning-lab workflow

The web application lets a user:

1. select a race, driver, and historical decision lap;
2. inspect position, tyre compound, tyre age, stint pace, weather, and track status;
3. compare candidate pit laps, a next compound, pit-lane loss, and forecast horizon;
4. view cumulative-time estimates, uncertainty, assumptions, and limitations;
5. explore the modelling approach, predictions, diagnostics, and implementation trade-offs for each library.

## What to compare

| Library | Demonstrated model | What to learn from it |
|---|---|---|
| Keras | LSTM | concise high-level model construction, masking, fitting, callbacks-style workflow, persistence |
| PyTorch | Transformer | explicit tensors, datasets/data loaders, training loops, attention masks, and state dictionaries |
| TensorFlow | Temporal convolutional network | lower-level `tf.Module`, `tf.data`, `GradientTape`, checkpoints, and SavedModel export |

The dashboard lets you compare the resulting prediction traces and diagnostics, but the useful result is understanding each workflow and architecture rather than optimising a score.
## Quick start

Requires Python 3.12.

```powershell
cd "D:\Zackary Workspace\01 AI Projects\F1 Race Strategy Intelligence"
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,data]"
```

Start the API in one terminal:

```powershell
.\.venv\Scripts\python.exe -m uvicorn f1_strategy.api.main:app --port 8000
```

Start the web application in another:

```powershell
.\.venv\Scripts\python.exe -m streamlit run src\f1_strategy\app\main.py
```

Open `http://localhost:8501`. The packaged four-race F1 Teaching Dataset works without a data download.

## Real FastF1 data

Fetch one historical race and convert it to canonical Parquet:

```powershell
.\.venv\Scripts\python.exe scripts\fetch_fastf1.py --season 2024 --round 1
.\.venv\Scripts\python.exe scripts\prepare_data.py data\raw\2024-01-bahrain-grand-prix.parquet --output data\processed\bahrain-2024
```

This pipeline was verified on the 2024 Bahrain Grand Prix and produced 1,127 driver-lap rows. Raw caches and processed outputs are ignored by Git.

Collect a versioned multi-season research dataset using each season's real event schedule:

```powershell
.\.venv\Scripts\python.exe scripts\fetch_fastf1_seasons.py --seasons 2022 2023 2024 2025 --version 2022-2025-v1
.\.venv\Scripts\python.exe scripts\evaluate_historical_baseline.py data\raw\dataset-2022-2025-v1.parquet
```

Free historical OpenF1 data can be cached as an optional secondary source:

```powershell
.\.venv\Scripts\python.exe scripts\fetch_openf1.py --session-key 9158
```

See [the expansion plan](docs/EXPANSION_PLAN.md) for delivered capabilities, promotion gates,
and the route toward a multi-car strategy simulator.

## Framework models

Install all optional frameworks:

```powershell
python -m pip install -e ".[all,dev]"
```

Train individually:

```powershell
.\.venv\Scripts\python.exe scripts\train_keras.py --epochs 2
.\.venv\Scripts\python.exe scripts\train_pytorch.py --epochs 2
.\.venv\Scripts\python.exe scripts\train_tensorflow.py --epochs 2
```

Generate the deliberately labelled comparison report:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_models.py --epochs 1
```

| Model | Framework skill demonstrated | Architecture |
|---|---|---|
| `keras-lstm` | Functional API, masking, callbacks-style fitting, `.keras` persistence | LSTM encoder with pace-distribution and pit-probability heads |
| `pytorch-transformer` | `Dataset`/`DataLoader`, explicit loop, masks, AdamW, clipping, state dict | Temporal Transformer with positional embeddings |
| `tensorflow-tcn` | `tf.Module`, `tf.data`, `GradientTape`, checkpoints, SavedModel | Low-level causal dilated temporal CNN |

## Validation philosophy

- Complete racesÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Ânot individual lapsÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Âbelong to chronological train/validation/test partitions.
- Rolling predictors are shifted before calculation.
- Scaling and vocabularies are fitted on training data only.
- Pit in-laps, pit out-laps, invalid laps, and non-green states are handled explicitly.
- Framework models share tensor and output contracts.
- Model evidence names its scope and never silently substitutes an unavailable model.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check .
```

The suite covers schemas, deterministic demo generation, leakage guards, chronological splits, sequence masks, scenario arithmetic, API behaviour, Streamlit transforms, FastF1 mapping, storage, all three framework training paths, persistence, and TensorFlow export.

## Architecture

```text
FastF1 / demo laps
        ÃƒÂ¢Ã¢â‚¬Â Ã¢â‚¬Å“
canonical schema ÃƒÂ¢Ã¢â‚¬Â Ã¢â‚¬â„¢ quality checks ÃƒÂ¢Ã¢â‚¬Â Ã¢â‚¬â„¢ future-safe features ÃƒÂ¢Ã¢â‚¬Â Ã¢â‚¬â„¢ fixed sequences
        ÃƒÂ¢Ã¢â‚¬Â Ã¢â‚¬Å“                                      ÃƒÂ¢Ã¢â‚¬Â Ã¢â‚¬Å“
customer scenario engine                 framework research models
        ÃƒÂ¢Ã¢â‚¬Â Ã¢â‚¬Å“                                      ÃƒÂ¢Ã¢â‚¬Â Ã¢â‚¬Å“
FastAPI ÃƒÂ¢Ã¢â‚¬Â Ã‚Â transparent demo predictor     comparison evidence
        ÃƒÂ¢Ã¢â‚¬Â Ã¢â‚¬Å“
Streamlit web application
```

## Learning scope and limitations

- It is a learning and visualisation project, not a live F1 strategy system.
- It does not model rival reactions, fuel load, car damage, detailed traffic, or future safety cars.
- The packaged framework metrics use fictional training rows and are not intended to rank real-world model quality or declare a winning library.
- Genuine model selection requires multiple seasons and untouched chronological races.
- TensorFlow runs on CPU on native modern Windows; GPU support would normally require WSL2 or another supported environment.

## Documentation

- [Full project report](docs/PROJECT_REPORT.md)
- [Data card](docs/DATA_CARD.md)
- [Model cards](docs/MODEL_CARDS.md)
- [Design specification](docs/superpowers/specs/2026-06-29-f1-race-strategy-intelligence-design.md)
- [Detailed implementation plan](docs/superpowers/plans/2026-06-29-f1-race-strategy-intelligence.md)

FastF1 and Formula 1 names, marks, and underlying data belong to their respective owners. This project is for education, research, and portfolio demonstration.

## Model Evaluation Lab

Run the existing framework comparison command to refresh both dashboard datasets:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_models.py --epochs 1
```

This writes the compact API report at `data/demo/model_evaluation.json` and a portable
artifact bundle under `artifacts/evaluations/` containing a manifest, summary metrics,
prediction-level Parquet rows, and evaluation slices. In the Streamlit sidebar, open
**Model Evaluation Lab** to compare Keras, PyTorch, and TensorFlow, filter decision points,
and inspect pace residuals, predicted-versus-actual plots, uncertainty, confusion matrices,
calibration, ROC/precisionÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Å“recall curves, and individual prediction rows.

The packaged evidence is a fictional held-out teaching race intended to exercise the full
workflowÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Ânot a real-world model-performance claim.

## Operational foundation

Run the full local release gate and generate an auditable run snapshot:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_models.py --epochs 5
.\.venv\Scripts\python.exe scripts\build_governance_snapshot.py
```

The Operations & Governance page shows data lineage, experiment scope, research-only registry
stage, promotion blockers, CI/container status, and outstanding operational controls. See the
[operations runbook](docs/OPERATIONS.md) for the deployment boundary and release policy.
