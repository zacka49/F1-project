# F1 Race Strategy Intelligence

F1 Race Strategy Intelligence is a portfolio-grade machine-learning product for replaying historical Formula 1 strategy decisions. It forecasts short-horizon pace, estimates imminent pit-stop probability, and compares transparent pit-window scenarios through a FastAPI service and four-page Streamlit web application.

The project deliberately separates two ideas:

- the **customer demo** uses a transparent deterministic degradation model, so every scenario can be explained and reproduced;
- the **research layer** implements and executes Keras, native PyTorch, and native TensorFlow models under the same data and output contracts.

The deep-learning evidence is currently a one-epoch smoke run on fictional training data. It proves the framework pipelines work; it is not a claim of out-of-sample predictive performance.

## Customer workflow

The web application lets a user:

1. select a race, driver, and historical decision lap;
2. inspect position, tyre compound, tyre age, stint pace, weather, and track status;
3. compare candidate pit laps, a next compound, pit-lane loss, and forecast horizon;
4. view cumulative-time estimates, uncertainty, assumptions, and limitations;
5. inspect measured Keras/PyTorch/TensorFlow smoke evidence on a separate model page.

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

Open `http://localhost:8501`. The packaged fictional race works without a data download.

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

- Complete races—not individual laps—belong to chronological train/validation/test partitions.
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
        ↓
canonical schema → quality checks → future-safe features → fixed sequences
        ↓                                      ↓
customer scenario engine                 framework research models
        ↓                                      ↓
FastAPI ← transparent demo predictor     comparison evidence
        ↓
Streamlit web application
```

## Important limitations

- It is a historical decision-support project, not a live F1 strategy system.
- It does not model rival reactions, fuel load, car damage, detailed traffic, or future safety cars.
- The packaged framework metrics use fictional training rows and cannot rank real-world model quality.
- Genuine model selection requires multiple seasons and untouched chronological races.
- TensorFlow runs on CPU on native modern Windows; GPU support would normally require WSL2 or another supported environment.

## Documentation

- [Full project report](docs/PROJECT_REPORT.md)
- [Data card](docs/DATA_CARD.md)
- [Model cards](docs/MODEL_CARDS.md)
- [Design specification](docs/superpowers/specs/2026-06-29-f1-race-strategy-intelligence-design.md)
- [Detailed implementation plan](docs/superpowers/plans/2026-06-29-f1-race-strategy-intelligence.md)

FastF1 and Formula 1 names, marks, and underlying data belong to their respective owners. This project is for education, research, and portfolio demonstration.
