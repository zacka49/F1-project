# F1 Race Strategy Intelligence — Full Project Report

## Executive summary

This project was created to demonstrate intermediate/advanced deep-learning ability with Keras, PyTorch, and TensorFlow in a sports domain. The selected problem was Formula 1 race strategy because it naturally combines temporal data, uncertainty, decision support, data engineering, deployment, and an engaging customer interface.

The finished MVP has two connected layers:

- a runnable historical strategy web product using FastAPI, Streamlit, a packaged fictional race, and an explainable pit-window simulator;
- a research layer containing three genuinely different sequence models implemented with Keras, native PyTorch, and native TensorFlow.

The project also downloads and processes real public FastF1 data. A Bahrain 2024 smoke run fetched and canonicalised 1,127 driver-lap observations.

The central judgement was not to put barely trained synthetic models behind a button labelled “recommended strategy.” The customer scenario page therefore uses a transparent deterministic degradation model. The deep models are executable research components and appear in a clearly labelled evidence page. This makes the project less theatrical and more scientifically honest.

## Why this problem was chosen

The aim was not simply to import three frameworks. A credible project needed a problem where neural sequence modelling could be justified and where the surrounding data-science work mattered.

F1 strategy has useful properties:

- lap order matters, so random train/test splitting would be wrong;
- tyre behaviour changes gradually over a stint;
- weather, traffic, compound, track status, and pit events interact;
- predictions are uncertain, making point estimates insufficient;
- users need scenario comparisons rather than a raw probability;
- the output can be presented visually to a non-specialist.

It also stretched the existing portfolio into motorsport while retaining familiar strengths: Python, time series, validation, simulation, data applications, model comparison, and honest limitations.

## What happened during the build

### 1. Requirements and design

The project began by translating “use Keras, PyTorch and TensorFlow” into distinct responsibilities. Keras became the readable LSTM baseline, PyTorch the flexible Transformer research model, and TensorFlow the low-level causal temporal CNN and export path.

The product boundary was defined before code:

- historical replay, not live race control;
- short pace forecasts and observed pit probability;
- explicit pit-window scenarios;
- uncertainty and assumptions displayed to the user;
- no claim of optimal strategy or team-grade simulation.

This prevented the project from drifting into an enormous physics simulator or pretending public data contains information available only to teams.

### 2. Repository and test-first foundation

A standalone Git repository was created on the D: drive. Configuration, package metadata, optional dependency groups, deterministic seeds, ignored artifact paths, and a detailed implementation plan were established first.

Behaviour was then developed test-first. The tests intentionally failed because modules or behaviours were absent before minimal implementations were added. This was especially important for feature leakage and masking, where a program can run successfully while giving scientifically invalid results.

### 3. Canonical data model and offline demo

A canonical lap schema was introduced so synthetic and FastF1 data use the same downstream contracts. A deterministic fictional race was generated with:

- two drivers;
- 58 laps each (116 rows);
- multiple tyre compounds and stints;
- progressive degradation;
- pit in/out penalties;
- a virtual-safety-car period;
- weather and gap fields;
- reproducible random noise and a content hash.

Why generate this fixture? A portfolio application should start without network access, API instability, or a 1,000-row download. It also gives tests a known dataset with controlled pit events and degradation.

### 4. Leakage-safe feature engineering

The feature builder creates event-relative pace, lap fraction, tyre and stint context, rolling pace summaries, weather, gaps, and encoded compound/track state.

The most important rule is temporal causality: the value at lap 20 may only use information available by lap 20. Rolling pace is shifted before its median and standard deviation are computed. One automated test changes every lap after lap 20 by 99 seconds and verifies that features through lap 20 remain identical.

The targets are:

- the next lap's pace delta relative to a past-informed reference;
- whether a pit begins within the next three laps.

Fixed-length sequences are left padded, accompanied by boolean masks, and end exactly at the decision lap.

### 5. Scenario engine

The scenario engine is a pure deterministic component rather than part of any framework. For each candidate pit lap it:

1. rolls the current state forward;
2. applies an explicit pit-lane loss when the stop occurs;
3. resets tyre age and changes compound;
4. adds a configurable cold-tyre penalty;
5. requests pace mean, uncertainty, and pit probability from a predictor;
6. accumulates expected time and uncertainty;
7. ranks scenarios while returning every assumption and warning.

Separating scenario arithmetic from model internals means it can be tested exactly and a future model can be swapped without rewriting business logic.

### 6. Customer application

FastAPI exposes health, model, race, driver, lap, prediction, scenario, and evidence endpoints. Pydantic validates inputs such as horizon, pit loss, lap number, compound, and model name.

Streamlit provides four pages:

- **Race Strategy Explorer:** choose a decision state and compare pit windows;
- **Stint & Pace Analysis:** inspect lap time, compound, and race conditions;
- **Model Comparison:** inspect availability and carefully labelled framework smoke evidence;
- **Data & Method:** understand targets, validation, exclusions, and limitations.

The app and API are separate processes. This mirrors a production pattern: UI concerns do not load training frameworks or contain model logic.

### 7. Real-data pipeline

FastF1 was installed as an optional data dependency. The adapter maps a loaded race session into the canonical schema and the storage layer writes Parquet plus JSON provenance atomically.

The pipeline was run against the 2024 Bahrain Grand Prix:

- FastF1 loaded 20 drivers;
- the adapter produced 1,127 canonical lap rows;
- feature preparation wrote a Parquet feature table and quality report;
- repeated source downloads can use the local FastF1 cache.

This proved the project is not limited to the fictional fixture. However, one race is a pipeline test, not a training corpus.

### 8. Three deep-learning implementations

#### Keras LSTM

The Keras model uses the Functional API with sequence and mask inputs. An LSTM with 24 hidden units encodes lap history, followed by a dense block. One output head produces pace mean and log-variance; another produces pit probability.

This model demonstrates the high-level workflow that Keras is good at: readable model graphs, multi-output compilation, custom loss, `fit`, `predict`, and `.keras` save/reload.

#### PyTorch temporal Transformer

The PyTorch model projects features into a 16-dimensional representation, adds learned positional embeddings, and uses a Transformer encoder with two attention heads. Padding masks are passed explicitly. A test replaces every padded value with 999 and verifies predictions are unchanged.

Training uses `TensorDataset`, `DataLoader`, an explicit loop, AdamW, Gaussian pace loss, binary cross-entropy, gradient clipping, train/eval modes, and state-dict persistence.

#### Native TensorFlow temporal CNN

The TensorFlow model intentionally avoids being merely another `keras.Model`. It subclasses `tf.Module`, creates variables explicitly, applies causal convolution with increasing dilation, trains through `GradientTape` over a `tf.data` pipeline, checkpoints with `tf.train.Checkpoint`, and exports a SavedModel serving signature.

This shows lower-level TensorFlow mechanics independently from the Keras baseline.

### 9. Framework verification and evidence

Each framework trained for a tiny epoch on CPU, returned finite pace means, positive uncertainties, and probabilities in `[0, 1]`. Keras and PyTorch survived save/reload parity tests; TensorFlow survived checkpoint restore and produced `saved_model.pb`.

A one-epoch comparison report was then generated from the fictional demo training rows. It includes predictive metrics, mean uncertainty, artifact bytes, and inference latency. Every record contains the warning that this is synthetic training-set smoke evidence.

The observed figures were:

| Model | Pace MAE | Pace RMSE | Pit Brier | Artifact bytes | Latency/sample |
|---|---:|---:|---:|---:|---:|
| Keras LSTM | 1.2659 | 3.6091 | 0.2279 | 103,099 | 3.5893 ms |
| PyTorch Transformer | 1.3351 | 3.4305 | 0.3764 | 16,317 | 0.8473 ms |
| TensorFlow TCN | 1.2659 | 3.5864 | 0.2435 | 7,665 | 0.4570 ms |

These figures do **not** establish TensorFlow as fastest or Keras as more accurate in general. The architectures differ, the dataset is tiny and fictional, the rows were used for fitting, and timings depend on warm-up and hardware. Their value is operational: they confirm that all three pipelines actually execute.

## Why the customer app does not use the deep models yet

An honest strategy recommendation needs models trained on many races, preprocessing artifacts fitted only on training races, a registry linking feature hashes to model hashes, calibration on validation races, and final evaluation on untouched races.

The current framework models have only synthetic smoke evidence. Making them selectable in the customer scenario page would turn a software demonstration into an implied sporting claim. Instead:

- the transparent heuristic powers the scenario demo;
- the deep models remain tested research components;
- their measured evidence appears on the Model Comparison page with its scope visible;
- the architecture is ready for promotion after chronological validation.

This is a model-governance decision, not an unfinished import.

## Testing and reliability

The final suite contains over 30 tests covering:

- configuration validation;
- canonical schema invariants;
- deterministic demo generation and hashing;
- future-mutation leakage protection;
- three-lap target alignment;
- sequence padding and masks;
- chronological race isolation;
- unknown-category handling;
- scenario validation and arithmetic;
- model registry behaviour without silent fallback;
- evaluation metric calculations;
- API success and error contracts;
- Streamlit client and chart transforms;
- FastF1 mapping through a fake session;
- Parquet/provenance round trips;
- all three framework training and persistence paths;
- TensorFlow SavedModel export;
- F1 feature-to-training-array integration.

Large generated data, caches, environments, checkpoints, and artifacts are excluded from Git. The compact fictional data and framework comparison report are committed for reproducibility.

Dockerfiles and Compose configuration are included, but Docker was not installed on the development machine, so a local image build was not part of the verification evidence. Python execution, static analysis, typing, API tests, and all framework smoke tests were verified directly in the project virtual environment.

## How long it took

There are three useful ways to describe duration:

1. **Initial implementation window:** Git timestamps show the design commit at 21:30 and the real-data commit at 21:56 on 29 June—about 27 minutes.
2. **Framework integration:** framework tests and model files were added between roughly 21:57 and 22:08, followed by about six minutes of dependency installation and smoke execution.
3. **Finishing/documentation session:** the comparison run, evidence integration, packaging, and report were completed the following morning.

The best honest estimate is roughly **60–75 minutes of active AI-assisted build and verification time**, excluding discussion, user pauses, package-download waiting, and the overnight execution-limit pause. Calendar elapsed time was much longer because work paused overnight. This is not a sensible estimate for how long a person should need to reproduce and understand the project; learning it properly should take multiple focused sessions.

## What to study in order

1. Read `data/schemas.py` and `data/demo.py` to understand the observation contract.
2. Read `features/builder.py` and the future-mutation test. This is the most important modelling lesson.
3. Read `features/sequences.py` and inspect how padding masks work.
4. Read `scenarios/engine.py` to see model output converted into a decision comparison.
5. Run the API tests, then inspect `api/main.py`.
6. Use the Streamlit app before reading its page code.
7. Read the Keras model first, then PyTorch, then TensorFlow; compare where each framework hides or exposes mechanics.
8. Read `training_data.py` and explain why the current evidence is not validation.
9. Fetch another FastF1 race and inspect the canonical Parquet/quality report.
10. Build a real chronological multi-race experiment before changing architectures.

## Suggested learning exercises

- Draw the exact information set available at decision lap `t` and identify every possible leakage path.
- Remove the rolling-feature shift, run the future-mutation test, and observe why it fails; then restore it.
- Explain the difference between pace MAE, Gaussian uncertainty, pit log loss, and Brier score.
- Change pit loss by five seconds and explain why scenario ranking can change without model predictions changing.
- Compare Keras `fit`, the PyTorch loop, and TensorFlow `GradientTape` line by line.
- Add expected calibration error and a reliability diagram.
- Populate real gap-to-car-ahead features from timing data.
- Train on several 2022–2023 races, validate on 2024, and reserve 2025 exactly once.
- Add a naive persistence or linear-regression baseline. A neural network should have to beat it.
- Write a short model card after every experiment, including failed ideas.

## What is complete and what remains research

### Complete MVP

- standalone D: Git repository;
- deterministic offline demo;
- canonical data schema and quality checks;
- leakage-safe features and sequences;
- chronological split utilities;
- transparent scenario engine;
- FastAPI service;
- four-page Streamlit web application;
- verified real FastF1 ingestion;
- executable Keras, PyTorch, and TensorFlow models;
- persistence/export tests;
- labelled framework evidence;
- Docker/CI/run configuration; the Docker image build remains unverified locally because Docker was unavailable.

### Future research

- multi-season data preparation with complete traffic/weather alignment;
- real chronological model selection and final test evaluation;
- probability calibration and slice analysis;
- promotion of validated artifacts into customer inference;
- drift/data-quality monitoring;
- public cloud deployment of the lightweight demo;
- richer counterfactual modelling of rivals and safety-car states.

## Final lesson

The project is not valuable merely because it contains three fashionable libraries. Its strongest parts are the boundaries around them: shared data contracts, tests for temporal causality, explicit uncertainty, deterministic scenario arithmetic, a usable customer interface, and honest separation between “the code runs” and “the model generalises.”

That distinction is exactly what mature data science work requires.
