# F1 Strategy Intelligence expansion plan

The primary goal is now library familiarisation: use a shared F1 example to visualise and compare modelling workflows in Keras, PyTorch, and TensorFlow. Numerical results are learning aids, not model-selection evidence.

## Delivered in version 0.2

- Resumable multi-season FastF1 collection using the real event schedule.
- Per-race Parquet caches, a combined dataset, provenance metadata, and a stable content hash.
- Optional cached OpenF1 historical bundles for laps, stints, pits, intervals, race control,
  and weather. Historical access is treated separately from paid live access.
- A gradient-boosted pace and pit-event baseline trained only on named training races.
- Chronological validation and test reports with explicit promotion gates against a naive pace
  baseline and an uninformative probability baseline.
- Risk-aware pit-window ranking using explicit traffic, safety-car, and risk-aversion inputs.
- Expected, risk-adjusted, and downside time estimates plus a coarse position-loss proxy.
- Dashboard comparison between the recommendation and the actual historical next stop.

## Data build

Collect all scheduled races from 2022 through 2025:

```powershell
.\.venv\Scripts\python.exe scripts\fetch_fastf1_seasons.py `
  --seasons 2022 2023 2024 2025 --version 2022-2025-v1
```

Prepare and evaluate the resulting immutable dataset:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_historical_baseline.py `
  data\raw\dataset-2022-2025-v1.parquet
```

The intended research split is training through 2023, model selection and calibration on 2024,
and one final evaluation on untouched 2025 races. A model is not eligible for the customer model
registry merely because it trains successfully.

## Next research milestones

1. Populate time-aligned gaps and traffic from FastF1/OpenF1 interval streams.
2. Calibrate pit probabilities and pace intervals on the validation season.
3. Add circuit, compound, tyre-age, wet-weather, and safety-car evaluation slices.
4. Add circuit-specific pit loss and tyre warm-up priors.
5. Replace the coarse position proxy with a multi-car Monte Carlo race-state simulator.
6. Model rival reactions and strategy branching without using future race information.
7. Promote only artifacts that beat simple baselines on validation and retain performance on the
   untouched test season.
8. Add a recorded live-timing mode with feed freshness, graceful degradation, and a complete audit
   log. Live OpenF1 access must remain optional because it is not part of the free historical tier.

## AWS open data

AWS does not expose Formula 1's private S3 race-data store as a public dataset. Public ERA5 and
Open-Meteo weather datasets on AWS can be added later as coarse weather priors or missing-data
backfills. They must not replace the circuit-level FastF1 weather feed because their spatial
resolution and observation process differ materially.

## Model evaluation dashboard

The Streamlit Model Evaluation Lab now reads a versioned prediction-level artifact contract.
Each run stores a manifest, summary metrics, `predictions.parquet`, and slice metrics under
`artifacts/evaluations/`, while the compact JSON report is served by FastAPI for the packaged
demo. The dashboard exposes comparable Keras, PyTorch, and TensorFlow diagnostics: pace error
and uncertainty, predicted-versus-actual plots, residuals, thresholded confusion matrices,
calibration, ROC/precisionâ€“recall, filters, and raw decision-point records.
