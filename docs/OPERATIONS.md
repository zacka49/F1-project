# Operations runbook

## Local release gate

```powershell
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\evaluate_models.py --epochs 5
.\.venv\Scripts\python.exe scripts\build_governance_snapshot.py
```

The final command records dataset content hash, evaluation scope, model registry stage,
promotion decision, and a timestamped local experiment record under `artifacts/experiments/`.

## Promotion policy

Teaching-dataset models are always `research_only`. A deployable model needs an immutable real
race-data snapshot, race-isolated validation, untouched-test evidence, named reviewer approval,
and production monitoring configuration. Do not override this in the dashboard or API.

## Runtime configuration

Copy `.env.example` to `.env` for local overrides. Secrets must be injected by the deployment
platform or CI secret store; neither `.env` nor model artifacts are committed.

## Deployment

`docker compose up --build` provides a local production-shaped API/app pair. Production hosting,
identity, TLS, secret management, logging aggregation, metrics, and alert routing require a
selected cloud account and organisation-owned infrastructure.
