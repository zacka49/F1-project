from fastapi.testclient import TestClient


def test_demo_health_models_and_scenario_flow() -> None:
    from f1_strategy.api.main import create_app

    client = TestClient(create_app())
    assert client.get("/health").json()["status"] == "ok"
    models = client.get("/models").json()
    assert any(model["name"] == "demo-heuristic" and model["available"] for model in models)

    races = client.get("/races").json()
    race_id = races[0]["race_id"]
    drivers = client.get(f"/races/{race_id}/drivers").json()
    driver = drivers[0]["driver"]
    response = client.post(
        "/scenarios/compare",
        json={
            "race_id": race_id,
            "driver": driver,
            "decision_lap": 20,
            "model_name": "demo-heuristic",
            "candidate_pit_laps": [20, 22, 24],
            "next_compound": "HARD",
            "pit_loss_seconds": 21.0,
            "horizon": 5,
        },
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert len(body["scenarios"]) == 3
    assert body["scenarios"][0]["rank"] == 1
    assert body["warnings"]

    outcome = client.get(
        f"/races/{race_id}/drivers/{driver}/strategy-outcome",
        params={"decision_lap": 20},
    )
    assert outcome.status_code == 200
    assert outcome.json()["is_complete"] is True


def test_api_rejects_unknown_model() -> None:
    from f1_strategy.api.main import create_app

    response = TestClient(create_app()).post(
        "/predict",
        json={
            "race_id": "demo-2025-nova-gp",
            "driver": "NOVA",
            "decision_lap": 20,
            "model_name": "missing",
        },
    )

    assert response.status_code == 503
    assert "missing" in response.json()["detail"]


def test_api_exposes_labelled_framework_evidence() -> None:
    from f1_strategy.api.main import create_app

    response = TestClient(create_app()).get("/models/evidence")

    assert response.status_code == 200
    body = response.json()
    assert body["evaluation_scope"] == "synthetic_teaching_training_smoke"
    assert body["architectures_differ"] is True
    assert {row["model_name"] for row in body["models"]} == {
        "keras-lstm",
        "pytorch-transformer",
        "tensorflow-tcn",
    }

    historical = TestClient(create_app()).get("/models/historical-evidence")
    assert historical.status_code == 200
    assert historical.json()["evaluation_scope"] == "chronological_real_races"
    assert historical.json()["promoted"] is False


def test_api_exposes_prediction_level_model_evaluation() -> None:
    from f1_strategy.api.main import create_app

    response = TestClient(create_app()).get("/models/evaluation")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["evaluation_scope"] == "synthetic_teaching_race_holdout"
    assert {row["model_name"] for row in body["models"]} == {
        "keras-lstm",
        "pytorch-transformer",
        "tensorflow-tcn",
    }
    assert body["predictions"]


def test_api_exposes_governance_snapshots() -> None:
    from f1_strategy.api.main import create_app

    client = TestClient(create_app())
    status = client.get("/governance/status")
    registry = client.get("/governance/model-registry")

    assert status.status_code == 200
    assert status.json()["promotion"]["status"] == "research_only"
    assert registry.status_code == 200
    assert len(registry.json()["models"]) == 3
