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
    assert body["evaluation_scope"] == "synthetic_demo_training_smoke"
    assert body["architectures_differ"] is True
    assert {row["model_name"] for row in body["models"]} == {
        "keras-lstm",
        "pytorch-transformer",
        "tensorflow-tcn",
    }
