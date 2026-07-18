def test_scenario_chart_rows_preserve_rank_and_uncertainty() -> None:
    from f1_strategy.app.charts import scenario_chart_frame

    rows = scenario_chart_frame(
        {
            "scenarios": [
                {
                    "pit_lap": 22,
                    "rank": 2,
                    "expected_total_seconds": 272.0,
                    "uncertainty_seconds": 1.2,
                },
                {
                    "pit_lap": 20,
                    "rank": 1,
                    "expected_total_seconds": 270.0,
                    "uncertainty_seconds": 1.0,
                },
            ]
        }
    )

    assert rows["rank"].tolist() == [1, 2]
    assert (rows["upper_seconds"] >= rows["expected_seconds"]).all()
    assert (rows["lower_seconds"] <= rows["expected_seconds"]).all()


def test_api_client_uses_validated_json_response() -> None:
    import httpx

    from f1_strategy.app.client import StrategyApiClient

    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json=[{"race_id": "demo-race"}])
    )
    client = StrategyApiClient(
        "http://test", http_client=httpx.Client(transport=transport, base_url="http://test")
    )

    assert client.races() == [{"race_id": "demo-race"}]


def test_streamlit_entrypoint_imports_without_rendering() -> None:
    from f1_strategy.app.main import render_app

    assert callable(render_app)


def test_api_client_reads_model_evidence() -> None:
    import httpx

    from f1_strategy.app.client import StrategyApiClient

    payload = {"evaluation_scope": "synthetic_demo_training_smoke", "models": []}
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=payload))
    client = StrategyApiClient(
        "http://test", http_client=httpx.Client(transport=transport, base_url="http://test")
    )

    assert client.model_evidence() == payload


def test_api_client_reads_historical_model_evidence() -> None:
    import httpx

    from f1_strategy.app.client import StrategyApiClient

    payload = {"evaluation_scope": "chronological_real_races", "promoted": False}
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=payload))
    client = StrategyApiClient(
        "http://test", http_client=httpx.Client(transport=transport, base_url="http://test")
    )

    assert client.historical_model_evidence() == payload
