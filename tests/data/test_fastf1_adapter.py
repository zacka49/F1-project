from types import SimpleNamespace

import pandas as pd


def _fake_session() -> SimpleNamespace:
    laps = pd.DataFrame(
        {
            "Driver": ["AAA", "AAA"],
            "Team": ["Example", "Example"],
            "LapNumber": [1.0, 2.0],
            "Stint": [1.0, 1.0],
            "Compound": ["MEDIUM", "MEDIUM"],
            "TyreLife": [1.0, 2.0],
            "LapTime": pd.to_timedelta([91, 90], unit="s"),
            "Position": [1.0, 1.0],
            "TrackStatus": ["1", "6"],
            "PitInTime": [pd.NaT, pd.NaT],
            "PitOutTime": [pd.NaT, pd.NaT],
            "IsAccurate": [True, True],
            "FreshTyre": [True, False],
        }
    )
    weather = pd.DataFrame(
        {
            "AirTemp": [25.0],
            "TrackTemp": [38.0],
            "Humidity": [51.0],
            "Rainfall": [False],
            "WindSpeed": [2.0],
        }
    )
    results = pd.DataFrame({"Abbreviation": ["AAA"], "GridPosition": [1.0]})
    return SimpleNamespace(laps=laps, weather_data=weather, results=results)


def test_session_adapter_maps_laps_without_network() -> None:
    from f1_strategy.data.fastf1_adapter import FastF1Adapter
    from f1_strategy.data.schemas import validate_lap_frame

    frame = FastF1Adapter().session_to_laps(
        _fake_session(), season=2024, round_number=1, circuit="Example GP", total_laps=2
    )

    validate_lap_frame(frame)
    assert frame.loc[0, "compound"] == "MEDIUM"
    assert frame.loc[0, "track_status"] == "GREEN"
    assert frame.loc[1, "track_status"] == "VSC"
    assert frame.loc[0, "data_source"] == "fastf1"
