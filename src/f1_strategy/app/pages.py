"""Customer-facing Streamlit pages."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from f1_strategy.app.charts import scenario_chart_frame
from f1_strategy.app.client import ApiResponseError, BackendUnavailable, StrategyApiClient


def _api_error(exc: Exception) -> None:
    st.error(str(exc))
    if isinstance(exc, BackendUnavailable):
        st.code("python -m uvicorn f1_strategy.api.main:app --port 8000")


def race_strategy_explorer(client: StrategyApiClient) -> None:
    st.title("F1 Race Strategy Explorer")
    st.caption(
        "Replay a historical decision point and compare explicit pit-window assumptions. "
        "This is decision support—not a live strategy oracle."
    )
    try:
        races = client.races()
        race_labels = {f"{row['season']} · {row['circuit']}": row["race_id"] for row in races}
        race_label = st.selectbox("Race", list(race_labels))
        race_id = race_labels[race_label]
        drivers = client.drivers(race_id)
        driver_labels = {f"{row['driver']} · {row['team']}": row["driver"] for row in drivers}
        driver_label = st.selectbox("Driver", list(driver_labels))
        driver = driver_labels[driver_label]
        laps = pd.DataFrame(client.laps(race_id, driver))
        models = client.models()
    except (BackendUnavailable, ApiResponseError) as exc:
        _api_error(exc)
        return

    max_lap = int(laps["lap_number"].max())
    decision_lap = st.slider("Decision lap", 5, max_lap - 5, min(20, max_lap - 5))
    available = [row for row in models if row["available"]]
    model_name = st.selectbox(
        "Forecast model",
        [row["name"] for row in available],
        help="Trained models appear here automatically.",
    )
    col1, col2, col3 = st.columns(3)
    with col1:
        horizon = st.slider("Forecast horizon", 3, 10, 5)
    with col2:
        next_compound = st.selectbox(
            "Next compound", ["HARD", "MEDIUM", "SOFT", "INTERMEDIATE", "WET"]
        )
    with col3:
        pit_loss = st.number_input("Pit-lane loss (seconds)", 5.0, 60.0, 21.0, 0.5)
    options = list(range(decision_lap, min(max_lap, decision_lap + horizon - 1) + 1))
    defaults = [options[0], options[len(options) // 2], options[-1]]
    candidate_laps = st.multiselect("Candidate pit laps", options, default=sorted(set(defaults)))

    state_row = laps.loc[laps["lap_number"].eq(decision_lap)].iloc[0]
    metric_cols = st.columns(4)
    metric_cols[0].metric("Position", f"P{int(state_row['position'])}")
    metric_cols[1].metric("Compound", str(state_row["compound"]))
    metric_cols[2].metric("Tyre age", f"{int(state_row['tyre_age'])} laps")
    metric_cols[3].metric("Track", str(state_row["track_status"]))

    if st.button("Compare strategies", type="primary", disabled=not candidate_laps):
        payload = {
            "race_id": race_id,
            "driver": driver,
            "decision_lap": decision_lap,
            "model_name": model_name,
            "candidate_pit_laps": candidate_laps,
            "next_compound": next_compound,
            "pit_loss_seconds": pit_loss,
            "horizon": horizon,
        }
        try:
            response = client.compare_scenarios(payload)
        except (BackendUnavailable, ApiResponseError) as exc:
            _api_error(exc)
            return
        chart_data = scenario_chart_frame(response)
        winner = chart_data.iloc[0]
        st.success(
            f"Lowest estimated {horizon}-lap time: pit on lap {int(winner['pit_lap'])} "
            f"({winner['expected_seconds']:.1f}s ± {winner['uncertainty_seconds']:.1f}s)."
        )
        figure = px.bar(
            chart_data,
            x="strategy",
            y="expected_seconds",
            color="rank",
            color_continuous_scale="Blues_r",
            title="Expected cumulative time by pit window",
        )
        figure.update_layout(coloraxis_showscale=False, yaxis_title="Expected seconds")
        st.plotly_chart(figure, use_container_width=True)
        st.dataframe(
            chart_data[["rank", "pit_lap", "expected_seconds", "uncertainty_seconds"]],
            hide_index=True,
            use_container_width=True,
        )
        for warning in response.get("warnings", []):
            st.warning(warning)


def stint_and_pace(client: StrategyApiClient) -> None:
    st.title("Stint & Pace Analysis")
    try:
        race = client.races()[0]
        drivers = client.drivers(race["race_id"])
        driver = st.selectbox("Driver", [row["driver"] for row in drivers])
        laps = pd.DataFrame(client.laps(race["race_id"], driver))
    except (BackendUnavailable, ApiResponseError) as exc:
        _api_error(exc)
        return
    figure = px.line(
        laps,
        x="lap_number",
        y="lap_time_seconds",
        color="compound",
        markers=True,
        title=f"{driver} lap time and tyre stints",
    )
    figure.update_yaxes(autorange="reversed", title="Lap time (seconds; lower is faster)")
    st.plotly_chart(figure, use_container_width=True)
    weather = go.Figure()
    weather.add_trace(go.Scatter(x=laps["lap_number"], y=laps["track_temp_c"], name="Track °C"))
    weather.add_trace(go.Scatter(x=laps["lap_number"], y=laps["air_temp_c"], name="Air °C"))
    weather.update_layout(title="Race conditions", xaxis_title="Lap")
    st.plotly_chart(weather, use_container_width=True)


def model_comparison(client: StrategyApiClient) -> None:
    st.title("Model Comparison")
    st.write(
        "All framework models use the same feature and split contracts. Architectures differ, "
        "so this page compares practical evidence rather than claiming framework choice alone "
        "causes performance."
    )
    try:
        models = pd.DataFrame(client.models())
        evidence = client.model_evidence()
    except (BackendUnavailable, ApiResponseError) as exc:
        _api_error(exc)
        return
    st.dataframe(models, hide_index=True, use_container_width=True)
    st.subheader("Measured framework smoke evidence")
    st.warning(
        "These measurements come from one training epoch on the fictional demo race and the "
        "same rows used for fitting. They verify execution paths; they do not measure "
        "generalisation."
    )
    evidence_frame = pd.DataFrame(evidence["models"])
    st.dataframe(
        evidence_frame[
            [
                "model_name",
                "framework",
                "pace_mae",
                "pit_brier",
                "mean_predicted_uncertainty",
                "artifact_bytes",
                "latency_ms",
            ]
        ],
        hide_index=True,
        use_container_width=True,
    )
    st.caption(
        "The architectures differ, so these figures cannot isolate framework choice as the "
        "cause of a result."
    )


def data_and_method() -> None:
    st.title("Data & Method")
    st.markdown(
        """
        **Data:** FastF1 race timing, tyre, weather, and track-status records; the packaged
        default is a deterministic fictional race so the app works offline.

        **Targets:** next valid racing-lap pace delta and observed pit-stop probability within
        three laps.

        **Validation:** complete races are split chronologically. Rolling features are shifted
        so future laps cannot leak into a decision point. Pit in/out laps and red-flag periods
        are excluded from pace targets.

        **Limitations:** rival reactions, detailed traffic, safety-car occurrence, car damage,
        fuel load, and private team telemetry are not modelled. Scenario rankings are
        conditional estimates, not optimal strategy.
        """
    )
