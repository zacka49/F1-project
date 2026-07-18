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
    st.title("F1 Race Strategy Explorer", anchor="race-strategy-explorer")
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
    with st.expander("Risk and race-state assumptions"):
        assumption_cols = st.columns(3)
        with assumption_cols[0]:
            traffic_loss = st.slider(
                "Expected traffic loss after stopping (s)", 0.0, 15.0, 1.5, 0.5
            )
        with assumption_cols[1]:
            safety_car_probability = st.slider(
                "Safety-car chance during window", 0.0, 1.0, 0.10, 0.05
            )
        with assumption_cols[2]:
            risk_aversion = st.slider(
                "Risk aversion",
                0.0,
                2.0,
                0.25,
                0.05,
                help="Higher values prefer strategies with less uncertainty.",
            )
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
            "traffic_loss_seconds": traffic_loss,
            "safety_car_probability": safety_car_probability,
            "safety_car_pit_loss_discount_seconds": min(8.0, pit_loss),
            "risk_aversion": risk_aversion,
        }
        try:
            response = client.compare_scenarios(payload)
            actual = client.strategy_outcome(race_id, driver, decision_lap)
        except (BackendUnavailable, ApiResponseError) as exc:
            _api_error(exc)
            return
        chart_data = scenario_chart_frame(response)
        winner = chart_data.iloc[0]
        st.success(
            f"Recommended risk-adjusted window: pit on lap {int(winner['pit_lap'])} "
            f"({winner['expected_seconds']:.1f}s expected; "
            f"{winner['downside_total_seconds']:.1f}s downside estimate)."
        )
        actual_pit = actual.get("actual_next_pit_lap")
        if actual_pit is None:
            st.info("The historical driver did not make another recorded stop after this lap.")
        else:
            difference = int(actual_pit) - int(winner["pit_lap"])
            timing = (
                "the same lap"
                if difference == 0
                else f"{abs(difference)} lap(s) {'later' if difference > 0 else 'earlier'}"
            )
            st.info(
                f"Actual historical choice: lap {actual_pit} onto "
                f"{actual.get('actual_next_compound') or 'an unknown compound'} ({timing})."
            )
        figure = px.bar(
            chart_data,
            x="strategy",
            y="risk_adjusted_total_seconds",
            color="rank",
            color_continuous_scale="Blues_r",
            title="Risk-adjusted cumulative time by pit window",
        )
        figure.update_layout(coloraxis_showscale=False, yaxis_title="Risk-adjusted seconds")
        st.plotly_chart(figure, width="stretch")
        st.dataframe(
            chart_data[
                [
                    "rank",
                    "pit_lap",
                    "expected_seconds",
                    "risk_adjusted_total_seconds",
                    "downside_total_seconds",
                    "expected_positions_lost",
                ]
            ],
            hide_index=True,
            width="stretch",
        )
        for warning in response.get("warnings", []):
            st.warning(warning)


def stint_and_pace(client: StrategyApiClient) -> None:
    st.title("Stint & Pace Analysis", anchor="stint-pace-analysis")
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
    st.plotly_chart(figure, width="stretch")
    weather = go.Figure()
    weather.add_trace(go.Scatter(x=laps["lap_number"], y=laps["track_temp_c"], name="Track °C"))
    weather.add_trace(go.Scatter(x=laps["lap_number"], y=laps["air_temp_c"], name="Air °C"))
    weather.update_layout(title="Race conditions", xaxis_title="Lap")
    st.plotly_chart(weather, width="stretch")


def model_comparison(client: StrategyApiClient) -> None:
    st.title("Model Comparison", anchor="model-comparison")
    st.write(
        "All framework models use the same feature and split contracts. Architectures differ, "
        "so this page compares practical evidence rather than claiming framework choice alone "
        "causes performance."
    )
    try:
        models = pd.DataFrame(client.models())
        evidence = client.model_evidence()
        historical = client.historical_model_evidence()
    except (BackendUnavailable, ApiResponseError) as exc:
        _api_error(exc)
        return
    st.dataframe(models, hide_index=True, width="stretch")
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
        width="stretch",
    )
    st.caption(
        "The architectures differ, so these figures cannot isolate framework choice as the "
        "cause of a result."
    )
    st.subheader("Real chronological baseline evidence")
    st.info(
        f"Dataset: {historical['dataset']['race_count']} races and "
        f"{historical['dataset']['row_count']:,} laps from "
        f"{historical['dataset']['seasons']}."
    )
    historical_frame = pd.DataFrame(
        [
            {"split": split_name, **split_report}
            for split_name, split_report in historical["reports"].items()
        ]
    )
    st.dataframe(
        historical_frame[
            [
                "split",
                "race_count",
                "row_count",
                "pace_mae",
                "naive_pace_mae",
                "pit_brier",
                "promoted",
            ]
        ],
        hide_index=True,
        width="stretch",
    )
    if not historical["promoted"]:
        st.warning(
            "The historical baseline remains research-only because it did not beat the "
            "current-pace persistence baseline."
        )


def data_and_method() -> None:
    st.title("Data & Method", anchor="data-method")
    st.markdown(
        """
        **Data:** FastF1 race timing, tyre, weather, and track-status records; the packaged
        default is a deterministic fictional race so the app works offline.

        **Targets:** next valid racing-lap pace delta and observed pit-stop probability within
        three laps.

        **Validation:** complete races are split chronologically. Rolling features are shifted
        so future laps cannot leak into a decision point. Pit in/out laps and red-flag periods
        are excluded from pace targets.

        **Limitations:** traffic and safety-car effects are explicit user-supplied assumptions;
        rival reactions, car damage, fuel load, and private team telemetry are not modelled.
        Scenario rankings are conditional risk-adjusted estimates, not optimal strategy.
        """
    )
