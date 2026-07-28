"""Interactive learning-lab Streamlit pages."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from f1_strategy.app.charts import evaluation_chart_frame, scenario_chart_frame
from f1_strategy.app.client import ApiResponseError, BackendUnavailable, StrategyApiClient
from f1_strategy.evaluation.metrics import (
    calibration_bins,
    classification_metrics,
    expected_calibration_error,
)


def _api_error(exc: Exception) -> None:
    st.error(str(exc))
    if isinstance(exc, BackendUnavailable):
        st.code("python -m uvicorn f1_strategy.api.main:app --port 8000")


def race_strategy_explorer(client: StrategyApiClient) -> None:
    st.title("F1 Race Strategy Explorer", anchor="race-strategy-explorer")
    st.caption(
        "Replay a historical decision point and compare explicit pit-window assumptions. "
        "This is an exploratory learning tool, not a live strategy oracle."
    )
    try:
        races = client.races()
        race_labels = {f"{row['season']} - {row['circuit']}": row["race_id"] for row in races}
        race_label = st.selectbox("Race", list(race_labels))
        race_id = race_labels[race_label]
        drivers = client.drivers(race_id)
        driver_labels = {f"{row['driver']} - {row['team']}": row["driver"] for row in drivers}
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
    weather.add_trace(go.Scatter(x=laps["lap_number"], y=laps["track_temp_c"], name="Track C"))
    weather.add_trace(go.Scatter(x=laps["lap_number"], y=laps["air_temp_c"], name="Air C"))
    weather.update_layout(title="Race conditions", xaxis_title="Lap")
    st.plotly_chart(weather, width="stretch")


def model_comparison(client: StrategyApiClient) -> None:
    """Introduce the three library-specific sequence-model implementations."""

    st.title("Library Model Explorer", anchor="library-model-explorer")
    st.write(
        "Explore how the same F1 sequence task is expressed through three different libraries. "
        "The purpose is to understand their modelling workflows and trade-offs, "
        "rather than choose a winner."
    )
    st.subheader("Three modelling approaches")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Library": "Keras",
                    "Model": "LSTM",
                    "Learning focus": (
                        "High-level model composition, masking, fitting, and persistence"
                    ),
                },
                {
                    "Library": "PyTorch",
                    "Model": "Transformer",
                    "Learning focus": (
                        "Explicit data loading, training loops, attention masks, and state dicts"
                    ),
                },
                {
                    "Library": "TensorFlow",
                    "Model": "Temporal convolutional network",
                    "Learning focus": "tf.Module, tf.data, GradientTape, checkpoints, and export",
                },
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    try:
        models = pd.DataFrame(client.models())
        evidence = client.model_evidence()
    except (BackendUnavailable, ApiResponseError) as exc:
        _api_error(exc)
        return
    st.subheader("Available implementations")
    st.dataframe(models, hide_index=True, width="stretch")
    st.subheader("Training-run values to explore")
    st.info(
        "These fictional one-epoch values are inputs for the charts. "
        "They demonstrate pipelines and behaviours, not real-world quality."
    )
    evidence_frame = pd.DataFrame(evidence["models"])
    st.dataframe(
        evidence_frame[
            [
                "model_name",
                "framework",
                "pace_mae",
                "pace_rmse",
                "pit_brier",
                "pit_log_loss",
                "mean_predicted_uncertainty",
                "artifact_bytes",
                "latency_ms",
            ]
        ],
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Architectures differ, so metrics are prompts for investigation, not rankings. "
        "Open Prediction Diagnostics to inspect predictions and classification behaviour."
    )


def data_and_method() -> None:
    st.title("Data & Method", anchor="data-method")
    st.markdown(
        """
        **Data:** FastF1 race timing, tyre, weather, and track-status records; the packaged
        default is a deterministic four-race F1 Teaching Dataset so the app works offline.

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


def model_evaluation_lab(client: StrategyApiClient) -> None:
    """Interactive inspection of prediction-level framework evaluation evidence."""

    st.title("Prediction Diagnostics", anchor="prediction-diagnostics")
    try:
        evidence = client.model_evaluation()
    except (BackendUnavailable, ApiResponseError) as exc:
        _api_error(exc)
        return
    st.info("Use these diagnostics to understand modelling options. " + str(evidence["warning"]))
    summary = pd.DataFrame(evidence["models"])
    st.subheader("Framework comparison")
    st.dataframe(
        summary[
            [
                "model_name",
                "framework",
                "row_count",
                "pace_mae",
                "pace_rmse",
                "pit_brier",
                "roc_auc",
                "pr_auc",
                "latency_ms",
                "artifact_bytes",
            ]
        ],
        hide_index=True,
        width="stretch",
        column_config={
            "pace_mae": st.column_config.NumberColumn("Pace MAE", format="%.3f"),
            "pace_rmse": st.column_config.NumberColumn("Pace RMSE", format="%.3f"),
            "pit_brier": st.column_config.NumberColumn("Pit Brier", format="%.3f"),
            "roc_auc": st.column_config.NumberColumn("ROC-AUC", format="%.3f"),
            "pr_auc": st.column_config.NumberColumn("PR-AUC", format="%.3f"),
            "latency_ms": st.column_config.NumberColumn("Latency (ms)", format="%.3f"),
        },
    )
    frame = evaluation_chart_frame(evidence["predictions"])
    models = summary["model_name"].tolist()
    filter_cols = st.columns(4)
    with filter_cols[0]:
        model_name = st.selectbox("Model", models)
    with filter_cols[1]:
        drivers = st.multiselect("Drivers", sorted(frame["driver"].unique()))
    with filter_cols[2]:
        compounds = st.multiselect("Compounds", sorted(frame["compound"].unique()))
    with filter_cols[3]:
        statuses = st.multiselect("Track status", sorted(frame["track_status"].unique()))
    selected = frame.loc[frame["model_name"].eq(model_name)].copy()
    if drivers:
        selected = selected.loc[selected["driver"].isin(drivers)]
    if compounds:
        selected = selected.loc[selected["compound"].isin(compounds)]
    if statuses:
        selected = selected.loc[selected["track_status"].isin(statuses)]
    if selected.empty:
        st.info("No evaluation rows match those filters.")
        return
    threshold = st.slider(
        "Pit-event probability threshold",
        min_value=0.05,
        max_value=0.95,
        value=float(evidence["threshold"]),
        step=0.05,
        help="Exploratory threshold only; the packaged report uses 0.50.",
    )
    pit_true = selected["pit_actual"].to_numpy(int)
    pit_probability = selected["pit_probability"].to_numpy(float)
    classification = classification_metrics(
        pit_true=pit_true, pit_probability=pit_probability, threshold=threshold
    )
    summary_cols = st.columns(3)
    summary_cols[0].metric("Pace MAE", f"{selected['absolute_error'].mean():.3f}s")
    summary_cols[1].metric("Pit F1", f"{classification['f1']:.3f}")
    summary_cols[2].metric("Balanced accuracy", f"{classification['balanced_accuracy']:.3f}")

    st.subheader("Pace prediction diagnostics")
    left, right = st.columns(2)
    with left:
        figure = px.scatter(
            selected,
            x="pace_actual",
            y="pace_prediction",
            color="driver",
            hover_data=["decision_lap", "compound", "tyre_age", "absolute_error"],
            labels={
                "pace_actual": "Actual pace delta (s)",
                "pace_prediction": "Predicted pace delta (s)",
            },
            title="Predicted versus actual pace delta",
        )
        bounds = np.r_[selected["pace_actual"].to_numpy(), selected["pace_prediction"].to_numpy()]
        lower, upper = float(bounds.min()), float(bounds.max())
        figure.add_shape(type="line", x0=lower, y0=lower, x1=upper, y1=upper, line_dash="dash")
        figure.update_yaxes(scaleanchor="x", scaleratio=1)
        st.plotly_chart(figure, width="stretch")
    with right:
        residuals = px.histogram(
            selected,
            x="pace_residual",
            color="driver",
            barmode="overlay",
            nbins=20,
            labels={"pace_residual": "Prediction residual (s)"},
            title="Pace residual distribution",
        )
        residuals.add_vline(x=0, line_dash="dash")
        st.plotly_chart(residuals, width="stretch")
    timeline_driver = st.selectbox("Timeline driver", sorted(selected["driver"].unique()))
    timeline_rows = selected.loc[selected["driver"].eq(timeline_driver)].sort_values("decision_lap")
    timeline = go.Figure()
    timeline.add_trace(
        go.Scatter(
            x=timeline_rows["decision_lap"],
            y=timeline_rows["pace_actual"],
            mode="lines+markers",
            name="Actual",
        )
    )
    timeline.add_trace(
        go.Scatter(
            x=timeline_rows["decision_lap"],
            y=timeline_rows["pace_prediction"],
            error_y={"type": "data", "array": timeline_rows["pace_uncertainty"], "visible": True},
            mode="lines+markers",
            name="Predicted uncertainty",
        )
    )
    timeline.update_layout(
        title=f"{timeline_driver}: pace delta through the held-out teaching race",
        xaxis_title="Decision lap",
        yaxis_title="Pace delta (s)",
    )
    st.plotly_chart(timeline, width="stretch")

    st.subheader("Pit-stop classification diagnostics")
    matrix = np.asarray(classification["confusion_matrix"])
    confusion = px.imshow(
        matrix,
        x=["Predicted no pit", "Predicted pit"],
        y=["Actual no pit", "Actual pit"],
        text_auto=True,
        color_continuous_scale="Blues",
        labels={"x": "Prediction", "y": "Actual", "color": "Rows"},
        title="Confusion matrix",
    )
    matrix_col, calibration_col = st.columns(2)
    with matrix_col:
        st.plotly_chart(confusion, width="stretch")
        st.dataframe(
            pd.DataFrame(
                [
                    {"Metric": "Precision", "Value": classification["precision"]},
                    {"Metric": "Recall", "Value": classification["recall"]},
                    {"Metric": "Specificity", "Value": classification["specificity"]},
                    {"Metric": "F1", "Value": classification["f1"]},
                ]
            ),
            hide_index=True,
            width="stretch",
            column_config={"Value": st.column_config.NumberColumn(format="%.3f")},
        )
    with calibration_col:
        bins = calibration_bins(pit_true=pit_true, pit_probability=pit_probability)
        calibration = pd.DataFrame(bins)
        calibration_figure = px.scatter(
            calibration,
            x="mean_probability",
            y="event_rate",
            size="count",
            range_x=[0, 1],
            range_y=[0, 1],
            labels={
                "mean_probability": "Mean predicted probability",
                "event_rate": "Observed event rate",
            },
            title="Calibration / reliability",
        )
        calibration_figure.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line_dash="dash")
        st.plotly_chart(calibration_figure, width="stretch")
        st.caption(
            f"Brier {np.mean((pit_probability - pit_true) ** 2):.3f}; "
            f"ECE {expected_calibration_error(bins, len(selected)):.3f}"
        )
    if np.unique(pit_true).size == 2:
        ordered = selected.sort_values("pit_probability", ascending=False)
        positives = max(int(pit_true.sum()), 1)
        negatives = max(int((1 - pit_true).sum()), 1)
        cumulative_true = ordered["pit_actual"].cumsum().to_numpy()
        cumulative_false = np.arange(1, len(ordered) + 1) - cumulative_true
        roc = go.Figure()
        roc.add_trace(
            go.Scatter(
                x=np.r_[0, cumulative_false / negatives, 1],
                y=np.r_[0, cumulative_true / positives, 1],
                mode="lines",
                name="Model",
            )
        )
        roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance", line_dash="dash"))
        roc.update_layout(
            title="ROC curve", xaxis_title="False-positive rate", yaxis_title="True-positive rate"
        )
        precision_values = cumulative_true / np.arange(1, len(ordered) + 1)
        pr = go.Figure()
        pr.add_trace(
            go.Scatter(
                x=cumulative_true / positives,
                y=precision_values,
                mode="lines",
                name="Model",
            )
        )
        pr.add_hline(y=float(pit_true.mean()), line_dash="dash")
        pr.update_layout(
            title="Precision-recall curve",
            xaxis_title="Recall",
            yaxis_title="Precision",
        )
        roc_col, pr_col = st.columns(2)
        roc_col.plotly_chart(roc, width="stretch")
        pr_col.plotly_chart(pr, width="stretch")
    else:
        st.info("ROC and precision-recall curves need pit and no-pit rows in the selection.")

    st.subheader("Prediction records")
    display = selected.assign(pit_predicted=selected["pit_probability"] >= threshold)
    st.dataframe(
        display[
            [
                "driver",
                "decision_lap",
                "compound",
                "tyre_age",
                "track_status",
                "pace_actual",
                "pace_prediction",
                "pace_uncertainty",
                "pace_residual",
                "pit_actual",
                "pit_probability",
                "pit_predicted",
            ]
        ],
        hide_index=True,
        width="stretch",
        column_config={
            "pace_actual": st.column_config.NumberColumn(format="%.3f"),
            "pace_prediction": st.column_config.NumberColumn(format="%.3f"),
            "pace_uncertainty": st.column_config.NumberColumn(format="%.3f"),
            "pace_residual": st.column_config.NumberColumn(format="%.3f"),
            "pit_probability": st.column_config.NumberColumn(format="%.3f"),
        },
    )


def operations_and_governance(client: StrategyApiClient) -> None:
    """Show the local controls required before a research model can be deployed."""

    st.title("Operations & Governance", anchor="operations-governance")
    try:
        status = client.governance_status()
        registry = client.governance_model_registry()
    except (BackendUnavailable, ApiResponseError) as exc:
        _api_error(exc)
        return
    dataset = status["dataset"]
    columns = st.columns(3)
    columns[0].metric("Dataset rows", f"{dataset['row_count']:,}")
    columns[1].metric("Races", dataset["race_count"])
    columns[2].metric("Models tracked", status["experiment"]["model_count"])
    st.subheader("Dataset lineage")
    st.dataframe(pd.DataFrame([dataset]), hide_index=True, width="stretch")
    st.subheader("Promotion decision")
    promotion = status["promotion"]
    if promotion["eligible"]:
        st.success("Eligible for promotion after reviewer approval.")
    else:
        st.warning("Research only: " + " ".join(promotion["reasons"]))
    st.write("Required gates: " + ", ".join(promotion["required_gates"]))
    st.subheader("Model registry")
    st.dataframe(pd.DataFrame(registry["models"]), hide_index=True, width="stretch")
    st.subheader("Operational readiness")
    readiness = pd.DataFrame(
        [
            {"control": key, "status": value}
            for key, value in status["operational_readiness"].items()
        ]
    )
    st.dataframe(readiness, hide_index=True, width="stretch")
