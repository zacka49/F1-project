"""Streamlit entrypoint."""

from __future__ import annotations

import os

import streamlit as st

from f1_strategy.app.client import StrategyApiClient
from f1_strategy.app.pages import (
    data_and_method,
    model_comparison,
    model_evaluation_lab,
    operations_and_governance,
    race_strategy_explorer,
    stint_and_pace,
)


def render_app() -> None:
    st.set_page_config(
        page_title="F1 Strategy Intelligence",
        page_icon="ÃƒÆ’Ã‚Â°Ãƒâ€¦Ã‚Â¸Ãƒâ€šÃ‚ÂÃƒâ€šÃ‚Â",
        layout="wide",
    )
    st.sidebar.title("F1 Strategy Intelligence")
    page = st.sidebar.radio(
        "Navigate",
        [
            "Race Strategy Explorer",
            "Stint & Pace Analysis",
            "Library Model Explorer",
            "Prediction Diagnostics",
            "Operations & Governance",
            "Data & Method",
        ],
    )
    client = StrategyApiClient(os.getenv("F1_STRATEGY_API_URL", "http://127.0.0.1:8000"))
    if page == "Race Strategy Explorer":
        race_strategy_explorer(client)
    elif page == "Stint & Pace Analysis":
        stint_and_pace(client)
    elif page == "Library Model Explorer":
        model_comparison(client)
    elif page == "Prediction Diagnostics":
        model_evaluation_lab(client)
    elif page == "Operations & Governance":
        operations_and_governance(client)
    else:
        data_and_method()


if __name__ == "__main__":
    render_app()
