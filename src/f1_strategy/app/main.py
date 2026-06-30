"""Streamlit entrypoint."""

from __future__ import annotations

import os

import streamlit as st

from f1_strategy.app.client import StrategyApiClient
from f1_strategy.app.pages import (
    data_and_method,
    model_comparison,
    race_strategy_explorer,
    stint_and_pace,
)


def render_app() -> None:
    st.set_page_config(page_title="F1 Strategy Intelligence", page_icon="🏁", layout="wide")
    st.sidebar.title("F1 Strategy Intelligence")
    page = st.sidebar.radio(
        "Navigate",
        ["Race Strategy Explorer", "Stint & Pace Analysis", "Model Comparison", "Data & Method"],
    )
    client = StrategyApiClient(os.getenv("F1_STRATEGY_API_URL", "http://127.0.0.1:8000"))
    if page == "Race Strategy Explorer":
        race_strategy_explorer(client)
    elif page == "Stint & Pace Analysis":
        stint_and_pace(client)
    elif page == "Model Comparison":
        model_comparison(client)
    else:
        data_and_method()


if __name__ == "__main__":
    render_app()
