"""Local explorer of the life cycle views: `uv run streamlit run app/Home.py`. Not hosted."""

import streamlit as st

st.set_page_config(page_title="agentic-equity-research", layout="wide")
st.title("agentic-equity-research: life cycle views")
st.markdown(
    "One page per life cycle stage, in the sidebar. Every chart is a whole-sample aggregate or the synthetic path; "
    "no ticker, week or date dimension is drawn. Each chart names its label (P pre-registered, E exploratory), "
    "its interval or why it has none, and its traceability row."
)
