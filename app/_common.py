"""Shared renderer for the app pages: every chart comes from docs/report/figures_plotly.py, so the app and the
report page cannot drift."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docs" / "report"))

import figures_plotly as fp  # noqa: E402  the report folder is not a package, so the path goes first

DATA_DIR = ROOT / "docs" / "data"
TRACE = {r["figure"]: r for r in json.loads((ROOT / "docs/report/traceability.json").read_text(encoding="utf-8"))}


def eval_dir() -> Path:
    default = os.environ.get("AER_EVAL_DIR", str(DATA_DIR))
    return Path(st.sidebar.text_input("Folder of the six evaluation CSVs", value=default))


def render(stage: str) -> None:
    st.set_page_config(page_title=f"agentic-equity-research: {stage}", layout="wide")
    st.title(stage.capitalize())
    if stage == "evaluation":
        st.warning(fp.EVAL_BANNER)
    folder = eval_dir() if stage == "evaluation" else DATA_DIR
    for i, (view, paths) in enumerate(fp.stage_views(stage, DATA_DIR, folder)):
        missing = [p.name for p in paths if not p.is_file()]
        if missing:
            st.info(f"{view.__name__}: not drawn, missing {', '.join(missing)} in {paths[0].parent}")
            continue
        fig = view(*paths)
        meta = fig.layout.meta
        st.plotly_chart(fig, key=f"{stage}-{i}")
        if view in fp.BOUND_VIEWS:
            st.caption(fp.BOUND_CAVEAT)
        st.caption(f"{meta['alt']} Label {meta['label']}; {meta['interval']}.")
        row = TRACE.get(meta["trace_row"])
        with st.expander(f"Traceability: {meta['trace_row']}"):
            st.json(row if row else {"figure": meta["trace_row"], "producing_function": meta["producing_function"]})
