"""Native Streamlit entry point for RAGLab Workbench."""

import streamlit as st

from raglab_app import ui

st.set_page_config(page_title="RAGLab Workbench", layout="wide", page_icon="🧪")
st.markdown(
    """
    <style>
      .block-container { max-width: 1280px; padding-top: 2.5rem; }
      [data-testid="stMetric"] { background: #172132; border: 1px solid #29384f;
        border-radius: 12px; padding: .85rem 1rem; }
      [data-testid="stSidebar"] { border-right: 1px solid #29384f; }
      [data-testid="stSidebar"] h1 { letter-spacing: -.055em; }
      [data-testid="stCaptionContainer"] { color: #a8bbd5; }
      h1, h2, h3 { letter-spacing: -.035em; }
    </style>
    """,
    unsafe_allow_html=True,
)
with st.sidebar:
    st.title("RAGLab")
    st.caption("Research Workbench")

page = st.navigation(
    {
        "Workbench": [
            st.Page(ui.overview, title="Overview", default=True),
            st.Page(ui.playground, title="RAG Playground", url_path="playground"),
            st.Page(
                ui.architecture_lab, title="Architecture Lab", url_path="architectures"
            ),
            st.Page(ui.model_lab, title="Model Lab", url_path="models"),
        ],
        "Evaluation & Operations": [
            st.Page(ui.evaluation, title="Evaluation", url_path="evaluation"),
            st.Page(ui.experiments, title="Experiments", url_path="experiments"),
            st.Page(ui.optimization, title="Optimization", url_path="optimization"),
            st.Page(ui.datasets, title="Datasets", url_path="datasets"),
            st.Page(ui.system, title="System Monitor", url_path="system"),
        ],
    }
)
page.run()
