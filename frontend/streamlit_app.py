from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.prediction import HybridFakeNewsPredictor, PredictionConfig


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACTS_DIR = PROJECT_ROOT / "models" / "saved" / "hybrid"

st.set_page_config(
    page_title="Fake News Intelligence",
    page_icon="📰",
    layout="wide",
)

st.markdown(
    """
<style>
.main-title {
    font-size: 2.2rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    margin-bottom: 0.25rem;
}
.subtitle {
    color: #4b5563;
    margin-bottom: 1.0rem;
}
.metric-card {
    background: linear-gradient(135deg, #f8fafc 0%, #eff6ff 100%);
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    padding: 0.9rem 1rem;
}
.result-fake {
    color: #b91c1c;
    font-size: 1.4rem;
    font-weight: 700;
}
.result-real {
    color: #166534;
    font-size: 1.4rem;
    font-weight: 700;
}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=True)
def load_predictor(artifacts_dir: str) -> HybridFakeNewsPredictor:
    config = PredictionConfig(artifacts_dir=Path(artifacts_dir).resolve())
    return HybridFakeNewsPredictor(config=config)


def _build_probability_chart(probabilities: dict[str, float]) -> go.Figure:
    labels = list(probabilities.keys())
    values = [probabilities[k] for k in labels]
    colors = ["#ef4444", "#22c55e"]

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values,
                marker_color=colors,
                text=[f"{v:.2%}" for v in values],
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title="Class Probabilities",
        yaxis_title="Probability",
        yaxis=dict(range=[0, 1]),
        template="plotly_white",
        margin=dict(l=10, r=10, t=50, b=10),
    )
    return fig


def _build_donut_chart(probabilities: dict[str, float]) -> go.Figure:
    labels = list(probabilities.keys())
    values = [probabilities[k] for k in labels]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.55,
                marker=dict(colors=["#ef4444", "#22c55e"]),
                textinfo="label+percent",
            )
        ]
    )
    fig.update_layout(
        title="Fake vs Real Distribution",
        template="plotly_white",
        margin=dict(l=10, r=10, t=50, b=10),
    )
    return fig


def _explanation_df(items: list[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(items)
    if frame.empty:
        return frame
    frame["abs_score"] = frame["score"].abs()
    frame = frame.sort_values("abs_score", ascending=False).drop(columns=["abs_score"])
    return frame


def _plot_word_importance(df: pd.DataFrame, title: str) -> go.Figure:
    if df.empty:
        return go.Figure()

    plot_df = df.head(12).copy().iloc[::-1]
    fig = px.bar(
        plot_df,
        x="score",
        y="word",
        orientation="h",
        color="score",
        color_continuous_scale="RdBu",
        title=title,
    )
    fig.update_layout(template="plotly_white", margin=dict(l=10, r=10, t=50, b=10))
    return fig


st.markdown('<div class="main-title">Fake News Intelligence Console</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Hybrid ensemble inference (Transformer + baseline) with SHAP/LIME explainability.</div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Runtime")
    artifacts_input = st.text_input("Artifacts directory", str(DEFAULT_ARTIFACTS_DIR))
    num_features = st.slider("Top explanation terms", 5, 20, 10)
    explain_toggle = st.toggle("Generate explanation", value=True)

try:
    predictor = load_predictor(artifacts_input)
except Exception as exc:
    st.error(f"Unable to load model artifacts: {exc}")
    st.stop()

text = st.text_area(
    "News article text",
    height=220,
    placeholder="Paste full article content or a representative snippet...",
)

run = st.button("Analyze", type="primary", use_container_width=True)

if run:
    if not text.strip():
        st.warning("Please enter article text before running analysis.")
        st.stop()

    with st.spinner("Running ensemble inference..."):
        result = predictor.explain(text=text, num_features=num_features) if explain_toggle else predictor.predict(text)

    label = result["label"]
    confidence = result["confidence"]

    result_class = "result-fake" if label.lower() == "fake" else "result-real"

    col1, col2, col3 = st.columns([1.4, 1, 1])
    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.markdown(f'<div class="{result_class}">Prediction: {label}</div>', unsafe_allow_html=True)
        st.write(f"Confidence: **{confidence:.2%}**")
        st.write("Model weights:")
        ew = result["component_probabilities"]["ensemble_weights"]
        st.write(f"Baseline: `{ew['baseline_weight']:.3f}` | Transformer: `{ew['transformer_weight']:.3f}`")
        st.markdown("</div>", unsafe_allow_html=True)

    probs = result["probabilities"]
    with col2:
        st.plotly_chart(_build_probability_chart(probs), use_container_width=True)
    with col3:
        st.plotly_chart(_build_donut_chart(probs), use_container_width=True)

    if explain_toggle:
        st.subheader("Why this article was classified this way")
        exp_cols = st.columns(2)

        shap_items = result["explanations"]["shap"]["top_word_importance"]
        lime_items = result["explanations"]["lime"]["top_word_importance"]

        shap_df = _explanation_df(shap_items)
        lime_df = _explanation_df(lime_items)

        with exp_cols[0]:
            st.plotly_chart(_plot_word_importance(shap_df, "SHAP Token Impact"), use_container_width=True)
            st.dataframe(shap_df, use_container_width=True, hide_index=True)

        with exp_cols[1]:
            st.plotly_chart(_plot_word_importance(lime_df, "LIME Local Importance"), use_container_width=True)
            st.dataframe(lime_df, use_container_width=True, hide_index=True)

    with st.expander("Raw prediction JSON"):
        st.json(result)
