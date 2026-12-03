"""Streamlit UI. Run with: streamlit run app.py"""
from __future__ import annotations

from datetime import date

import streamlit as st

from src.config import SETTINGS
from src.forecast import THRESHOLD_MM, ForecastStore, explain
from src.rag import RAGPipeline

st.set_page_config(page_title="Smart Agri RAG — Irish irrigation assistant",
                   page_icon="🌾", layout="centered")


@st.cache_resource(show_spinner="Building the index…")
def get_pipeline() -> RAGPipeline:
    return RAGPipeline()


@st.cache_resource(show_spinner="Loading forecasts…")
def get_forecasts() -> ForecastStore:
    return ForecastStore()


pipe = get_pipeline()
forecasts = get_forecasts()

st.title("🌾 Irish irrigation assistant")
st.caption("Retrieval-augmented answers grounded in FAO-56 agronomy, Irish climate "
           "context, and the method behind the smart-irrigation model. "
           "Every answer cites the passages it used.")

ask_tab, forecast_tab = st.tabs(["Ask a question", "Explain a forecast"])

with st.sidebar:
    st.subheader("Setup")
    st.write(f"**Embeddings:** `{pipe.embedder.name}`")
    st.write(f"**Index:** `{pipe.store.backend}`, {len(pipe.store.chunks)} chunks")
    st.write(f"**Generation:** `{pipe.provider}`")
    if pipe.provider == "none":
        st.info("No LLM key set, so the app runs in retrieval-only mode: it shows "
                "the grounded passages instead of a written answer. Set "
                "`OPENAI_API_KEY` or `GROQ_API_KEY` for full answers.")
    top_k = st.slider("Passages to retrieve", 1, 8, SETTINGS.top_k)
    st.divider()
    st.caption("Ask about ET0, crop coefficients, effective rainfall, soil "
               "available water, or how the model is built and evaluated.")

with ask_tab:
    EXAMPLES = [
        "What does ET0 actually measure?",
        "How do I turn ET0 into crop water demand for potatoes?",
        "Why would an Irish farm need irrigation when it rains so much?",
        "What exactly does the model predict, and what does it get compared against?",
        "How should I choose the millimetre threshold for irrigating?",
    ]

    if "question" not in st.session_state:
        st.session_state.question = ""

    cols = st.columns(2)
    for i, example in enumerate(EXAMPLES):
        if cols[i % 2].button(example, use_container_width=True):
            st.session_state.question = example

    question = st.text_input("Your question", value=st.session_state.question,
                             placeholder="e.g. What is effective rainfall?")

    if question:
        with st.spinner("Retrieving…"):
            answer = pipe.ask(question, top_k=top_k)

        if not answer.grounded:
            st.warning(answer.text)
        else:
            st.markdown(answer.text)
            st.divider()
            st.subheader("Sources")
            for p in answer.passages:
                with st.expander(f"[{p.rank}] {p.chunk.source} — {p.chunk.heading}  ·  "
                                 f"score {p.score:.3f}"):
                    st.write(p.chunk.text)

with forecast_tab:
    first, last = forecasts.date_range
    st.write("Real next-day forecasts from the "
             "[smart-irrigation-ireland](https://github.com/vigneshgunnala/smart-irrigation-ireland) "
             f"model for the {first.year}–{last.year} test years, which it never saw in training. "
             "Pick a county and a day to see the forecast, why the model made it, "
             "the agronomy behind it, and what actually happened.")
    c1, c2 = st.columns(2)
    county = c1.selectbox("County", forecasts.counties,
                          index=forecasts.counties.index("Dublin"))
    day = c2.date_input("Forecast for", value=date(2022, 7, 18),
                        min_value=first, max_value=last)
    fc = forecasts.get(county, day)
    if fc is None:
        st.info("No forecast for that day.")
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("Forecast", f"{fc.predicted_mm:.1f} mm", help=f"Irrigate at {THRESHOLD_MM:.0f} mm or more")
        m2.metric("Recommendation", fc.decision.title())
        m3.metric("What actually happened", f"{fc.actual_mm:.1f} mm",
                  "correct call" if fc.correct else "wrong call",
                  delta_color="normal" if fc.correct else "inverse")
        result = explain(fc, pipe)
        st.markdown("**Why**")
        st.text(result["summary"])
        st.markdown("**The agronomy behind it**")
        for i, ev in enumerate(result["evidence"], start=1):
            with st.expander(f"[{i}] {ev['reason']}: {ev['source']} — {ev['heading']}"):
                st.write(ev["text"])
