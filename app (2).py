"""
Streamlit Web App for Sentiment Analysis
Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from transformers import pipeline
import time

# Page config
st.set_page_config(
    page_title="Sentiment Analyzer",
    page_icon="🤖",
    layout="wide"
)

# Cache model so it loads only once
@st.cache_resource
def load_model():
    return pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english",
        truncation=True
    )

# ─── Header ───────────────────────────────────
st.title("🤖 NLP Sentiment Analyzer")
st.markdown("*An AI-powered tool to analyze the sentiment of text using DistilBERT*")
st.divider()

# ─── Single Text Analysis ─────────────────────
st.subheader("💬 Analyze Single Text")
user_input = st.text_area("Enter your text here:", placeholder="Type something like: 'I love this product!'")

if st.button("Analyze Sentiment", type="primary"):
    if user_input.strip():
        with st.spinner("Running model..."):
            model = load_model()
            result = model(user_input)[0]

        col1, col2, col3 = st.columns(3)
        sentiment = result["label"]
        confidence = result["score"]

        with col1:
            emoji = "😊" if sentiment == "POSITIVE" else "😞"
            st.metric("Sentiment", f"{emoji} {sentiment}")
        with col2:
            st.metric("Confidence", f"{confidence:.1%}")
        with col3:
            st.metric("Score", f"{confidence:.4f}")

        # Gauge chart
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=confidence * 100,
            title={"text": f"{sentiment} Confidence"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#00cc44" if sentiment == "POSITIVE" else "#ff4444"},
                "steps": [
                    {"range": [0, 50], "color": "#fff0f0"},
                    {"range": [50, 75], "color": "#fffbea"},
                    {"range": [75, 100], "color": "#f0fff4"},
                ]
            }
        ))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("Please enter some text first.")

st.divider()

# ─── Batch Analysis ───────────────────────────
st.subheader("📊 Batch Analysis (Multiple Texts)")

sample_data = """I absolutely love this product!
The service was terrible and slow.
Not sure how I feel about this update.
Best day ever! Everything went perfectly.
Disappointed with the results. Expected more."""

batch_input = st.text_area("Enter one text per line:", value=sample_data, height=150)

if st.button("Analyze Batch", type="primary"):
    texts = [t.strip() for t in batch_input.split("\n") if t.strip()]
    if texts:
        with st.spinner(f"Analyzing {len(texts)} texts..."):
            model = load_model()
            results = model(texts)
            df = pd.DataFrame({
                "Text": texts,
                "Sentiment": [r["label"] for r in results],
                "Confidence": [round(r["score"], 4) for r in results]
            })

        st.dataframe(df, use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            counts = df["Sentiment"].value_counts()
            fig = px.pie(values=counts.values, names=counts.index,
                        title="Sentiment Distribution",
                        color_discrete_map={"POSITIVE": "#00cc44", "NEGATIVE": "#ff4444"})
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig2 = px.bar(df, x=df.index, y="Confidence", color="Sentiment",
                         title="Confidence by Text",
                         color_discrete_map={"POSITIVE": "#00cc44", "NEGATIVE": "#ff4444"})
            st.plotly_chart(fig2, use_container_width=True)

        csv = df.to_csv(index=False)
        st.download_button("⬇️ Download Results as CSV", csv, "sentiment_results.csv", "text/csv")

st.divider()
st.caption("Built with 🤖 HuggingFace Transformers + Streamlit | Data Scientist Portfolio Project")
