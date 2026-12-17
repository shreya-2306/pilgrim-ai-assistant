"""Module 2 - Customer Review Analyzer: sentiment, aspects, themes and AI summary."""
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from utils.llm import LLMUnavailable, ask_llm, is_live
from utils.nlp import add_sentiment, aspect_table, top_words

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "reviews.csv"
COLORS = {"Positive": "#2E9E6B", "Neutral": "#9AA0A6", "Negative": "#D64545"}

SYSTEM = "You are a senior customer-insights analyst for a beauty brand. Be specific, concise and actionable."


def _llm_summary(df: pd.DataFrame, text_col: str) -> str:
    pos = df[df.sentiment == "Positive"][text_col].head(30).tolist()
    neg = df[df.sentiment == "Negative"][text_col].head(30).tolist()
    prompt = f"""Analyse these customer reviews.

POSITIVE SAMPLE:
{chr(10).join('- ' + t for t in pos)}

NEGATIVE SAMPLE:
{chr(10).join('- ' + t for t in neg)}

Write a short report in Markdown with exactly these sections:
### What customers love (3 bullets)
### Top complaints (3 bullets, most frequent first)
### Recommended actions (3 concrete actions for product, packaging, logistics or marketing teams)"""
    text, _ = ask_llm(prompt, system=SYSTEM, temperature=0.3)
    return text


def _rule_summary(df: pd.DataFrame, text_col: str) -> str:
    pos_words = ", ".join(top_words(df[df.sentiment == "Positive"][text_col], 6)["word"])
    neg_words = ", ".join(top_words(df[df.sentiment == "Negative"][text_col], 6)["word"])
    return (f"*(Demo mode summary - add a Gemini key for a full AI report.)*\n\n"
            f"**Customers praise:** {pos_words or 'n/a'}\n\n**Customers complain about:** {neg_words or 'n/a'}")


def render():
    st.header("Customer Review Analyzer")
    st.caption("NLP + data analysis + LLM insight generation")

    source = st.radio("Data source", ["Use sample reviews", "Upload CSV / Excel"], horizontal=True)
    if source == "Upload CSV / Excel":
        file = st.file_uploader("Upload a file with a review text column (optional: rating, product, date)",
                                type=["csv", "xlsx"])
        if not file:
            st.info("Upload a file, or switch to the sample data.")
            return
        try:
            df = pd.read_csv(file) if file.name.lower().endswith(".csv") else pd.read_excel(file)
        except Exception:
            st.error("Could not read this file. Please upload a valid UTF-8 CSV or .xlsx file.")
            return
    else:
        df = pd.read_csv(SAMPLE)

    df.columns = [str(c) for c in df.columns]
    if df.empty:
        st.error("This file has no rows.")
        return
    lower = {c.lower(): c for c in df.columns}
    text_candidates = [c for c in df.columns if pd.api.types.is_string_dtype(df[c])]
    default_text = lower.get("review") or lower.get("review_text") or (text_candidates[0] if text_candidates else df.columns[0])
    c1, c2 = st.columns(2)
    text_col = c1.selectbox("Review text column", df.columns, index=list(df.columns).index(default_text))
    rating_options = ["(none)"] + list(df.columns)
    default_rating = rating_options.index(lower["rating"]) if "rating" in lower else 0
    rating_col = c2.selectbox("Rating column (optional)", rating_options, index=default_rating)

    if rating_col == text_col:
        st.error("Review text and rating must be different columns.")
        return
    df = df.dropna(subset=[text_col]).copy()
    df[text_col] = df[text_col].astype(str)
    if df.empty:
        st.error("The selected review column is empty.")
        return
    if rating_col != "(none)":
        df[rating_col] = pd.to_numeric(df[rating_col], errors="coerce")
    df = add_sentiment(df, text_col, None if rating_col == "(none)" else rating_col)

    total = len(df)
    counts = df.sentiment.value_counts()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Reviews analysed", total)
    m2.metric("Positive", f"{counts.get('Positive', 0) / total:.0%}")
    m3.metric("Negative", f"{counts.get('Negative', 0) / total:.0%}")
    if rating_col != "(none)":
        m4.metric("Average rating", f"{df[rating_col].mean():.2f} / 5")

    left, right = st.columns(2)
    pie = px.pie(df, names="sentiment", color="sentiment", color_discrete_map=COLORS,
                 hole=0.45, title="Sentiment split")
    left.plotly_chart(pie, width="stretch")
    aspects = aspect_table(df, text_col)
    if not aspects.empty:
        bar = px.bar(aspects, x="aspect", y="count", color="sentiment", color_discrete_map=COLORS,
                     title="What customers talk about (aspects)")
        right.plotly_chart(bar, width="stretch")

    if "product" in lower:
        pcol = lower["product"]
        by_prod = (df.assign(neg=(df.sentiment == "Negative"))
                   .groupby(pcol).agg(reviews=(text_col, "count"), negative_share=("neg", "mean"))
                   .query("reviews >= 3").sort_values("negative_share", ascending=False).head(8).reset_index())
        if not by_prod.empty:
            fig = px.bar(by_prod, x="negative_share", y=pcol, orientation="h",
                         title="Products with the highest share of negative reviews",
                         labels={"negative_share": "Negative share", pcol: ""})
            fig.update_layout(yaxis={"categoryorder": "total ascending"}, xaxis_tickformat=".0%")
            st.plotly_chart(fig, width="stretch")

    w1, w2 = st.columns(2)
    w1.subheader("Top words in positive reviews")
    w1.dataframe(top_words(df[df.sentiment == "Positive"][text_col]), hide_index=True, width="stretch")
    w2.subheader("Top words in negative reviews")
    w2.dataframe(top_words(df[df.sentiment == "Negative"][text_col]), hide_index=True, width="stretch")

    st.subheader("AI-generated insights")
    if st.button("Generate insights report", type="primary"):
        try:
            with st.spinner("Analysing reviews with the LLM..."):
                report = _llm_summary(df, text_col)
        except LLMUnavailable as exc:
            report = _rule_summary(df, text_col)
            if is_live():
                st.warning(str(exc))
        st.markdown(report)
        st.download_button("Download report (.md)", report, file_name="review_insights.md")

    with st.expander("See labelled reviews"):
        st.dataframe(df, width="stretch")
        st.download_button("Download labelled data (.csv)", df.to_csv(index=False), file_name="reviews_labelled.csv")
