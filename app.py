"""Pilgrim AI Business Assistant - main Streamlit app.

Run with:  streamlit run app.py
"""
import streamlit as st

from modules import advisor, automation, insights, reviews
from utils.llm import get_model, is_live

st.set_page_config(page_title="Pilgrim AI Business Assistant", page_icon="✨", layout="wide")


def home():
    st.title("✨ Pilgrim AI Business Assistant")
    st.write("An AI-powered toolkit for a D2C beauty brand: talk to customers, understand feedback, "
             "automate support and turn sales data into decisions.")
    cols = st.columns(2)
    cards = [
        ("💬 AI Beauty Advisor", "LLM + prompt engineering + RAG",
         "Chat that recommends products and answers FAQs using only the product knowledge base."),
        ("📝 Review Analyzer", "NLP + data analysis",
         "Upload reviews, detect sentiment and aspects (packaging, delivery...), generate an insights report."),
        ("⚙️ Workflow Automation", "Python + AI agent pattern",
         "Classify support queries, set priority, draft replies and store tickets in SQLite."),
        ("📊 Business Insights", "Pandas + Plotly + LLM",
         "Clean sales data, explore interactive dashboards and generate an executive report."),
    ]
    for i, (title, tech, desc) in enumerate(cards):
        with cols[i % 2].container(border=True):
            st.subheader(title)
            st.caption(tech)
            st.write(desc)
    st.info("Use the sidebar to open a module. All sample data is synthetic and created for this demo.")


PAGES = {
    "🏠 Home": home,
    "💬 AI Beauty Advisor": advisor.render,
    "📝 Review Analyzer": reviews.render,
    "⚙️ Workflow Automation": automation.render,
    "📊 Business Insights": insights.render,
}

with st.sidebar:
    st.title("Pilgrim AI")
    page = st.radio("Navigate", list(PAGES), label_visibility="collapsed")
    st.caption("Portfolio demo with sample data. Not affiliated with any brand.")
    st.divider()
    if is_live():
        st.success(f"Gemini connected\n\nModel: `{get_model()}`")
    else:
        st.warning("Demo mode: no API key found.\n\nAdd `GEMINI_API_KEY` to a `.env` file for full AI features.")

PAGES[page]()
