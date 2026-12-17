"""Module 3 - AI Workflow Automation: triage + auto-reply + ticket storage."""
import pandas as pd
import plotly.express as px
import streamlit as st

from utils import db
from utils.workflow import process_and_store

EXAMPLES = [
    "Where is my order? It was supposed to arrive 3 days ago.",
    "The bottle leaked and the serum box was damaged. I want a refund.",
    "Which sunscreen is good for oily skin?",
    "I got a rash after using the retinol serum, what should I do?",
]


def render():
    st.header("AI Workflow Automation")
    st.caption("Python + AI agent pattern: classify -> prioritise -> draft reply -> store -> report")

    tab1, tab2, tab3 = st.tabs(["Single query", "Batch (CSV)", "Ticket log & analytics"])

    with tab1:
        choice = st.selectbox("Pick an example or write your own", ["(write my own)"] + EXAMPLES)
        message = st.text_area("Customer message", value="" if choice == "(write my own)" else choice, height=100)
        if st.button("Process query", type="primary") and message.strip():
            with st.spinner("Triaging..."):
                res = process_and_store(message.strip())
            a, b, c = st.columns(3)
            a.metric("Category", res["category"])
            b.metric("Priority", res["priority"])
            c.metric("Sentiment", res["sentiment"])
            st.text_area("Suggested reply (edit before sending)", res["reply"], height=130)
            st.caption(f"Classified by: {'LLM (Gemini)' if res['source'] == 'llm' else 'keyword rules (demo / fallback)'} - saved to database")

    with tab2:
        st.write("Upload a CSV with a column named **message** to triage many queries at once.")
        st.download_button("Sample CSV", pd.DataFrame({"message": EXAMPLES}).to_csv(index=False),
                           file_name="sample_queries.csv")
        file = st.file_uploader("Queries CSV", type=["csv"])
        if file:
            try:
                df = pd.read_csv(file)
            except Exception:
                st.error("Could not read this file. Please upload a valid UTF-8 CSV.")
                df = pd.DataFrame({"message": []})
            if "message" not in df.columns:
                st.error("The CSV needs a column called 'message'.")
            elif df["message"].dropna().empty:
                st.info("There are no messages to process.")
            else:
                if st.button("Process all", type="primary"):
                    out = []
                    bar = st.progress(0.0)
                    msgs = df["message"].dropna().astype(str).tolist()[:50]
                    for i, m in enumerate(msgs):
                        r = process_and_store(m)
                        out.append({"message": m, **{k: r[k] for k in ("category", "priority", "sentiment", "reply")}})
                        bar.progress((i + 1) / len(msgs))
                    res_df = pd.DataFrame(out)
                    st.success(f"Processed {len(res_df)} queries (max 50 per run).")
                    st.dataframe(res_df, width="stretch")
                    st.download_button("Download results", res_df.to_csv(index=False), file_name="triaged_queries.csv")

    with tab3:
        st.caption("Public demo: this log is shared by all visitors, so do not enter personal details.")
        tickets = db.load_tickets()
        if tickets.empty:
            st.info("No tickets yet. Process a query in the first tab.")
        else:
            c1, c2 = st.columns(2)
            c1.plotly_chart(px.histogram(tickets, x="category", color="priority", title="Tickets by category"),
                            width="stretch")
            c2.plotly_chart(px.pie(tickets, names="sentiment", title="Customer sentiment", hole=0.45),
                            width="stretch")
            st.dataframe(tickets, width="stretch", hide_index=True)
            if st.button("Clear ticket log"):
                db.clear_tickets()
                st.rerun()

    with st.expander("How could this connect to n8n?"):
        st.markdown(
            "`process_and_store()` is a plain Python function. Wrap it in a small API (e.g. FastAPI) and call it from an "
            "**n8n HTTP Request node**: *Gmail/WhatsApp trigger -> HTTP Request (this API) -> IF priority = High -> "
            "Slack alert / Google Sheet row*. See the README for the workflow outline."
        )
