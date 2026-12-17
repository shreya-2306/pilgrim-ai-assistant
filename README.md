# ✨ Pilgrim AI Business Assistant

An AI-powered Streamlit app built as a portfolio project for an **AI Intern** role at a D2C beauty brand.
It shows prompt engineering, RAG, NLP, data analysis, workflow automation and LLM comparison in one place.

> All product, review and sales data in this repo is **synthetic sample data** created for the demo.

## Modules

| # | Module | What it does | Skills shown |
|---|--------|--------------|--------------|
| 1 | **AI Beauty Advisor** | Chat that recommends products and answers FAQs using only retrieved product knowledge | LLM, prompt engineering, RAG (TF-IDF retrieval) |
| 2 | **Review Analyzer** | Upload CSV/Excel reviews, detect sentiment + aspects, generate an AI insights report | NLP, pandas, Plotly |
| 3 | **Workflow Automation** | Classifies support queries, sets priority, drafts replies, stores tickets in SQLite, batch mode | AI agent pattern, JSON output parsing, SQLite |
| 4 | **Business Insights** | Cleans sales data, interactive dashboard, LLM-written executive report | pandas, Plotly, LLM summarisation |
| + | **benchmark.py** | Compares Gemini / ChatGPT / Claude on accuracy and latency | LLM evaluation |

The app runs in **demo mode without an API key** (rule-based fallbacks), and switches to full AI when a Gemini key is set.

## Run it locally

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env            # Mac/Linux: cp .env.example .env  -> then paste your Gemini key
streamlit run app.py
```

Get a free Gemini key at https://aistudio.google.com/apikey

Run tests: `pytest`

## Project structure

```
app.py                 main app + navigation
modules/               one file per module (advisor, reviews, automation, insights)
utils/llm.py           Gemini wrapper (swap provider here)
utils/kb.py            product knowledge search (RAG retriever)
utils/nlp.py           sentiment + aspect detection
utils/workflow.py      query classification + reply drafting
utils/db.py            SQLite ticket storage
data/                  synthetic products, FAQs, reviews, sales
benchmark.py           LLM comparison script
tests/                 pytest tests
```

## Design decisions (good interview answers)

- **Hallucination control:** the advisor is told to recommend only products found in retrieved context, and shows its sources.
- **Graceful degradation:** every LLM call can fail (no key, quota, network); each module falls back to rules so the app never crashes.
- **Structured output:** the automation module asks the LLM for JSON, strips code fences, validates the category, and falls back if parsing fails.
- **Provider-agnostic:** all LLM calls go through `utils/llm.py`; `benchmark.py` evaluates alternatives.
- **TF-IDF vs embeddings:** TF-IDF keeps the demo dependency-light. To upgrade, embed documents with Gemini embeddings and store them in FAISS/ChromaDB, replacing only `kb.search()`.

## n8n workflow idea (Module 3)

Wrap `process_and_store()` in a FastAPI endpoint, then in n8n:
`Gmail / WhatsApp trigger -> HTTP Request (your API) -> IF priority == High -> Slack alert -> Google Sheets append`.

## Deploy (free)

Push to GitHub, then deploy on Streamlit Community Cloud (share.streamlit.io). Add `GEMINI_API_KEY` under *Settings -> Secrets*.

## Ideas to extend

Embeddings + ChromaDB, LangChain agent with tools, multilingual (Hindi) support, authentication, evaluation set for the advisor.
