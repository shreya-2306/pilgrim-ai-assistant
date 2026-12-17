"""Product knowledge search (a tiny RAG retriever).

We index the product catalogue + FAQ with TF-IDF and cosine similarity.
It needs no GPU and no extra API. To upgrade later, replace `search()` with
embeddings stored in FAISS or ChromaDB - the rest of the app stays the same.
"""
from functools import lru_cache
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA = Path(__file__).resolve().parent.parent / "data"


@lru_cache(maxsize=1)
def load_products() -> pd.DataFrame:
    return pd.read_csv(DATA / "products.csv")


@lru_cache(maxsize=1)
def _build_index():
    products = load_products()
    faqs = pd.read_csv(DATA / "faqs.csv")
    docs = []
    for _, r in products.iterrows():
        text = (f"{r['name']} {r['category']} for {r['skin_type']} skin. Concerns: {r['concern']}. "
                f"Key ingredients: {r['key_ingredients']}. {r['description']}")
        docs.append({"type": "product", "title": r["name"], "text": text, "row": r.to_dict()})
    for _, r in faqs.iterrows():
        docs.append({"type": "faq", "title": r["question"],
                     "text": f"{r['question']} {r['answer']}", "row": r.to_dict()})
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vec.fit_transform([d["text"] for d in docs])
    return docs, vec, matrix


def search(query: str, k: int = 4, doc_type: str = None):
    """Return the top-k most relevant knowledge entries for a query."""
    docs, vec, matrix = _build_index()
    scores = cosine_similarity(vec.transform([query]), matrix).ravel()
    ranked = scores.argsort()[::-1]
    out = []
    for i in ranked:
        if scores[i] <= 0:
            break
        if doc_type and docs[i]["type"] != doc_type:
            continue
        out.append({**docs[i], "score": float(scores[i])})
        if len(out) == k:
            break
    return out


def format_context(results) -> str:
    """Turn search results into text we paste into the LLM prompt."""
    lines = []
    for r in results:
        row = r["row"]
        if r["type"] == "product":
            lines.append(f"- PRODUCT: {row['name']} (Rs {row['price']}) | {row['category']} | "
                         f"skin: {row['skin_type']} | concerns: {row['concern']} | "
                         f"ingredients: {row['key_ingredients']} | {row['description']}")
        else:
            lines.append(f"- FAQ: Q: {row['question']} A: {row['answer']}")
    return "\n".join(lines)
