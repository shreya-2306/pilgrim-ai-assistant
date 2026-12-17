"""Module 1 - AI Beauty Advisor: chat + product recommendations + FAQ answers (RAG)."""
import streamlit as st

from utils import kb
from utils.llm import LLMUnavailable, ask_llm, is_live

SYSTEM_PROMPT = """You are "Pilgrim Beauty Advisor", a friendly skincare and haircare assistant for an Indian D2C beauty brand.

Rules:
1. Recommend ONLY products listed in the CONTEXT. Never invent products, prices or claims.
2. Use the customer's skin type, concern and budget to pick 1-3 products and explain WHY in one line each.
3. Give a short routine tip (morning/night) when relevant.
4. If the question is not answered by the context, say you are not sure and suggest contacting support.
5. Never diagnose medical conditions. For rashes, severe acne or allergic reactions, suggest a dermatologist.
6. Keep answers under 150 words, warm and simple. Use Rs for prices."""

SAMPLES = [
    "I have oily skin with acne marks. What should I use?",
    "Can I use vitamin C and retinol together?",
    "Suggest a routine for dry sensitive skin under Rs 1500",
    "What is your return policy?",
]


def _demo_answer(results) -> str:
    """Used when there is no API key: answer straight from retrieved knowledge."""
    products = [r for r in results if r["type"] == "product"][:3]
    faqs = [r for r in results if r["type"] == "faq"][:1]
    parts = ["*(Demo mode - add a Gemini API key for full AI answers.)*"]
    if faqs:
        parts.append(f"**{faqs[0]['row']['question']}**\n\n{faqs[0]['row']['answer']}")
    if products:
        parts.append("Based on your question, these products match best:")
        for r in products:
            p = r["row"]
            parts.append(f"- **{p['name']}** (Rs {p['price']}) - {p['description']}")
    if not products and not faqs:
        parts.append("I could not find a match. Try mentioning your skin type and concern.")
    return "\n\n".join(parts)


def _build_prompt(history, question, profile, context) -> str:
    convo = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in history[-6:])
    return f"""CONTEXT (the only knowledge you may use):
{context}

CUSTOMER PROFILE: {profile}

CONVERSATION SO FAR:
{convo}

CUSTOMER QUESTION: {question}

Answer as the Pilgrim Beauty Advisor."""


def render():
    st.header("AI Beauty Advisor")
    st.caption("LLM + prompt engineering + product-knowledge search (RAG)")

    c1, c2, c3 = st.columns(3)
    skin = c1.selectbox("Skin / hair type", ["Not sure", "Oily", "Dry", "Combination", "Sensitive", "Normal"])
    concern = c2.selectbox("Main concern", ["Not sure", "Acne", "Dark spots / pigmentation", "Dullness",
                                            "Dryness", "Fine lines", "Dark circles", "Hair fall", "Frizz"])
    budget = c3.slider("Budget (Rs)", 200, 3000, 1500, step=100)
    profile = f"skin type: {skin}; concern: {concern}; budget: Rs {budget}"

    if "chat" not in st.session_state:
        st.session_state.chat = []

    st.write("**Try a sample question:**")
    cols = st.columns(len(SAMPLES))
    for col, q in zip(cols, SAMPLES):
        if col.button(q, width="stretch"):
            st.session_state.pending = q

    for m in st.session_state.chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    question = st.chat_input("Ask about products, routines, delivery, returns...")
    if st.session_state.get("pending"):
        question = st.session_state.pop("pending")

    if question:
        with st.chat_message("user"):
            st.markdown(question)
        search_query = question if skin == "Not sure" and concern == "Not sure" else f"{question} {skin} {concern}"
        results = kb.search(search_query, k=5)
        context = kb.format_context(results)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Thinking..."):
                    answer, latency = ask_llm(
                        _build_prompt(st.session_state.chat, question, profile, context),
                        system=SYSTEM_PROMPT, temperature=0.5)
                st.markdown(answer)
                st.caption(f"Answered in {latency:.1f}s using retrieved product knowledge")
            except LLMUnavailable as exc:
                answer = _demo_answer(results)
                st.markdown(answer)
                if is_live():
                    st.warning(str(exc))
            with st.expander("Knowledge used to answer (RAG sources)"):
                for r in results:
                    label = "Product" if r["type"] == "product" else "FAQ"
                    st.write(f"**[{label}]** {r['title']}  -  similarity {r['score']:.2f}")

        st.session_state.chat.append({"role": "user", "content": question})
        st.session_state.chat.append({"role": "assistant", "content": answer})

    if st.session_state.chat and st.button("Clear chat"):
        st.session_state.chat = []
        st.rerun()
