"""Phase 8 - LLM experimentation: compare Gemini, ChatGPT and Claude.

Usage:
    python benchmark.py

Set whichever keys you have in .env (GEMINI_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY).
Providers without a key are skipped. Results are printed and saved to benchmark_results.csv.
Accuracy is checked on the classification task with known answers, latency is measured per call.
Cost: multiply token counts by each provider's current price list (see their pricing pages).
"""
import os
import time

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

# (customer message, correct category) - a mini evaluation set
TESTS = [
    ("Where is my order? It has not arrived.", "Order Status"),
    ("I want my money back, the product was wrong.", "Refund / Return"),
    ("Which serum is good for dark spots?", "Product Inquiry"),
    ("I got a rash after using your cream.", "Skin Concern"),
    ("The bottle was broken and leaking, worst experience.", "Complaint"),
    ("Can you track my parcel please?", "Order Status"),
    ("How do I return an item?", "Refund / Return"),
    ("My acne is getting worse, what should I do?", "Skin Concern"),
]
CATS = ["Order Status", "Refund / Return", "Product Inquiry", "Skin Concern", "Complaint", "Other"]


def prompt_for(msg: str) -> str:
    return (f"Classify this customer message into exactly one of {CATS}. "
            f"Reply with the category name only.\nMessage: {msg}")


def call_gemini(prompt):
    from google import genai
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    r = client.models.generate_content(model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"), contents=prompt)
    usage = getattr(r, "usage_metadata", None)
    return r.text, getattr(usage, "prompt_token_count", 0) or 0, getattr(usage, "candidates_token_count", 0) or 0


def call_openai(prompt):
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    r = client.chat.completions.create(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                                       messages=[{"role": "user", "content": prompt}])
    return r.choices[0].message.content, r.usage.prompt_tokens, r.usage.completion_tokens


def call_claude(prompt):
    import anthropic
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    r = client.messages.create(model=os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5"), max_tokens=30,
                               messages=[{"role": "user", "content": prompt}])
    return r.content[0].text, r.usage.input_tokens, r.usage.output_tokens


PROVIDERS = {
    "Gemini": ("GEMINI_API_KEY", call_gemini),
    "ChatGPT": ("OPENAI_API_KEY", call_openai),
    "Claude": ("ANTHROPIC_API_KEY", call_claude),
}


def main():
    rows = []
    for name, (env, fn) in PROVIDERS.items():
        if not os.getenv(env):
            print(f"Skipping {name}: {env} not set")
            continue
        correct, latencies, tin, tout = 0, [], 0, 0
        for msg, truth in TESTS:
            start = time.perf_counter()
            try:
                text, i, o = fn(prompt_for(msg))
            except Exception as exc:
                print(f"{name} failed: {exc}")
                break
            latencies.append(time.perf_counter() - start)
            tin, tout = tin + i, tout + o
            correct += truth.lower() in text.strip().lower()
        if latencies:
            rows.append({"provider": name, "accuracy": correct / len(TESTS),
                         "avg_latency_s": round(sum(latencies) / len(latencies), 2),
                         "input_tokens": tin, "output_tokens": tout})
    if not rows:
        print("No provider ran. Add at least one API key to .env")
        return
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv("benchmark_results.csv", index=False)
    print("Saved benchmark_results.csv")


if __name__ == "__main__":
    main()
