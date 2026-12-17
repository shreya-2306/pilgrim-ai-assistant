"""Thin wrapper around the Gemini API.

Every module calls `ask_llm()`. If you later want to swap Gemini for another
provider, this is the only file you need to change (see benchmark.py for a
side-by-side comparison of providers).
"""
import os
import time

from dotenv import load_dotenv

load_dotenv()

DEFAULT_MODEL = "gemini-3.5-flash-lite"


class LLMUnavailable(Exception):
    """Raised when no API key is set or the API call fails."""


def get_model() -> str:
    return os.getenv("GEMINI_MODEL", DEFAULT_MODEL)


def get_api_key():
    key = os.getenv("GEMINI_API_KEY")
    if key:
        return key
    try:  # Streamlit Cloud stores secrets here
        import streamlit as st

        return st.secrets.get("GEMINI_API_KEY")
    except Exception:
        return None


def is_live() -> bool:
    """True if an API key is available (otherwise the app runs in demo mode)."""
    return bool(get_api_key())


def ask_llm(prompt: str, system: str = None, temperature: float = 0.4):
    """Send a prompt to Gemini. Returns (text, latency_seconds).

    Raises LLMUnavailable so callers can fall back gracefully.
    """
    key = get_api_key()
    if not key:
        raise LLMUnavailable("No GEMINI_API_KEY found - running in demo mode.")
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=key)
        start = time.perf_counter()
        response = client.models.generate_content(
            model=get_model(),
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system, temperature=temperature
            ),
        )
        latency = time.perf_counter() - start
        text = (response.text or "").strip()
        if not text:
            raise LLMUnavailable("The model returned an empty response.")
        return text, latency
    except LLMUnavailable:
        raise
    except Exception as exc:  # network error, bad key, quota, etc.
        raise LLMUnavailable(f"Gemini API error: {exc}") from exc
