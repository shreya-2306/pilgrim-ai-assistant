"""Customer-support automation: classify a query and draft a reply.

Pipeline:  message -> (LLM: category + priority + sentiment + reply as JSON)
                   -> fallback to keyword rules if the LLM is unavailable
                   -> save to SQLite.
"""
import json
import re

from utils import db
from utils.llm import LLMUnavailable, ask_llm

CATEGORIES = ["Order Status", "Refund / Return", "Product Inquiry", "Skin Concern", "Complaint", "Other"]

RULES = {
    "Order Status": ["where is my order", "track", "tracking", "delivery", "shipped", "not arrived", "when will"],
    "Refund / Return": ["refund", "return", "exchange", "money back", "cancel"],
    "Skin Concern": ["acne", "pimple", "rash", "irritation", "pigmentation", "dark spot", "dry skin", "oily", "sensitive"],
    "Complaint": ["damaged", "broken", "leaked", "wrong item", "fake", "worst", "terrible", "disappointed", "defective"],
    "Product Inquiry": ["which", "recommend", "suitable", "ingredient", "how to use", "price", "available", "stock"],
}

TEMPLATES = {
    "Order Status": "Hi! Thanks for reaching out. Please share your order ID and we will check the latest tracking status for you right away.",
    "Refund / Return": "Hi! We are sorry it did not work out. Please share your order ID and a photo of the product, and our team will guide you through the return or refund process.",
    "Product Inquiry": "Hi! Happy to help. Could you tell us your skin type and main concern? We will suggest the best product for you.",
    "Skin Concern": "Hi! Thanks for sharing this. If you are experiencing irritation, please stop using the product and consult a dermatologist. Share your skin type and we can suggest gentle options.",
    "Complaint": "Hi! We are really sorry about this experience. Please share your order ID and a photo, and we will prioritise getting this resolved for you.",
    "Other": "Hi! Thanks for contacting us. A member of our team will get back to you shortly.",
}


def _rules(message: str) -> dict:
    low = message.lower()
    category = "Other"
    for cat in ["Complaint", "Refund / Return", "Order Status", "Skin Concern", "Product Inquiry"]:
        if any(k in low for k in RULES[cat]):
            category = cat
            break
    priority = "High" if category in ("Complaint", "Refund / Return") or any(
        w in low for w in ["urgent", "immediately", "worst", "rash", "allergic"]) else (
        "Medium" if category in ("Order Status", "Skin Concern") else "Low")
    sentiment = "Negative" if category in ("Complaint", "Refund / Return") else "Neutral"
    return {"category": category, "priority": priority, "sentiment": sentiment,
            "reply": TEMPLATES[category], "source": "rules"}


def _parse_json(text: str) -> dict:
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    return json.loads(match.group(0) if match else text)


SYSTEM = (
    "You are a customer-support triage assistant for an Indian beauty and skincare brand. "
    "Be polite, concise, empathetic. Never give medical diagnoses; suggest a dermatologist for reactions."
)


def classify_and_reply(message: str) -> dict:
    prompt = f"""Analyse this customer message and respond with ONLY a JSON object, no extra text.

Keys:
- "category": one of {CATEGORIES}
- "priority": one of ["High", "Medium", "Low"]
- "sentiment": one of ["Positive", "Neutral", "Negative"]
- "reply": a friendly draft reply (max 60 words) the support agent can send

Customer message: \"\"\"{message}\"\"\""""
    try:
        text, _ = ask_llm(prompt, system=SYSTEM, temperature=0.2)
        data = _parse_json(text)
        if not isinstance(data, dict):
            raise ValueError("Unexpected response format")
        if data.get("category") not in CATEGORIES:
            data["category"] = "Other"
        if data.get("priority") not in ("High", "Medium", "Low"):
            data["priority"] = "Medium"
        if data.get("sentiment") not in ("Positive", "Neutral", "Negative"):
            data["sentiment"] = "Neutral"
        if not isinstance(data.get("reply"), str) or not data["reply"].strip():
            data["reply"] = TEMPLATES[data["category"]]
        data["source"] = "llm"
        return data
    except (LLMUnavailable, ValueError, KeyError):
        return _rules(message)


def process_and_store(message: str) -> dict:
    result = classify_and_reply(message)
    db.save_ticket(message, result["category"], result["priority"],
                   result["sentiment"], result["reply"], result["source"])
    return result
