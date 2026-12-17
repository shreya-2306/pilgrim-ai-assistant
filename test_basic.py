import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from utils import kb  # noqa: E402
from utils.nlp import add_sentiment, label_sentiment  # noqa: E402
from utils.workflow import _parse_json, _rules  # noqa: E402


def test_kb_finds_sunscreen():
    results = kb.search("sunscreen for sun damage", k=3)
    assert results and any("Sunscreen" in r["title"] for r in results)


def test_kb_finds_faq():
    results = kb.search("what is your return policy", k=3, doc_type="faq")
    assert results and "return" in results[0]["title"].lower()


def test_sentiment_uses_rating_first():
    assert label_sentiment("whatever", 5) == "Positive"
    assert label_sentiment("whatever", 1) == "Negative"


def test_sentiment_lexicon_fallback():
    assert label_sentiment("terrible packaging, it leaked") == "Negative"
    assert label_sentiment("love it, great results") == "Positive"


def test_add_sentiment_column():
    df = add_sentiment(pd.DataFrame({"review": ["love it", "worst ever"], "rating": [5, 1]}), "review", "rating")
    assert list(df.sentiment) == ["Positive", "Negative"]


def test_rules_classifier():
    assert _rules("Where is my order, tracking please")["category"] == "Order Status"
    assert _rules("The bottle leaked and was damaged")["priority"] == "High"


def test_json_parser_handles_code_fences():
    assert _parse_json('```json\n{"category": "Other"}\n```')["category"] == "Other"
