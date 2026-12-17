"""Lightweight NLP helpers for review analysis (no heavy models needed)."""
import re
from collections import Counter

import pandas as pd

POSITIVE = {
    "love", "loved", "great", "amazing", "good", "best", "excellent", "glow", "glowing",
    "smooth", "soft", "hydrated", "hydrating", "worth", "perfect", "happy", "recommend",
    "effective", "results", "fresh", "lightweight", "nourishing", "improved", "brighter",
    "fast", "quick", "nice", "lovely", "helpful", "gentle", "refreshing", "works",
}
NEGATIVE = {
    "bad", "worst", "terrible", "awful", "disappointed", "irritation", "irritated", "rash",
    "breakout", "breakouts", "pimples", "sticky", "greasy", "leaked", "leak", "broken",
    "damaged", "late", "delayed", "expensive", "overpriced", "smell", "stinks", "burning",
    "itchy", "useless", "waste", "fake", "dry", "poor", "refund", "cheap", "stings",
}
ASPECTS = {
    "Packaging": ["packaging", "package", "bottle", "pump", "box", "leak", "leaked", "broken", "damaged", "seal"],
    "Delivery": ["delivery", "delivered", "shipping", "courier", "late", "delayed", "arrived", "dispatch"],
    "Fragrance": ["smell", "fragrance", "scent", "odour", "odor", "stinks"],
    "Price / Value": ["price", "expensive", "overpriced", "worth", "value", "cheap", "costly", "money"],
    "Texture": ["texture", "sticky", "greasy", "lightweight", "smooth", "thick", "creamy", "absorbs"],
    "Results": ["results", "glow", "brighter", "improved", "works", "effective", "dark", "spots", "acne", "pimples"],
    "Skin Reaction": ["irritation", "irritated", "rash", "breakout", "breakouts", "burning", "itchy", "stings", "allergic"],
}
STOPWORDS = set(
    "the a an and or but is are was were it this that for with on in of to my i me have has had be as at "
    "so very too just not no you your its it's i'm product using used use bought been after before than "
    "from they them their one get got also really will would can could".split()
)


def _tokens(text: str):
    return re.findall(r"[a-z']+", str(text).lower())


def lexicon_score(text: str) -> int:
    toks = _tokens(text)
    return sum(t in POSITIVE for t in toks) - sum(t in NEGATIVE for t in toks)


def label_sentiment(text: str, rating=None) -> str:
    """Positive / Neutral / Negative. Uses the star rating when available,
    otherwise falls back to a word-list score."""
    if rating is not None and not pd.isna(rating):
        if rating >= 4:
            return "Positive"
        if rating <= 2:
            return "Negative"
    score = lexicon_score(text)
    if score > 0:
        return "Positive"
    if score < 0:
        return "Negative"
    return "Neutral"


def add_sentiment(df: pd.DataFrame, text_col: str, rating_col: str = None) -> pd.DataFrame:
    df = df.copy()
    ratings = df[rating_col] if rating_col else [None] * len(df)
    df["sentiment"] = [label_sentiment(t, r) for t, r in zip(df[text_col], ratings)]
    return df


def aspect_table(df: pd.DataFrame, text_col: str) -> pd.DataFrame:
    """Count how often each aspect (packaging, delivery...) appears per sentiment."""
    rows = []
    for aspect, words in ASPECTS.items():
        for _, r in df.iterrows():
            toks = set(_tokens(r[text_col]))
            if toks & set(words):
                rows.append({"aspect": aspect, "sentiment": r["sentiment"]})
    if not rows:
        return pd.DataFrame(columns=["aspect", "sentiment", "count"])
    return pd.DataFrame(rows).groupby(["aspect", "sentiment"]).size().reset_index(name="count")


def top_words(texts, n=15):
    c = Counter(t for text in texts for t in _tokens(text) if t not in STOPWORDS and len(t) > 2)
    return pd.DataFrame(c.most_common(n), columns=["word", "count"])
