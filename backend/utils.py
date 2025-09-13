# backend/utils.py
import logging
import re
from typing import List

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("mediscan")

def normalize_text(s: str) -> str:
    """Light normalization for queries and OCR text."""
    if s is None:
        return ""
    # remove extra whitespace, unify spaces, keep punctuation minimal
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    return s

def join_texts(texts: List[str], sep: str = " | ") -> str:
    """Join multiple text sources (user text + OCR text) into a single query string."""
    texts = [normalize_text(t) for t in texts if t and t.strip()]
    return sep.join(texts)
