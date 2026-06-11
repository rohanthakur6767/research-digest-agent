"""Lightweight text utilities: tokenization, TF-IDF vectors, cosine similarity.

Deliberately pure-Python (stdlib only) so the offline pipeline carries no heavy
ML dependencies and runs anywhere a reviewer has Python installed.
"""
from __future__ import annotations

import math
import re
from collections import Counter

# words, allowing internal apostrophes (don't, employees')
_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")

STOPWORDS = set("""
a an the and or but if then else of to in on at by for with about against between into
through during before after above below from up down out off over under again further
is are was were be been being have has had do does did this that these those it its as
not no nor so than too very can will just dont don't should now also more most such only
own same other some any each few many they them their there here what which who whom whose
we you your our us i he she his her him me my mine ours yours theirs because while where when
how why all both per via etc into onto upon would could may might must shall
""".split())


def tokenize(text: str, keep_stop: bool = False) -> list[str]:
    """Lowercase word tokens. By default drops stopwords and 1-char tokens."""
    toks = _TOKEN.findall((text or "").lower())
    if keep_stop:
        return toks
    return [t for t in toks if t not in STOPWORDS and len(t) > 1]


def build_idf(docs_tokens: list[list[str]]) -> dict[str, float]:
    """Smoothed inverse document frequency over a list of tokenized docs."""
    n = len(docs_tokens) or 1
    df: Counter = Counter()
    for toks in docs_tokens:
        for w in set(toks):
            df[w] += 1
    return {w: math.log((n + 1) / (c + 1)) + 1.0 for w, c in df.items()}


def tfidf_vector(tokens: list[str], idf: dict[str, float]) -> dict[str, float]:
    """Sparse TF-IDF vector for one document (term frequency length-normalised)."""
    if not tokens:
        return {}
    tf = Counter(tokens)
    n = len(tokens)
    return {w: (c / n) * idf.get(w, 0.0) for w, c in tf.items()}


def cosine(a: dict[str, float], b: dict[str, float]) -> float:
    """Cosine similarity of two sparse vectors."""
    if not a or not b:
        return 0.0
    if len(a) > len(b):  # iterate the smaller dict
        a, b = b, a
    dot = sum(v * b.get(k, 0.0) for k, v in a.items())
    if dot == 0.0:
        return 0.0
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)
