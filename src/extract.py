"""Claim extraction.

Offline engine: TF-IDF sentence-salience picks the most informative sentences,
which become claims. Each claim's supporting quote IS the sentence it came from,
so every offline claim is grounded in the source text by construction.

LLM engine (optional, see llm.py): asks the model for atomic claims + verbatim
quotes, then verifies each quote actually occurs in the source before keeping it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from typing import Optional

from .ingest import Source
from .textutils import tokenize, build_idf, tfidf_vector

# split on sentence-ending punctuation followed by whitespace + a capital/quote/number
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[A-Z0-9])")
_MIN_WORDS = 6
_MAX_WORDS = 60


@dataclass
class Claim:
    id: str
    source: str
    source_title: Optional[str]
    text: str
    quote: str
    confidence: float

    def to_dict(self) -> dict:
        return asdict(self)


def split_sentences(text: str) -> list[str]:
    sents: list[str] = []
    for block in text.split("\n"):
        block = block.strip()
        if not block:
            continue
        for s in _SENT_SPLIT.split(block):
            s = s.strip()
            if s:
                sents.append(s)
    return sents


def _is_candidate(s: str) -> bool:
    words = s.split()
    if len(words) < _MIN_WORDS or len(words) > _MAX_WORDS:
        return False
    if s.rstrip().endswith("?"):          # questions are rarely standalone claims
        return False
    letters = sum(c.isalpha() for c in s)
    return letters >= max(10, len(s) * 0.5)


def extract_offline(source: Source, max_claims: int, source_index: int) -> list[Claim]:
    """Salience-rank sentences; the top ones become grounded claims."""
    sentences = [s for s in split_sentences(source.text) if _is_candidate(s)]
    if not sentences:
        return []
    toks = [tokenize(s) for s in sentences]
    idf = build_idf(toks)

    scored = []
    for i, t in enumerate(toks):
        score = sum(tfidf_vector(t, idf).values())
        scored.append((score, i))

    top = sorted(scored, key=lambda x: x[0], reverse=True)[:max_claims]
    top.sort(key=lambda x: x[1])                       # restore document order
    max_score = max((sc for sc, _ in top), default=1.0) or 1.0

    claims: list[Claim] = []
    seen_keys: set[str] = set()
    ci = 0
    for score, i in top:
        sentence = sentences[i]
        key = " ".join(tokenize(sentence))
        if not key or key in seen_keys:               # drop intra-source duplicates
            continue
        seen_keys.add(key)
        claims.append(Claim(
            id=f"s{source_index}-c{ci}",
            source=source.source,
            source_title=source.title,
            text=sentence,
            quote=sentence,
            confidence=round(min(1.0, score / max_score), 3),
        ))
        ci += 1
    return claims


def extract_claims(source: Source, max_claims: int, source_index: int, llm=None) -> list[Claim]:
    """Use the LLM engine when available, otherwise the offline engine.

    Any LLM error falls back to offline extraction so a run always completes.
    """
    if llm is not None and getattr(llm, "available", False):
        try:
            return llm.extract_claims(source, max_claims, source_index)
        except Exception:
            pass
    return extract_offline(source, max_claims, source_index)
