"""Deduplicate & group claims by semantic similarity.

Greedy single-pass clustering: each claim joins the first existing group whose
best member-similarity meets the threshold, otherwise it starts a new group.

Grouping NEVER discards a claim. Duplicate claims collapse into one group whose
source list grows; conflicting claims also land in a group (because they share
topic vocabulary) but every member is retained and attributed, and the group is
flagged so opposing viewpoints survive with attribution.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .extract import Claim
from .textutils import tokenize, build_idf, tfidf_vector, cosine

# crude polarity cues used only to FLAG (never to drop) conflicting groups
_ANTONYMS = [
    ("increase", "decrease"), ("increases", "decreases"), ("increased", "decreased"),
    ("higher", "lower"), ("rise", "fall"), ("rises", "falls"),
    ("improve", "worsen"), ("improves", "worsens"),
    ("boost", "reduce"), ("boosts", "reduces"),
    ("benefit", "harm"), ("benefits", "harms"),
    ("support", "oppose"), ("supports", "opposes"),
    ("grow", "shrink"), ("positive", "negative"),
    ("better", "worse"), ("safe", "dangerous"),
    ("effective", "ineffective"), ("cheaper", "expensive"),
    ("more", "less"),
]
_NEG = {"not", "no", "never", "without", "fails", "fail", "cannot", "doesn't", "don't", "isn't", "aren't"}


@dataclass
class ClaimGroup:
    id: str
    theme: str
    claims: list = field(default_factory=list)
    conflicting: bool = False

    @property
    def sources(self) -> list[str]:
        seen, out = set(), []
        for c in self.claims:
            if c.source not in seen:
                seen.add(c.source)
                out.append(c.source)
        return out


def _detect_conflict(claims: list[Claim]) -> bool:
    token_sets = [set(tokenize(c.text, keep_stop=True)) for c in claims]
    for i in range(len(token_sets)):
        for j in range(i + 1, len(token_sets)):
            a, b = token_sets[i], token_sets[j]
            for x, y in _ANTONYMS:
                if (x in a and y in b) or (y in a and x in b):
                    return True
            if bool(a & _NEG) != bool(b & _NEG):   # one negates, the other doesn't
                return True
    return False


def _dense_cosine(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def group_claims(claims: list[Claim], threshold: float = 0.5, embedder=None) -> list[ClaimGroup]:
    """Cluster claims; returns groups with sources tracked and conflicts flagged."""
    if not claims:
        return []

    # Choose vector space: LLM embeddings if available, else pure-Python TF-IDF.
    vecs = None
    if embedder is not None and getattr(embedder, "available", False):
        try:
            vecs = embedder.embed([c.text for c in claims])
            sim = _dense_cosine
        except Exception:
            vecs = None
    if vecs is None:
        toks = [tokenize(c.text) for c in claims]
        idf = build_idf(toks)
        vecs = [tfidf_vector(t, idf) for t in toks]
        sim = cosine

    groups: list[ClaimGroup] = []
    group_vecs: list[list] = []
    for c, v in zip(claims, vecs):
        best_idx, best_sim = None, 0.0
        for idx, members in enumerate(group_vecs):
            s = max(sim(v, mv) for mv in members)
            if s > best_sim:
                best_sim, best_idx = s, idx
        if best_idx is not None and best_sim >= threshold:
            groups[best_idx].claims.append(c)
            group_vecs[best_idx].append(v)
        else:
            groups.append(ClaimGroup(id=f"g{len(groups)}", theme=c.text, claims=[c]))
            group_vecs.append([v])

    for g in groups:
        g.conflicting = _detect_conflict(g.claims)
        g.theme = max(g.claims, key=lambda c: c.confidence).text  # most confident = label
    return groups
