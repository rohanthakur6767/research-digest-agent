"""Optional LLM engine (OpenAI).

Activates only when OPENAI_API_KEY is set and the `openai` SDK is importable.
Provides grounded claim extraction and dense embeddings. Every model-produced
quote is verified against the source text; ungrounded claims are discarded so
the agent never surfaces invented evidence.
"""
from __future__ import annotations

import json
import os
import re

from .ingest import Source
from .extract import Claim, extract_offline

_CHAT_MODEL = os.environ.get("RDA_CHAT_MODEL", "gpt-4o-mini")
_EMBED_MODEL = os.environ.get("RDA_EMBED_MODEL", "text-embedding-3-small")

_PROMPT = """You extract factual claims from ONE source document.
Return STRICT JSON only: {{"claims": [{{"claim": "...", "quote": "...", "confidence": 0.0}}]}}

Rules:
- Return at most {n} claims: the most important, specific, and verifiable.
- "claim" is a concise standalone statement of fact or finding.
- "quote" MUST be copied verbatim (an exact substring) from the document as evidence.
- "confidence" is your certainty the claim is supported by the text, in [0, 1].
- Never invent anything not present in the text. If unsure, omit the claim.

DOCUMENT TITLE: {title}
DOCUMENT TEXT:
\"\"\"
{text}
\"\"\""""


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip().lower()


class LLMEngine:
    """Thin wrapper over the OpenAI SDK. `available` gates all use."""

    def __init__(self) -> None:
        self.available = False
        self._client = None
        if not os.environ.get("OPENAI_API_KEY"):
            return
        try:
            from openai import OpenAI
            self._client = OpenAI()
            self.available = True
        except Exception:
            self.available = False

    def extract_claims(self, source: Source, max_claims: int, source_index: int) -> list[Claim]:
        prompt = _PROMPT.format(
            n=max_claims,
            title=source.title or "(untitled)",
            text=source.text[:12000],          # keep the prompt bounded
        )
        resp = self._client.chat.completions.create(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0.1,
        )
        data = json.loads(resp.choices[0].message.content or "{}")
        haystack = _norm(source.text)

        out: list[Claim] = []
        ci = 0
        for rc in data.get("claims", []):
            claim_t = (rc.get("claim") or "").strip()
            quote = (rc.get("quote") or "").strip()
            if not claim_t or not quote:
                continue
            if _norm(quote) not in haystack:        # grounding check: drop hallucinated quotes
                continue
            try:
                conf = max(0.0, min(1.0, float(rc.get("confidence", 0.7))))
            except (TypeError, ValueError):
                conf = 0.7
            out.append(Claim(
                id=f"s{source_index}-c{ci}",
                source=source.source,
                source_title=source.title,
                text=claim_t,
                quote=quote,
                confidence=round(conf, 3),
            ))
            ci += 1

        # if nothing survived grounding, fall back so the source isn't lost
        return out or extract_offline(source, max_claims, source_index)

    def embed(self, texts: list[str]) -> list[list[float]]:
        resp = self._client.embeddings.create(model=_EMBED_MODEL, input=texts)
        return [d.embedding for d in resp.data]
