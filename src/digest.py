"""Render the structured digest: digest.md (themes) and sources.json (per source).

Output is deterministic (no timestamps / random ordering) so re-running on the
same inputs overwrites the files byte-for-byte instead of duplicating content.
"""
from __future__ import annotations

import json
import os

from .ingest import Source
from .extract import Claim
from .dedupe import ClaimGroup


def _label(source: str, by_src: dict[str, Source]) -> str:
    s = by_src.get(source)
    if s and s.title:
        return s.title
    return source


def write_digest_md(path: str, topic: str, generated_with: str,
                    groups: list[ClaimGroup], sources: list[Source], stats: dict) -> None:
    by_src = {s.source: s for s in sources}
    # rank themes by breadth (distinct sources) then depth (claim count)
    ordered = sorted(groups, key=lambda g: (len(g.sources), len(g.claims)), reverse=True)

    out: list[str] = []
    out.append(f"# Research Digest: {topic}")
    out.append("")
    out.append(f"_Generated with the **{generated_with}** engine._")
    out.append("")
    out.append(
        f"**Sources used:** {stats['ok']} "
        f"(failed {stats['failed']}, empty {stats['empty']}, duplicate {stats['duplicate']}) "
        f"· **Claims:** {stats['claims']} · **Themes:** {stats['groups']} "
        f"· **Conflicts:** {stats['conflicts']}"
    )
    out.append("")
    out.append("## Themes")
    out.append("")
    for i, g in enumerate(ordered, 1):
        flag = "  ⚠️ _conflicting viewpoints_" if g.conflicting else ""
        srcs = ", ".join(_label(s, by_src) for s in g.sources)
        out.append(f"### {i}. {g.theme}{flag}")
        out.append(f"_Supported by {len(g.sources)} source(s): {srcs}_")
        out.append("")
        for c in sorted(g.claims, key=lambda c: c.confidence, reverse=True):
            out.append(f"- {c.text}")
            out.append(f"  > \"{c.quote}\"")
            out.append(f"  — *{_label(c.source, by_src)}* · confidence {c.confidence}")
        out.append("")

    conflicts = [g for g in ordered if g.conflicting]
    if conflicts:
        out.append("## Conflicting Viewpoints")
        out.append("")
        out.append("_The agent preserves disagreements rather than averaging them away._")
        out.append("")
        for g in conflicts:
            out.append(f"### {g.theme}")
            for c in g.claims:
                out.append(f"- *{_label(c.source, by_src)}*: {c.text}")
            out.append("")

    out.append("## Sources")
    out.append("")
    for s in sources:
        tag = s.status if s.status == "ok" else f"**{s.status}**"
        extra = f" — {s.error}" if s.error else ""
        out.append(f"- [{tag}] {s.title or '(untitled)'} — `{s.source}`{extra}")
    out.append("")

    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(out))


def write_sources_json(path: str, topic: str, generated_with: str,
                       sources: list[Source], claims: list[Claim],
                       groups: list[ClaimGroup], stats: dict) -> None:
    claims_by_source: dict[str, list[Claim]] = {}
    for c in claims:
        claims_by_source.setdefault(c.source, []).append(c)

    src_payload = [{
        "source": s.source,
        "title": s.title,
        "status": s.status,
        "length": s.length,
        "word_count": s.word_count,
        "content_hash": s.content_hash,
        "error": s.error,
        "claims": [
            {"id": c.id, "claim": c.text, "quote": c.quote, "confidence": c.confidence}
            for c in claims_by_source.get(s.source, [])
        ],
    } for s in sources]

    group_payload = [{
        "id": g.id,
        "theme": g.theme,
        "conflicting": g.conflicting,
        "sources": g.sources,
        "claim_ids": [c.id for c in g.claims],
    } for g in groups]

    payload = {
        "topic": topic,
        "generated_with": generated_with,
        "stats": stats,
        "sources": src_payload,
        "groups": group_payload,
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
