"""End-to-end orchestration: ingest -> extract -> group -> render."""
from __future__ import annotations

import os
from dataclasses import dataclass

from .ingest import ingest_urls, ingest_folder, default_fetch
from .extract import Claim, extract_claims
from .dedupe import group_claims
from .digest import write_digest_md, write_sources_json


@dataclass
class RunResult:
    sources: list
    claims: list
    groups: list
    stats: dict


def run(*, urls=None, folder=None, out_dir="outputs", topic="(unspecified)",
        use_llm=False, threshold=0.4, claims_per_source=5,
        fetcher=default_fetch, verbose=True) -> RunResult:
    """Run the full pipeline and write digest.md + sources.json into out_dir."""
    llm = None
    if use_llm:
        from .llm import LLMEngine
        llm = LLMEngine()
        if not llm.available and verbose:
            print("[warn] --llm requested but no usable OPENAI_API_KEY / openai SDK; "
                  "using the offline engine instead.")

    # 1) ingest
    if urls is not None:
        sources = ingest_urls(urls, fetcher=fetcher)
    elif folder is not None:
        sources = ingest_folder(folder)
    else:
        raise ValueError("provide either urls= or folder=")

    # 2) extract claims from usable sources only
    ok_sources = [s for s in sources if s.status == "ok"]
    claims: list[Claim] = []
    for idx, s in enumerate(ok_sources):
        claims.extend(extract_claims(s, claims_per_source, idx, llm=llm))

    # 3) dedupe & group
    use_embed = bool(use_llm and llm and llm.available)
    groups = group_claims(claims, threshold=threshold, embedder=(llm if use_embed else None))

    # 4) stats + render
    stats = {
        "ok": sum(1 for s in sources if s.status == "ok"),
        "failed": sum(1 for s in sources if s.status == "failed"),
        "empty": sum(1 for s in sources if s.status == "empty"),
        "duplicate": sum(1 for s in sources if s.status == "duplicate"),
        "claims": len(claims),
        "groups": len(groups),
        "conflicts": sum(1 for g in groups if g.conflicting),
    }
    os.makedirs(out_dir, exist_ok=True)
    generated_with = "llm" if use_embed else "offline"
    write_digest_md(os.path.join(out_dir, "digest.md"), topic, generated_with,
                    groups, sources, stats)
    write_sources_json(os.path.join(out_dir, "sources.json"), topic, generated_with,
                       sources, claims, groups, stats)

    if verbose:
        print(f"[ok] engine={generated_with}  sources={stats['ok']}/{len(sources)}  "
              f"claims={stats['claims']}  themes={stats['groups']}  conflicts={stats['conflicts']}")
        print(f"[ok] wrote {os.path.join(out_dir, 'digest.md')} and "
              f"{os.path.join(out_dir, 'sources.json')}")
    return RunResult(sources, claims, groups, stats)
