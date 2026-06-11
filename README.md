# Research Digest Agent

An autonomous agent that ingests multiple sources (URLs **or** local files), extracts
evidence-backed claims, removes redundancy, groups related claims, preserves
disagreements, and produces a structured, cited brief.

> Built for the Occams Advisory *Fresher AI Engineer — Research Digest Agent* assignment.

The agent has **two interchangeable engines** behind one interface:

| Engine | When it runs | What it uses |
|--------|--------------|--------------|
| **Offline** (default) | always | Pure-Python TF-IDF salience + cosine similarity. No API key, no network for local files, no heavy ML deps. |
| **LLM** (`--llm`) | only when `OPENAI_API_KEY` is set | OpenAI for claim extraction + embeddings, with strict quote-grounding. |

Designing it this way means a reviewer can run it instantly with zero setup, while
the LLM path demonstrates the production stack (OpenAI, embeddings, prompt
engineering, grounding/guardrails).

---

## Quick start

```bash
# 1. install (core deps only; openai is optional)
python -m pip install -r requirements.txt

# 2. run on the bundled sample sources (offline, no key needed)
python run.py --folder samples/inputs --topic "Remote Work" --out samples/outputs

# 3. run the tests
python -m pytest -q
```

Outputs are written to `--out`: **`digest.md`** (human-readable themes) and
**`sources.json`** (machine-readable claims + evidence per source).
A pre-generated copy lives in [`samples/outputs/`](samples/outputs/).

### Using the LLM engine

```bash
cp .env.example .env          # then put your key in .env  (OPENAI_API_KEY=sk-...)
python run.py --folder samples/inputs --topic "Remote Work" --llm --out samples/outputs

# fetch real web pages live:
python run.py --urls samples/urls.txt --topic "remote work" --llm --out samples/outputs_live
```

`.env` is loaded automatically. If `--llm` is passed but no key/SDK is available,
the agent prints a warning and transparently falls back to the offline engine.

### CLI options

| Flag | Default | Meaning |
|------|---------|---------|
| `--folder PATH` | — | folder of local `.txt` / `.html` / `.md` files (mutually exclusive with `--urls`) |
| `--urls FILE` | — | text file, one URL per line (`#` comments allowed) |
| `--out DIR` | `outputs` | output directory |
| `--topic STR` | `(unspecified)` | label shown in the digest |
| `--llm` | off | use the LLM engine if a key is present |
| `--threshold F` | `0.4` | grouping similarity cutoff, 0–1 (higher = stricter) |
| `--claims-per-source N` | `5` | max claims extracted per source |

---

## Required README answers

### 1. How the agent processes sources, step by step
1. **Ingest** (`src/ingest.py`) — for each URL, fetch with a timeout and `raise_for_status`;
   for each local file, read it. HTML is parsed with BeautifulSoup, stripping
   `script`/`style`/`nav`/`footer` etc. Text is whitespace-normalized and metadata is
   recorded (source, title, char length, word count, SHA-256 content hash). Bad inputs
   are tagged and skipped (see *Required behaviors* below).
2. **Extract claims** (`src/extract.py`) — only from `status == "ok"` sources.
3. **Deduplicate & group** (`src/dedupe.py`) — cluster claims across all sources.
4. **Render** (`src/digest.py`) — write `digest.md` and `sources.json`.

`src/pipeline.py` orchestrates these stages; `run.py` is the CLI wrapper.

### 2. How claims are grounded
Grounding is enforced differently per engine, but the guarantee is the same — **every
claim carries a verbatim quote that exists in its source**:
- **Offline:** claims *are* sentences selected from the source by TF-IDF salience, so the
  supporting quote is the sentence itself. Grounding holds by construction.
- **LLM:** the model is prompted to return each claim with an *exact-substring* quote. The
  agent then **verifies** each quote actually occurs in the source (whitespace-normalized
  containment check) and **drops any claim whose quote can't be found**. If nothing
  survives verification for a source, it falls back to offline extraction so the source
  isn't lost. This is the "do not invent facts" guardrail.

### 3. How deduplication / grouping works
- Each claim is turned into a vector — TF-IDF (offline) or OpenAI embeddings (LLM).
- A **greedy single-pass clustering** assigns each claim to the first group whose best
  member similarity ≥ `--threshold`, otherwise it starts a new group.
- A group tracks the **distinct sources** that support it, so identical/near-identical
  claims from different sources collapse into one theme with a higher source count.
- Grouping **never discards a claim**. Because opposing claims share topic vocabulary,
  they land in the same group; both members are kept and attributed, and the group is
  **flagged as conflicting** (via antonym/negation cues) so the disagreement is surfaced
  in a dedicated *Conflicting Viewpoints* section instead of being averaged away.

### 4. One limitation
The offline engine groups by **lexical** similarity (TF-IDF), so it can miss paraphrases
that share little vocabulary ("staff set their own hours" vs. "flexible scheduling"). It
also extracts claims at sentence granularity, so a claim spanning two sentences may be
truncated. The `--llm` engine (semantic embeddings) largely closes the paraphrase gap.

### 5. One improvement with more time
Add a **cross-encoder / NLI step** to detect *semantic* contradiction and entailment
directly (rather than antonym heuristics), which would both improve grouping of
paraphrases and make conflict detection far more precise. I'd pair it with a small
evaluation set to tune the grouping threshold per corpus automatically.

---

## Required behaviors (and where they're handled)

| Behavior | Implementation |
|----------|----------------|
| Do not invent facts | offline claims are verbatim sentences; LLM quotes are verified against the source and dropped if absent |
| Skip unclear / empty content safely | empty or whitespace-only sources → `status="empty"`, never extracted |
| Preserve conflicting viewpoints with attribution | grouping never drops claims; conflicts flagged + listed with per-source attribution |
| Handle empty pages, fetch failures, duplicate sources | failures → `status="failed"` (run continues); duplicate URL or identical content → `status="duplicate"` |

---

## Tests

```bash
python -m pytest -q
```

Three required cases (plus extras), in `tests/`:
- **`test_ingest.py`** — empty/unreachable source handling (fetcher is dependency-injected,
  so tests are fast and offline), plus duplicate detection.
- **`test_dedupe.py`** — duplicate claims from two sources collapse into one group with
  both sources tracked; distinct claims stay separate; intra-source repeats are removed.
- **`test_conflict.py`** — opposing claims are preserved *and* flagged; no claim is ever
  dropped during grouping.

---

## Stretch goals implemented (non-penalizing extras)

- **Confidence score per claim** — offline: normalized salience; LLM: model-reported,
  clamped to [0, 1]. Shown in `digest.md` and `sources.json`.
- **Configurable grouping threshold** — `--threshold`.
- **Idempotent re-runs** — output is fully deterministic (sorted inputs, stable IDs, no
  timestamps), so re-running on the same inputs overwrites the files identically instead
  of appending duplicates.

---

## Project layout

```
research-digest-agent/
├── run.py                  # CLI entry point
├── requirements.txt
├── .env.example
├── conftest.py             # makes `src` importable in tests
├── src/
│   ├── ingest.py           # fetch/read, clean, metadata, robustness
│   ├── extract.py          # claim extraction (offline salience)
│   ├── dedupe.py           # grouping + conflict flagging
│   ├── llm.py              # optional OpenAI engine (grounded)
│   ├── digest.py           # digest.md + sources.json renderers
│   ├── pipeline.py         # orchestration
│   └── textutils.py        # tokenize / TF-IDF / cosine (pure Python)
├── samples/
│   ├── inputs/             # 6 sample sources (5 .txt + 1 .html); synthetic, illustrative
│   ├── urls.txt            # real public URLs for the --llm / live demo
│   └── outputs/            # committed example digest.md + sources.json
└── tests/
    ├── test_ingest.py
    ├── test_dedupe.py
    └── test_conflict.py
```

> The files in `samples/inputs/` are **synthetic illustrative fixtures** written for this
> assignment (topic: remote-work productivity, chosen because it contains natural
> *conflicting* viewpoints). They do not quote any real publication. Use `samples/urls.txt`
> with `--llm` to run the agent against real web pages.
