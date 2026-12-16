# Plan: model-specific embedding prefixes

Status: implemented. Step 12 of the
[implementation plan](plan.md).

> Later cleanup: all earlier data was wiped, so the compatibility parts below
> (leaving empty prefixes out of stored definitions, messages for old nomic runs)
> were removed again.

## Context

`nomic-embed-text` expects a task prefix on every input. Before this change raw
text was sent, so the nomic setups used the model incorrectly.

| Input | Prefix (with trailing space) |
|---|---|
| queries | `search_query: ` |
| document chunks | `search_document: ` |
| all-MiniLM-L6-v2 | none |

## Decisions

- Prefixes belong to the embedding model, so to `EmbeddingProfile`. They are not
  part of ingestion templates and not CLI options.
- Setups stay as they are: no new CLI parameters, no split of model and chunking.
- The nomic profile id changes from `nomic` to `nomic-prefixed`, giving
  `nomic-prefixed-naive-100-0` and `nomic-prefixed-naive-500-100`. MiniLM ids do not change.
- No aliases for the old nomic setup ids and no data migration.

The id says what changed. It is the same model, not `nomic-embed-text-v2`, which
is a different Nomic model.

### Why new ids

- `ProvenanceStore.register_setup` stores `asdict(setup)` and raises
  "Setup '<id>' is immutable and has changed" if the definition differs.
- `reset` deletes runs, vector refs and evaluations, but not rows in
  `rag.setups`.
- `query` and `evaluate` build the embedder from `get_setup(run.setup_id)`.
  Reusing the old id would silently send prefixed queries to an unprefixed index.

## Requirements

1. **`setups.py`:** add `query_prefix: str = ""` and `document_prefix: str = ""`
   to `EmbeddingProfile`. Set both on the nomic profile and rename its id to
   `nomic-prefixed`. The model stays `nomic-embed-text`, dimensions stay 768.
2. **Stored setup definition (`provenance.py`):** leave empty prefixes out, so
   MiniLM definitions stay identical to those already in the database. Store
   non-empty prefixes, so a run records which ones it used.
3. **`embeddings.py`:** `embed(texts, on_progress=...)` stays for documents and
   applies `document_prefix`. Add `embed_query(text) -> list[float]`, applying
   `query_prefix`. Implement both in `OllamaEmbedder` and `HuggingFaceEmbedder`,
   sharing the request and batching logic. `get_embedder` passes the prefixes.
4. **`retrieval.py`:** `search_run` and `search_run_within` use `embed_query`.
   `indexing.py` keeps using `embed`.
5. **Prefixes exist only in the text sent to the model.** They must not appear in
   Qdrant payload text, PostgreSQL documents, chunk offsets, token counts for
   `--token-budget`, coverage or CLI output.
6. **Old runs:** `query` and `evaluate` on a run with an old nomic setup id fail
   with a clear message to ingest again with a `nomic-prefixed` setup. `runs`,
   `evaluations`, `compare` and `reset` still work for them.

## Tests

- `conftest.FakeEmbedder`: add `embed_query`.
- Ollama (mock transport): documents are sent with the document prefix, queries
  with the query prefix, empty prefixes leave the text unchanged, batching works.
- Hugging Face: the same prefix behaviour.
- `get_embedder` passes the prefixes (update the existing assertions).
- Indexing: stored payload text has no prefix.
- Retrieval: uses `embed_query`, not `embed`.
- Provenance: the MiniLM definition has no prefix keys and registering over an
  existing one succeeds; the `nomic-prefixed` definition contains both prefixes.
- CLI: `query` and `evaluate` on an old nomic run show the clear message.
- Update tests that refer to `nomic-naive-*`.

## Docs and scripts

- Replace `nomic-naive-*` with `nomic-prefixed-naive-*` in current commands:
  `README.md`, `docs/`, `data/sample/questions.md`, `CLAUDE.md`, `scripts/`.
  Search the whole repo.
- Leave `docs/superpowers/` (historical) unchanged.
- [CLI](cli.md): remove the "not applied yet" note and describe the prefixes.
- [Comparing evaluations](comparison.md): mark existing nomic numbers as measured
  without prefixes. Do not invent new numbers.
- [BeIR evaluation plan](beir-evaluation-design.md): update the two notes about
  nomic prefixes.

## Out of scope

- Splitting setups into model and chunking options.
- Input length limits and truncation (MiniLM with 500-token chunks).
- Metrics, confidence intervals, new datasets.

## Verification

```bash
uv sync --extra hf && uv run --extra hf pytest
uv run ruff check . && uv run ruff format --check . && uv run mypy
```

- With services running: ingest the sample with `nomic-prefixed-naive-100-0` and
  `nomic-prefixed-naive-500-100`, run `evaluate` and report the scores. Do not delete
  existing runs.

## Checked before implementation (2026-12-16)

- Ollama adds no prefix itself: the `nomic-embed-text` template is
  `{{ .Prompt }}` with no system text.
- `scripts/verify_scores.py` calls `get_setup(evaluation.setup_id)`, so it would
  fail on saved evaluations of old nomic runs. It needs to handle or skip them.
- [End-to-end test](e2e-test.md) records nomic baseline scores. Mark them as
  measured without prefixes too.
