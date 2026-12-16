# CLAUDE.md

## Project

`rag-lab` is a lab for reproducible RAG experiments (Python >=3.11, managed with `uv`). It is at an early stage: ingestion, chunking, embedding, Qdrant indexing, dense querying and retrieval evaluation work for the `jsonl-documents` and `parquet-documents` templates; hybrid search, reranking and late chunking do not exist yet. `status` is a placeholder; `runs` lists ingests and `reset` permanently deletes one run (vectors, record, evaluations) after confirmation, or every run with `--all` (two confirmations); `query` does dense retrieval; `evaluate` scores retrieval against labelled questions; `ingest` loads documents via the template, stores them in PostgreSQL, chunks, embeds (Ollama or Hugging Face) and indexes into Qdrant (needs `./start.sh` and the setup's embedding provider). `ingest-questions` stores a question set (id and text only) from `jsonl-questions` or `parquet-questions`, from a local path or an `http`/`https` URL. `delete-question-set` deletes one set and its questions after confirmation. Expected answers are a later task.

## Commands

```bash
uv sync                        # install deps (incl. dev group) into .venv
uv sync --extra hf             # also torch (CPU) + transformers for the huggingface provider
uv run pytest                  # tests (testpaths=tests, pythonpath=src)
uv run pytest tests/test_cli.py::name   # single test
uv run ruff check . && uv run ruff format --check .
uv run mypy                    # strict; covers src and tests
uv run raglab setups           # entry point rag_lab.cli:main
```

## Layout

- `src/rag_lab/cli.py` — argparse CLI. `build_parser()` builds subcommands, each with `set_defaults(handler=...)`; `main(argv)` parses and dispatches, returning an int exit status. Add new commands by adding a subparser plus handler.
- `src/rag_lab/setups.py` — frozen dataclasses `ChunkingProfile`, `EmbeddingProfile` (provider, model, dimensions, `query_prefix`, `document_prefix`) and `Setup`. Replaced setup ids (`REPLACED_SETUPS`) raise an error naming the successor; empty prefixes are left out of stored definitions. `SETUPS` is generated as embedding profile × chunking profile (`nomic-prefixed-naive-100-0`, `minilm-naive-500-100`, ...) plus the reserved `late-chunking-v1`. `get_setup()` raises `ValueError` listing valid IDs; `list_setups()` sorts by ID. Add experiments by adding a profile to `CHUNKING_PROFILES` / `EMBEDDING_PROFILES`.
- `src/rag_lab/settings.py` — pydantic-settings `Settings` (reads env / `.env`): Qdrant URL/API key, Postgres, embedding batch size/device, Ollama URL, request timeout/retries. See `.env.example`.
- `src/rag_lab/documents.py` / `templates.py` — normalized `Document` and the ingestion template registry (`IngestionTemplate` protocol with `load(source)`; `TEMPLATES`, `get_template`, `source_checksum`). `jsonl-documents` and `parquet-documents` (`_id`, `text`, `title`) exist; add new templates as classes and register them in `TEMPLATES`. Sample data and questions live in `data/<source>/` (`data/sample/`).
- `src/rag_lab/questions.py` — `StoredQuestion` (id and text) and the question-set templates `jsonl-questions` and `parquet-questions` (`id` or `_id`, `question` or `text`). Their registry is separate from `TEMPLATES`. Extra fields such as `group` and `relevant` are ignored.
- `src/rag_lab/sources.py` — `resolve_source` turns an ingest source into a local file. A filesystem path is returned as given. An `http`/`https` URL is downloaded into `data/cache/<sha256 of the URL>/<filename>` and reused while the file is younger than `cache_max_age_days` (default 30). `ingest` and `ingest-questions` call this before the template, so later templates get URL support from the same helper.
- `src/rag_lab/chunks.py` — `Chunk` model and `make_chunk_id(setup_id, document_id, index)` (UUID5; each chunk has its own ID, `document_id` is shared in the payload).
- `src/rag_lab/chunker.py` — `chunk_document(document, setup)` dispatches on the profile strategy (`_CHUNKERS`); `token_window` is implemented, other strategies raise `NotImplementedError`. Tokens are approximated by a regex (words + punctuation), not the embedding model's tokenizer; chunks carry exact character offsets.
- `src/rag_lab/embeddings.py` — `Embedder` protocol (`embed` for documents, `embed_query` for queries; each adds its prefix), `OllamaEmbedder` (`/api/embed`, batching, retries), `HuggingFaceEmbedder` (local transformers, mean pooling, L2-normalized; optional extra: `uv sync --extra hf`, a plain `uv sync` removes torch), `get_embedder(settings, profile)` (provider `ollama` or `huggingface` comes from the setup's embedding profile; URL, batch size, device from settings).
- `src/rag_lab/vector_store.py` / `indexing.py` — `QdrantIndex` (one collection per run, `run-<run_id>`, cosine, payload indexes) and `index_chunks()` (embed, upsert, verify count). Payload has `setup_id`, `run_id`, `document_id`, offsets and the chunk `text` (canonical document text is still in PostgreSQL `documents`). qdrant-client is pinned to 1.12.x to match the server image.
- `src/rag_lab/runs.py` — run names, resolving `--run-id` / `--run-name` / `--setup` to a `Run` (`searchable_run`, `find_run`), and `reset_run`. Runs made before per-run collections share one and are filtered by `run_id`.
- `src/rag_lab/comparison.py` — behind `raglab compare`: picks saved evaluations by ID and warns when question files, corpora or limits (top-k, token budget) differ. Evaluations are identified by ID only, full or a unique prefix (`ProvenanceStore.list_evaluations` / `find_evaluations`).
- `src/rag_lab/retrieval.py` — `search_run()`: embeds the query, searches the run's collection, then builds `Passage`s with text/metadata from PostgreSQL (`get_documents` + offsets).
- `src/rag_lab/evaluation.py` — `load_questions` (JSONL with answer spans), `evaluate_run` (search per question, `check_labels` against the indexed corpus), `evaluate_question` (chunk relevant = overlaps a span; recall, precision, first relevant rank, nDCG against the ideal ranking built from the relevant chunks that exist, retrieved tokens, answer coverage), `--token-budget` (`retrieval.search_run_within` / `fit_to_budget`: rank order, last chunk cut to fit; saved as `token_budget` with `top_k` NULL), `summarize` (per group, overall hit rate/MRR, top scores). Results go to `rag.evaluations` via `ProvenanceStore.save_evaluation`.
- `src/rag_lab/output.py` / `theme.py` — all CLI printing goes through `output` (Rich); every color and score range lives in `theme.py`. Wrap external text in `rich.text.Text` so `[...]` is not read as markup. CLI tests set `COLUMNS=300`.
- `src/rag_lab/provenance.py` — `ProvenanceStore` (psycopg, PostgreSQL schema `rag`): setups, runs (name, source, collection; idempotent `_MIGRATIONS` run on open), documents (keyed by corpus version = source checksum), question sets (`question_sets`: link, optional name, sha) and their `questions` (foreign key, deleted with the set), vector refs. Needs `docker compose up -d` (Qdrant + Postgres 17, host port 5433); DB tests use a disposable Postgres via testcontainers (Docker required), not the dev database.
- `tests/` — pytest tests. `conftest.py` starts a session-wide Postgres 17 testcontainer and a Qdrant one; `postgres_settings` / `qdrant_url` fixtures point settings at them, and `FakeEmbedder` replaces Ollama. Tests share the default schema, so use `unique_id()` for anything they create and assert on.
- `docs/` — design docs (read before implementing features): `architecture.md` (indexing/query flow), `cli.md` (commands), `evaluation.md` (how evaluation works, reading the scores), `runs-design.md` (runs, names, collections, reset), `datasets.md` (supported datasets and commands), `comparison.md` (context budget, coverage, `compare`), `e2e-test.md` (manual test of the real app), `*-design.md` / `embedding-prefixes.md` (feature plans), `plan.md` (milestone order), `rag-strategy.md` / `rag-findings.md` (experiment direction), `sql-schema-analysis.md`.

## Design direction (from docs)

- PostgreSQL = source of truth for documents/provenance; Qdrant = vectors + filterable payloads. Qdrant and Ollama are local dependencies.
- A *setup* fixes chunking, embedding, retrieval and indexing choices; an ingestion *template* (`jsonl-documents`, `parquet-documents`; planned: `squad-articles`, `markdown-directory`) normalizes one input format. Queries, evaluation and `reset` work on a single run.
- Baseline chunking is token-window; hybrid retrieval, reranking and late chunking come later as separate experiments.

## Conventions

- Ruff: line length 88, rules E, F, I, UP, B. mypy strict — fully typed signatures.
- Config via settings/env, no hardcoded secrets.
- Search for existing behavior before adding new logic; reuse/extract helpers rather than duplicating (also for test fixtures). See `.cursor/rules/python-practices.mdc`.
- Tests in `tests/test_cli.py` parametrize over commands; keep them updated when adding commands.
