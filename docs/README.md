# RAG lab documentation

This folder records the RAG design, experiment strategy, and implementation
decisions for this project. Strategy documents describe proposed direction and
may change as experiments produce evidence.

## Documents

- [RAG findings and experiment guidance](rag-findings.md) — vector-store,
  chunking, embedding, retrieval, and evaluation recommendations.
- [RAG strategy working draft](rag-strategy.md) — provisional experiment and
  Qdrant-collection management direction for this project.
- [Architecture](architecture.md) — indexing and query flow.
- [CLI](cli.md) — commands for predefined RAG setups.
- [Evaluation](evaluation.md) — how retrieval is scored and how to read the
  scores.
- [Comparing evaluations](comparison.md) — context budget, coverage and the
  `compare` command.
- [End-to-end test](e2e-test.md) — manual test of the real app on the sample
  data.
- [Runs design](runs-design.md) — runs as the context for search and
  evaluation, one Qdrant collection per run.
- [Implementation plan](plan.md) — short milestone sequence.
- [SQL schema analysis](sql-schema-analysis.md) — current tables, useful
  relationships, gaps, and a migration path for RAG experiments.

## Current direction

- PostgreSQL is the source of truth for canonical documents, ownership, and
  experiment provenance.
- Qdrant stores searchable vectors and filterable retrieval payloads.
- The initial chunking baseline is independent recursive or token-window
  chunks; alternative strategies are evaluated as explicit setups.
- Embedding profiles, owner filtering, incremental updates, cross-modal search,
  and profile migrations are planned experiment dimensions.
- Qdrant and PostgreSQL 17 run locally via Docker Compose (`./start.sh`; Qdrant
  on port 6333, PostgreSQL on 5433). Ollama is an intended local dependency.
- `rag_lab.provenance` stores setups, runs, evaluations, and vector references
  in the PostgreSQL `rag` schema, together with the normalized documents saved by
  `raglab ingest`. Tables are created on first use, and small migrations that are
  safe to repeat run when the store is opened.
- `raglab ingest` embeds chunks (Ollama or Hugging Face, depending on the setup)
  and indexes them in a Qdrant collection per run. `raglab query` runs dense
  search on one run and reads passage text from PostgreSQL, and
  `raglab evaluate` scores a run against labelled questions.
