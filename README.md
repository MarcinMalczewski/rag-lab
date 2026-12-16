# rag-lab

A lab for reproducible RAG experiments: ingest documents with different chunking
and embedding setups, search them, and compare how well each one retrieves.

It is at an early stage. Ingesting, querying, evaluating and comparing work;
hybrid search, reranking and late chunking do not exist yet.

## Start here: [Datasets](docs/datasets.md)

**[docs/datasets.md](docs/datasets.md)** shows which datasets work today (the
sample, NFCorpus, SciFact and ArguAna), with links and copy-and-paste commands
for each.

## Quick start

You need [uv](https://docs.astral.sh/uv/), Docker, and
[Ollama](https://ollama.com/) with the model pulled
(`ollama pull nomic-embed-text`).

```bash
uv sync
./start.sh        # Qdrant, PostgreSQL and Adminer; creates .env if missing
uv run raglab ingest data/sample/documents.jsonl --template jsonl-documents --setup nomic-naive-100-0 --run-name quickstart
uv run raglab query "What is late chunking?" --run-name quickstart
uv run raglab evaluate --run-name quickstart --questions data/sample/questions.jsonl
```

Run names are unique: to repeat this, first run
`uv run raglab reset --run-name quickstart`. If Ollama is not on `localhost`, set
`OLLAMA_URL` in `.env`.

## Documentation

Using it:

- [Datasets](docs/datasets.md) — which datasets work, with commands.
- [CLI](docs/cli.md) — every command and option.
- [Evaluation](docs/evaluation.md) — what the scores mean.
- [Comparing evaluations](docs/comparison.md) — context budget, coverage and
  `compare`.
- [End-to-end test](docs/e2e-test.md) — manual test of the real app on the
  sample data.

Design (strategy documents describe proposed direction and may change):

- [Architecture](docs/architecture.md) — indexing and query flow.
- [Implementation plan](docs/plan.md) — milestones and their status.
- [RAG findings](docs/rag-findings.md) — vector-store, chunking, embedding,
  retrieval and evaluation recommendations.
- [RAG strategy](docs/rag-strategy.md) — working draft of the experiment
  direction.
- [Runs design](docs/runs-design.md) — runs as the context for search and
  evaluation.
- [Embedding prefixes plan](docs/embedding-prefixes.md) — proposed: the task
  prefixes nomic expects.
- [BeIR evaluation plan](docs/beir-evaluation-design.md) — proposed: evaluate
  the public BeIR datasets.
- [SQuAD plan](docs/squad-design.md) — proposed template and question converter.
- [SQL schema analysis](docs/sql-schema-analysis.md) — reference tables, gaps
  and a migration path.
