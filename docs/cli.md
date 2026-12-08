# CLI

The CLI works with a small set of setups and ingestion templates defined in
code. A **setup** is an embedding profile plus a chunking profile (and the
retrieval mode); a **template** converts one input format into normalized
documents. The examples use the `nomic-naive-100-0` setup. Each corpus example
ingests one source and then queries that source.

Sections: [Setup](#setup) · [Discovering setups and templates](#discovering-setups-and-templates) ·
[Corpus examples](#corpus-examples) · [Ingestion](#ingestion) · [Question sets](#question-sets) ·
[Querying](#querying) · [Evaluation](#evaluation) · [Comparing evaluations](#comparing-evaluations) ·
[Runs](#runs) · [Reset and status](#reset-and-status) · [Development](#development)

Typical flow (copy and paste):

```bash
uv sync
./start.sh
uv run raglab ingest data/sample/documents.jsonl --template jsonl-documents --setup nomic-naive-100-0 --run-name sample-flow
uv run raglab query "What is late chunking?" --run-name sample-flow
uv run raglab evaluate --run-name sample-flow --questions data/sample/questions.jsonl
```

Run names are unique: to paste this again, first run
`uv run raglab reset --run-name sample-flow` or choose another name.

Output is formatted with Rich; colors switch off when it is redirected. Colors
and the score ranges that pick them are set in `src/rag_lab/theme.py`.

## Setup

```bash
uv sync                # install dependencies (once)
./start.sh             # start Qdrant and PostgreSQL; creates .env if missing
```

- `nomic-*` setups embed through Ollama: pull the model once with
  `ollama pull nomic-embed-text` and set `OLLAMA_URL` in `.env` if Ollama is not
  on `localhost` (for example Windows Ollama reached from WSL).
- `minilm-*` setups embed locally with Hugging Face: run `uv sync --extra hf`.
  A plain `uv sync` or `uv run` removes those packages again; use
  `uv run --extra hf ...` to keep them.

Stop the services and follow their logs:

```bash
docker compose --env-file .env -f docker-compose.yml down
docker compose --env-file .env -f docker-compose.yml logs -f qdrant postgres
```

## Discovering setups and templates

```bash
uv run raglab setups
uv run raglab templates
```

`setups` lists the valid values for `--setup`. A setup ID is an embedding
profile plus a chunking profile (`nomic`/`minilm` + `naive-100-0`/`naive-500-100`),
generated from the registries in `setups.py`. `late-chunking-v1` is reserved and
not implemented. `templates` lists the valid values for `--template`:
`jsonl-documents` and `parquet-documents`.

## Corpus examples

Each block ingests one corpus into a named run and then queries that run. The
question matches the corpus. Names must be unique, so pick another name (or
reset the run) to ingest a corpus again.

### Sample JSONL

Ten local documents: retrieval methods, the first ascent of Everest, filter
coffee, and photosynthesis. File: `data/sample/documents.jsonl`.

```bash
uv run raglab ingest data/sample/documents.jsonl --template jsonl-documents --setup nomic-naive-100-0 --run-name sample
uv run raglab query "What is late chunking?" --run-name sample
```

### NFCorpus

Nutrition articles (BeIR). One document per row, columns `_id`, `text`, `title`.

```bash
uv run raglab ingest \
  https://huggingface.co/datasets/BeIR/nfcorpus/resolve/main/corpus/corpus-00000-of-00001.parquet \
  --template parquet-documents \
  --setup nomic-naive-100-0 \
  --run-name nfcorpus
uv run raglab query "Does drinking coffee affect health?" --run-name nfcorpus
```

### SciFact

Scientific paper abstracts (BeIR). Same columns and template as NFCorpus.

```bash
uv run raglab ingest \
  https://huggingface.co/datasets/BeIR/scifact/resolve/main/corpus/corpus-00000-of-00001.parquet \
  --template parquet-documents \
  --setup nomic-naive-100-0 \
  --run-name scifact
uv run raglab query "How does obesity lead to insulin resistance?" --run-name scifact
```

## Ingestion

```bash
uv run raglab ingest data/sample/documents.jsonl --template jsonl-documents --setup nomic-naive-100-0 --run-name sample-100
```

Needs: `./start.sh`, and the setup's embedding model (see [Setup](#setup)).

Loads the documents with the template, saves them to PostgreSQL, chunks them,
embeds the chunks with the setup's embedding profile and indexes them in Qdrant,
recording the run. Each step is printed, and the last line is the `run_id`. During embedding, a line is printed
after every batch (`Embedded 32/12164 chunks`, and so on). Every ingest creates a
new run with its own Qdrant collection (`run-<run_id>`), so earlier runs are never
overwritten; documents of an identical source are stored once. `--run-name` is
optional: lowercase letters, digits, `-` and `_`, unique among runs that have not
failed. A run that fails or is interrupted is marked `failed` and
its partial collection is dropped. Setups whose chunking is not implemented (`late-chunking-v1`)
only store the documents. `--verbose` lists every loaded document. More templates (`msmarco-passages`, `squad-contexts`,
`markdown-directory`) are planned.

`parquet-documents` reads one document per row from a parquet file. The columns
are `_id`, `text`, and `title`. Other columns are ignored. A blank title is
stored as no title. The source may be a local path or an `http`/`https` URL.
A URL is downloaded into `data/cache/` and reused until it is older than
`CACHE_MAX_AGE_DAYS` (default 30). Delete the cached file to download it again.
The NFCorpus and SciFact commands are in [Corpus examples](#corpus-examples).

## Querying

```bash
uv run raglab query "What is late chunking?" --run-name sample --top-k 5
```

Needs: a complete run (ingest first). Questions for each corpus are in
[Corpus examples](#corpus-examples).

Choose the run with exactly one of `--run-id`, `--run-name`, or `--setup` (that
setup's newest complete run). The setup, and so the embedding model, comes from
the run. Prints the run used and the `--top-k` (default 5) best passages with
score, document, character range and a text preview. Query prefixes
(`search_query:`) are not applied yet.

## Question sets

```bash
uv run raglab ingest-questions data/sample/questions.jsonl --template jsonl-questions
uv run raglab ingest-questions https://example.test/questions.parquet --template parquet-questions
```

Stores the questions from a JSONL or parquet file in PostgreSQL. A question is an
id and its text. The set is a row with the source link, a name taken from the
filename, and the SHA-256 of the file. Importing the same file again does not
change stored rows. Deleting the set deletes its questions.

```bash
uv run raglab delete-question-set 1c37956c5dc8
```

Deletes that set and its questions. The argument is the 12-character checksum
`ingest-questions` prints, or any longer prefix of the sha. The command shows
the name, the link, and the question count, then asks for confirmation. Anything
but `y` cancels. A missing checksum, or a prefix that matches more than one set,
deletes nothing.

`--template` is `jsonl-questions` or `parquet-questions`. The id is `id`, or
`_id` when `id` is absent. The question is `question`, or `text` when
`question` is absent. Other fields, including `group` and `relevant` in the
sample file, are ignored. A path or an `http`/`https` URL works the same way
as `ingest`.

This does not create a run and does not score anything. `evaluate` still reads a
questions file from disk. Expected answers are a later task.

## Evaluation

```bash
uv run raglab evaluate --run-name sample --questions data/sample/questions.jsonl --top-k 5
```

Needs: a complete run whose corpus matches the labels in the questions file.
Takes `--run-id`, `--run-name` or `--setup`, like `query`.

Runs every labelled question against the run and scores the retrieved chunks
against the labelled answer spans (recall, precision, first relevant rank, hit
rate, MRR, nDCG, answer coverage) and reports the retrieved tokens.
`--token-budget N` replaces `--top-k`: each question gets as much ranked text as
fits N tokens ([context budget](comparison.md#context-budget)). Run it once per run you want to compare. How it works and how
to read the scores: [Evaluation](evaluation.md).

## Comparing evaluations

```bash
uv run raglab evaluations
uv run raglab evaluations --run-name sample
uv run raglab compare --eval-ids <id> <id>
```

`evaluations` lists saved evaluations (oldest first), one two-line row each:
evaluation ID and run ID, run name and setup, questions file and date, then
top-k, number of scored questions and all overall scores with retrieved tokens.
The table is wide; in a narrow terminal names wrap. `--run-id` or `--run-name`
limits the list to one run.

`compare` takes two or more evaluation IDs after `--eval-ids`, either full or
just the start (four characters or more). It lists the chosen evaluations with
their run, setup, questions file and date, then shows all scores side by side,
per question group and overall. It warns when question files, corpora or limits
(top-k, token budget) differ. A `-` means an evaluation has no value, for example one saved before that
score existed. Resetting a run deletes its evaluations. Examples and how to read
a comparison: [Comparing evaluations](comparison.md).

## Runs

```bash
uv run raglab runs
```

Lists every run: name, run ID, setup, source, status, start time and point count.
Only `complete` runs can be searched. `unavailable` marks an old complete run
whose points were overwritten before each run had its own collection.

## Reset and status

```bash
uv run raglab reset --run-name sample
```

**Permanently deletes** one run: its vectors, its record and its evaluations.
It always asks for confirmation, and anything but `y` cancels. Stored documents
are kept, because other runs may share them. The name can then be reused. Choose
the run with `--run-id` or `--run-name`; `--run-name` finds the run holding the
name, and failed runs are chosen with `--run-id`.

```bash
uv run raglab reset --all
```

Deletes **every** run, including failed and running ones, with all vectors and
evaluations. It lists the runs and needs two confirmations: answer `y`, then type
`all`. Stored documents are kept. Do not use it while an ingest is running.

`raglab status` is not implemented yet.

## Development

```bash
uv run --extra hf pytest        # tests start Postgres and Qdrant containers (Docker required)
uv run ruff check . && uv run ruff format --check . && uv run mypy
```
