# Datasets

Datasets that work with the current templates, with ready-to-copy commands. Run
`./start.sh` first. The `nomic-*` setups also need `nomic-embed-text` in Ollama;
see [CLI setup](cli.md#setup) for that and for the MiniLM setups.

| Dataset | Topic | Documents | Questions | `evaluate` |
|---|---|---|---|---|
| [Sample](#sample) | retrieval methods, Everest, coffee, photosynthesis | 10 | 25 | **yes** |
| [NFCorpus](#nfcorpus) | nutrition and health | 3,633 | 3,237 | no |
| [SciFact](#scifact) | scientific claims and abstracts | 5,183 | 1,109 | no |
| [ArguAna](#arguana) | arguments on debated topics | 8,674 | 1,406 | no |

**Why only the sample can be evaluated:** `evaluate` needs the position of each
answer inside a document. The BeIR datasets only label whole documents, in
separate `-qrels` datasets, and nothing converts those labels yet.

**About run names:** each name can be used once. To ingest again, choose another
name or delete the old run with `raglab reset --run-name <name>`.

**About question sets:** `ingest-questions` only stores the question IDs and
texts. `query` and `evaluate` do not read them.

## Sample

Local files in `data/sample/`: `documents.jsonl`, `questions.jsonl` (with answer
positions) and [questions.md](../data/sample/questions.md), which explains each
question.

```bash
uv run raglab ingest data/sample/documents.jsonl --template jsonl-documents --setup nomic-prefixed-naive-100-0 --run-name sample
uv run raglab query "What is late chunking?" --run-name sample
uv run raglab evaluate --run-name sample --questions data/sample/questions.jsonl
uv run raglab ingest-questions data/sample/questions.jsonl --template jsonl-questions
```

To compare setups on it, see [comparing evaluations](comparison.md).

## NFCorpus

[BeIR/nfcorpus](https://huggingface.co/datasets/BeIR/nfcorpus) ·
[relevance labels](https://huggingface.co/datasets/BeIR/nfcorpus-qrels)

```bash
uv run raglab ingest \
  https://huggingface.co/datasets/BeIR/nfcorpus/resolve/main/corpus/corpus-00000-of-00001.parquet \
  --template parquet-documents --setup nomic-prefixed-naive-100-0 --run-name nfcorpus
uv run raglab query "Does drinking coffee affect health?" --run-name nfcorpus
uv run raglab ingest-questions \
  https://huggingface.co/datasets/BeIR/nfcorpus/resolve/main/queries/queries-00000-of-00001.parquet \
  --template parquet-questions
```

## SciFact

[BeIR/scifact](https://huggingface.co/datasets/BeIR/scifact) ·
[relevance labels](https://huggingface.co/datasets/BeIR/scifact-qrels)

```bash
uv run raglab ingest \
  https://huggingface.co/datasets/BeIR/scifact/resolve/main/corpus/corpus-00000-of-00001.parquet \
  --template parquet-documents --setup nomic-prefixed-naive-100-0 --run-name scifact
uv run raglab query "How does obesity lead to insulin resistance?" --run-name scifact
uv run raglab ingest-questions \
  https://huggingface.co/datasets/BeIR/scifact/resolve/main/queries/queries-00000-of-00001.parquet \
  --template parquet-questions
```

## ArguAna

[BeIR/arguana](https://huggingface.co/datasets/BeIR/arguana) ·
[relevance labels](https://huggingface.co/datasets/BeIR/arguana-qrels)

```bash
uv run raglab ingest \
  https://huggingface.co/datasets/BeIR/arguana/resolve/main/corpus/corpus-00000-of-00001.parquet \
  --template parquet-documents --setup nomic-prefixed-naive-100-0 --run-name arguana
uv run raglab query "Does becoming a vegetarian help the environment?" --run-name arguana
uv run raglab ingest-questions \
  https://huggingface.co/datasets/BeIR/arguana/resolve/main/queries/queries-00000-of-00001.parquet \
  --template parquet-questions
```

## Datasets that do not work yet

| Dataset | Problem |
|---|---|
| [BeIR/scidocs](https://huggingface.co/datasets/BeIR/scidocs) | Some documents have an empty `text` (first at row 132), which `parquet-documents` rejects. |
| [BeIR/fiqa](https://huggingface.co/datasets/BeIR/fiqa) | The same (first at row 742). |
| [rajpurkar/squad](https://huggingface.co/datasets/rajpurkar/squad) | Different columns; needs a template and a converter ([plan](squad-design.md)). |
| [microsoft/ms_marco](https://huggingface.co/datasets/microsoft/ms_marco) | Different columns from the BeIR layout. |

Larger BeIR sets such as `trec-covid` (171,000 documents), `quora` (523,000) and
`msmarco` (8.8 million) use the same columns, but are not practical for a local
lab and have not been tried.

## Your own data

A JSONL file with one document per line, each with `id` and `text` (optionally
`title` and `metadata`), works with `jsonl-documents`. See [CLI](cli.md#ingestion).

## What was checked

On 2026-12-13 the files of the sample, NFCorpus, SciFact and ArguAna were loaded
with their templates, and the links and file URLs of the BeIR sets above
responded. Loading a file is not a full ingest: NFCorpus and ArguAna have not been
embedded and indexed here.
