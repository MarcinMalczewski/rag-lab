# Design: runs as the context for search and evaluation

Status: proposed, not implemented. Step 9 of the
[implementation plan](plan.md).

## Problem

- `query` and `evaluate` use only the latest complete run of a setup, so an
  earlier corpus cannot be searched after a newer ingest.
- Runs share a Qdrant collection per embedding model, and re-ingesting overwrites
  the points of an earlier run.
- A run does not record its source.

## Run identity

| Identifier | Notes |
|---|---|
| `run_id` | UUID, the existing key. Always generated and returned by `ingest`. |
| Name | Optional, chosen with `ingest --run-name`. |

A name uses lowercase letters, digits, `-` and `_`. It is unique among runs that
have not failed, checked before ingest does any work and enforced by the
database. A failed run keeps its name for the record, and the name can be reused.

## Commands

```bash
raglab ingest <source> --template <id> --setup <id> --run-name nfcorpus-baseline  # returns run_id
raglab runs
raglab query "What is late chunking?" --run-name nfcorpus-baseline
raglab evaluate --run-id <run_id> --questions data/sample/questions.jsonl
raglab reset --run-name nfcorpus-baseline
```

- `query` and `evaluate` take exactly one of `--run-id`, `--run-name` or
  `--setup` (its latest complete run) and print the run used. Only `complete`
  runs are accepted. The setup, and so the embedding model, comes from the run.
- `reset` takes exactly one of `--run-id` or `--run-name` and deletes that run's
  vectors after confirmation (`--yes` skips it). `--run-name` targets the run
  that has not failed; failed runs are reset by `--run-id`.
- `runs` lists name, `run_id`, setup, source, status, date and point count.

## One Qdrant collection per run

Each run gets its own collection, named from its `run_id` (`run-<run_id>`), never
from user input. Runs cannot overwrite each other, so chunk IDs stay unchanged,
and deleting a run's vectors means dropping its collection. The cost is
per-collection overhead and duplicate vectors when the same data is ingested
again.

## Data changes

New columns on `rag.runs`: `name`, `source` and `collection`. Existing databases
need a migration (`ALTER TABLE`), because tables are only created when missing.

## Flows

- **Ingest:** validate input and name, create the run, store and chunk the
  documents, create the collection, embed and upsert, verify, mark `complete`. On
  failure, mark `failed` and drop the partial collection.
- **Query and evaluate:** resolve one complete run, take its setup, corpus version
  and collection, search, and read passage text from PostgreSQL.

## Existing data

The migration records the shared collection on old runs, and search keeps
filtering them by `run_id`. Runs whose points were overwritten cannot be restored
and are shown as unavailable. Resetting an old run deletes only its points.

## Open decisions

- **What `reset` removes.** Proposed: vectors only, keeping the run and its
  evaluations. Alternative: delete the run record too. A run left `running` by a
  crash holds its name until reset, so reset must also release the name.

## Implementation order

1. Run name, source, the migration and `runs`.
2. One collection per run.
3. `--run-id` and `--run-name` for `query` and `evaluate`.
4. `reset`.
