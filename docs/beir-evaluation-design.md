# Plan: evaluate the BeIR datasets

Status: proposed, not implemented. Makes `raglab evaluate` work for NFCorpus,
SciFact and ArguAna ([datasets](datasets.md)).

## The gap

`evaluate` needs answer positions inside documents. BeIR labels say only which
documents are relevant to a query, in TSV files with the columns `query-id`,
`corpus-id` and `score` (`BeIR/<name>-qrels`).

| Test split | Queries | Labels | Relevant documents per query | Scores |
|---|---|---|---|---|
| NFCorpus | 323 | 12,334 | median 16, up to 475 | 1 and 2 |
| SciFact | 300 | 339 | median 1, up to 5 | 1 |
| ArguAna | 1,406 | 1,406 | exactly 1 | 1 |

In ArguAna, 1,298 query IDs are also document IDs (the query is itself in the
corpus), and 5 labels point to documents that are not in the corpus.

## Approach: document-level evaluation

Turning each label into a span over the whole document would need no evaluator
change, but coverage would then punish a system for not returning the entire
document, and every chunk of it would count as a separate hit. Instead, the
evaluator learns to score **documents**.

- A `relevant` entry with only `document_id` (and optionally `score`) is a
  document label. Entries with positions work as today. One file uses one kind.
- Chunks are searched as now. Documents are ranked by their best chunk, and more
  chunks are fetched until there are `--top-k` different documents.
- Scores are computed on documents: recall, precision, hit, MRR and nDCG, with
  `score` as the gain in nDCG.
- Coverage and retrieved tokens show `-`, and `--token-budget` is rejected.
- A question may list `exclude` document IDs that are removed from its results.
  The converter uses it for ArguAna's own query document.

Example question:

```json
{"id": "scifact-1", "group": "test", "question": "...", "relevant": [{"document_id": "31715818", "score": 1}]}
```

## Converter

```bash
uv run python scripts/beir_questions.py scifact --split test --out data/beir
```

- Downloads the queries, labels and corpus through the existing cache.
- Writes `data/beir/scifact-test.jsonl`, only for queries that have labels.
- Drops labels with score 0 or a document that is not in the corpus, and prints
  how many.
- The question files are committed; the downloads stay in `data/cache/`.

## Output

Hundreds of questions make the per-question table too long, so `evaluate` gets a
`--summary` option that prints only the group and overall tables. Full details
are still saved.

## Use

```bash
uv run raglab evaluate --run-name scifact --questions data/beir/scifact-test.jsonl --top-k 10 --summary
```

Use `--top-k 10` (BeIR results are usually quoted as nDCG@10) and `compare` as
today.

## Steps

1. Document labels in `load_questions`, `check_labels` and the metrics, with
   `exclude`, and tests.
2. `--summary` for `evaluate`.
3. Converter script, with tests on tiny files.
4. Generate and commit the SciFact and NFCorpus question files.
5. Ingest both (SciFact is about 15,700 chunks at 100 tokens), evaluate and
   compare. Update [Datasets](datasets.md) and [Evaluation](evaluation.md).

## What the results can tell

- **Good for** comparing embedding models and, later, hybrid search and
  reranking.
- **Weak for** chunking: these are short abstracts and arguments.
- **Nomic prefixes are applied** by the `nomic-prefixed` setups. Comparison with
  published figures is still only approximate, because chunking and ranking
  differ.
- Where a query has many relevant documents (NFCorpus), recall@10 cannot reach 1.

## Decisions to confirm

1. **Document-level scoring**, not whole-document spans (proposed: document-level).
2. **SciFact and NFCorpus first**, ArguAna afterwards (proposed).
3. **Nomic prefixes:** done before the first baseline
   ([embedding prefixes](embedding-prefixes.md)).
