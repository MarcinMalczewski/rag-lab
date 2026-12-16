# End-to-end test scenario

A manual test of the real app on the sample data, with real Ollama, Hugging Face,
PostgreSQL and Qdrant. It writes to your development databases. Use a terminal at
least 170 characters wide.

## Prepare

- Ollama has `nomic-embed-text`, and `OLLAMA_URL` in `.env` points to it.

```bash
./start.sh
uv sync --extra hf
P=e2e-$(date +%m%d%H%M)     # run name prefix, unique for each test
uv run --extra hf raglab runs   # note which runs exist before the test
```

## 1. Ingest all setups

```bash
for s in nomic-prefixed-naive-100-0 nomic-prefixed-naive-500-100 minilm-naive-100-0 minilm-naive-500-100; do
  uv run --extra hf raglab ingest data/sample/documents.jsonl --template jsonl-documents --setup $s --run-name $P-$s
done
```

Expected: each run ends `complete`; 41 points for `100-0`, 10 for `500-100`;
768 dimensions for nomic, 384 for MiniLM.

## 2. Query

```bash
for s in nomic-prefixed-naive-100-0 minilm-naive-100-0; do
  uv run --extra hf raglab query "How do plants make food from light?" --run-name $P-$s --top-k 2
  uv run --extra hf raglab query "What does ERR_4012 mean?" --run-name $P-$s --top-k 2
done
```

Expected: the first question returns `doc-010`, the second `doc-009`.

## 3. Evaluate and compare

```bash
for s in nomic-prefixed-naive-100-0 nomic-prefixed-naive-500-100 minilm-naive-100-0 minilm-naive-500-100; do
  uv run --extra hf raglab evaluate --run-name $P-$s --questions data/sample/questions.jsonl --token-budget 500
done
uv run --extra hf raglab evaluate --run-name $P-nomic-prefixed-naive-100-0 --questions data/sample/questions.jsonl --top-k 5
uv run --extra hf raglab evaluations
uv run --extra hf raglab compare --eval-ids <id> <id> <id> <id>   # the four 500-token ones
```

Results on 2026-12-08, overall, at 500 tokens. The nomic rows were measured
**without task prefixes**, with the setups since replaced; expect different
numbers from the `nomic-prefixed` setups.

| Setup | Coverage | Recall | nDCG |
|---|---|---|---|
| nomic-naive-100-0 | 0.88 | 0.95 | 0.74 |
| nomic-naive-500-100 | 0.72 | 0.72 | 0.73 |
| minilm-naive-100-0 | 0.93 | 0.95 | 0.86 |
| minilm-naive-500-100 | 0.91 | 0.91 | 0.94 |

The top 5 evaluation of `nomic-naive-100-0` gave recall 0.95 and 445 tokens.
Results on 2026-12-16 with the `nomic-prefixed` setups, at 500 tokens:

| Setup | Coverage | Recall | nDCG |
|---|---|---|---|
| nomic-prefixed-naive-100-0 | 0.90 | 0.94 | 0.79 |
| nomic-prefixed-naive-500-100 | 0.81 | 0.81 | 0.82 |

The top 5 evaluation of `nomic-prefixed-naive-100-0` gave recall 0.94 and 445
tokens. Different numbers after a change to chunking, embedding or scoring are
worth explaining.

### Check the scores

```bash
uv run --extra hf python scripts/verify_scores.py $P
```

Recalculates the saved scores with separate code and checks the numbers
`compare` prints. It only reads the database. Expected: `Differences: 0`. It
confirms the arithmetic, not the quality of the labels in `questions.jsonl`.

## 4. Errors

```bash
uv run --extra hf raglab ingest data/sample/documents.jsonl --template jsonl-documents --setup nomic-prefixed-naive-100-0 --run-name $P-nomic-prefixed-naive-100-0
uv run --extra hf raglab query x --run-name nope
uv run --extra hf raglab evaluate --run-name $P-nomic-prefixed-naive-100-0 --questions data/sample/questions.jsonl --top-k 5 --token-budget 500
uv run --extra hf raglab ingest nope.jsonl --template jsonl-documents --setup nomic-prefixed-naive-100-0
uv run --extra hf raglab query x --setup nope
uv run --extra hf raglab reset --all        # answer n
```

Expected, in order: name already in use; no such run; the two limits cannot be
combined; ingest fails and leaves a `failed` run; unknown setup; nothing deleted.

## 5. Clean up

Delete only the runs of this test, answering `y` each time. Take the ID of the
`failed` run from `runs`.

```bash
for s in nomic-prefixed-naive-100-0 nomic-prefixed-naive-500-100 minilm-naive-100-0 minilm-naive-500-100; do
  uv run --extra hf raglab reset --run-name $P-$s
done
uv run --extra hf raglab runs
uv run --extra hf raglab reset --run-id <failed run id>
```

Expected: only the runs noted before the test remain.

## Known issues (2026-12-08)

- `runs` cuts long run names with `…` in narrower terminals.
- `minilm-naive-500-100` chunks are 369–459 model tokens, above the 256 the model
  is normally used with (they are not truncated).
