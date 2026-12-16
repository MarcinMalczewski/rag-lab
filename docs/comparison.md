# Comparing evaluations

How to tell which of two RAG configurations retrieves better: evaluate each with
the same context budget, then put the results side by side with `compare`.

## Context budget

A **context budget** is a fixed number of tokens of retrieved text that every
system may use for each question, for example 500. It is the space an LLM would
have for reading. Using the same top-k instead would give a system with large
chunks far more text than one with small chunks.

```bash
uv run raglab evaluate --run-name cmp-100 --questions data/sample/questions.jsonl --token-budget 500
```

Rules:

1. Chunks are taken in ranking order while they fit.
2. The first chunk that does not fit is cut: its beginning is kept, up to the
   budget. Nothing after it is used.
3. As many results are retrieved as the budget needs. `--token-budget` and
   `--top-k` cannot be used together.
4. Text repeated by overlapping chunks uses the budget every time.
5. Tokens are counted the same way for every system: words and punctuation, as in
   chunking.

## Coverage

**Coverage** is the main score: the share of the answer's characters that are
inside the retrieved text. Text retrieved twice counts once. Recall differs: it
counts an answer span as found when a chunk shares a single character with it.

The other scores are described in [Evaluation](evaluation.md#reading-the-scores).
With a budget they are computed on the chunks that were kept.

### Example: one budget, two chunk sizes

Budget 500 tokens. The numbers are made up to show the rules.

| System | What fits |
|---|---|
| 100-token chunks | ranks 1 to 5, complete (5 × 100) |
| 400-token chunks | rank 1 complete (400), then the first 100 tokens of rank 2 |

The answer is 40 tokens long.

| Where the answer is | 100-token system | 400-token system |
|---|---|---|
| In its rank 1 chunk | coverage 1.0 | coverage 1.0 |
| In its rank 4 chunk | coverage 1.0 | 0.0, rank 4 does not fit |
| In its rank 2 chunk, tokens 80–120 | coverage 1.0 | 0.5, cut after token 100 |
| Split over two chunks, only one retrieved | coverage 0.5 | not split: 1.0 if that chunk is kept |

Neither size always wins: small chunks give more attempts, large chunks keep text
together.

## The compare command

`compare` does not search anything. It shows saved evaluations side by side.

```bash
uv run raglab evaluate --run-name cmp-100 --questions data/sample/questions.jsonl --token-budget 500
uv run raglab evaluate --run-name cmp-500 --questions data/sample/questions.jsonl --token-budget 500
uv run raglab evaluations                        # find the evaluation IDs
uv run raglab compare --eval-ids <id> <id>
```

- Give two or more IDs, full or just the start (four characters or more).
- It first lists the chosen evaluations (run, setup, questions file, limit,
  date). The `#` of this list identifies them in the scores.
- Scores are shown per question group, then for `all` answerable questions.
- `-` means an evaluation has no value for that score.

It warns when the results are not directly comparable:

| Difference | Why it matters |
|---|---|
| Question files | The systems answered different questions. |
| Corpora | The systems searched different documents. |
| Limit (top-k or token budget) | The systems were allowed different amounts of text. |

### How to read a comparison

An illustration with made-up numbers, `#1` with small chunks and `#2` with large
ones, both at 500 tokens:

```text
Group   #    n   Coverage   Recall   Precision    Hit    MRR   nDCG   Tokens
A       1    4       0.75     1.00        0.30   1.00   0.88   0.89      500
        2    4       0.90     0.90        0.50   1.00   0.80   0.82      500
all     1   23       0.84     0.93        0.25   0.96   0.74   0.74      500
        2   23       0.70     0.74        0.35   0.78   0.72   0.71      500
```

1. **Coverage on `all`:** `#1` brings more of the answers into the same space.
2. **Coverage per group:** `#2` is better on group A, where answers span several
   sentences. Averages can hide this.
3. **Tokens:** equal, so the contest is fair. A lower number means the run had
   less text to give than the budget.
4. **Other scores:** supporting detail. Precision, MRR and nDCG count chunks, so
   do not choose between different chunk sizes with them.

### Several budgets

One budget can hide a crossover, so evaluate each system at a few, such as 250,
500 and 1000 tokens, and compare the evaluations of one budget at a time. A system
that is ahead at every budget is better. If the order changes, the choice depends
on how much text you can afford.

Measured on the sample questions with `nomic-embed-text` **without task
prefixes**, before the `nomic-prefixed` setups (coverage):

| Budget | 100-token chunks | 500-token chunks |
|---|---|---|
| 250 | 0.75 | 0.40 |
| 500 | 0.88 | 0.72 |
| 1000 | 0.97 | 0.83 |

With prefixes, coverage at 500 tokens was 0.90 and 0.81. The other budgets have
not been measured again.

The small chunks are ahead at every budget. Remember that the sample documents are
shorter than 500 tokens, so this says little about longer documents.

## Before drawing conclusions

- Use the same corpus and questions for every system.
- The sample (10 short documents, 25 questions) is for trying the workflow. Small
  differences on it are noise.
- Look at the questions where the systems differ, not only at averages.
- These scores judge retrieval only, not answers written by an LLM.
