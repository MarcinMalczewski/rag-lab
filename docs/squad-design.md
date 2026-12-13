# Plan: SQuAD template and question converter

Status: proposed, not implemented. Covers SQuAD in step 3 of the
[implementation plan](plan.md) and gives step 10 a larger corpus.

## Goal

Compare chunking profiles on documents much longer than a chunk, with many
questions that have exact answer positions.

## The data

`rajpurkar/squad` on Hugging Face, one Parquet row per question: `id`, `title`,
`context` (one paragraph), `question`, `answers` (`text`, `answer_start`).
Measured on the validation split:

| | |
|---|---|
| Questions | 10,570 |
| Articles (titles) | 48 |
| Paragraphs | 2,067, median 133 tokens |
| Article length, paragraphs joined | 2,751 to 16,764 tokens, median 6,157 |
| Whole corpus | about 302,000 tokens (the sample has 3,600) |
| Answer positions that do not match the paragraph | 0 of 34,726 |
| Questions with differing annotator answers | 5,761 |

A paragraph is shorter than a 500-token chunk, so paragraphs as documents would
say nothing about chunk size. **One article becomes one document.**

## Template `squad-articles`

```bash
uv run raglab ingest <validation parquet URL> --template squad-articles --setup nomic-naive-100-0 --run-name squad-100
```

- One document per `title`: its unique paragraphs in order of first appearance,
  joined with a blank line.
- `document_id` is the title; the title shown has `_` replaced with spaces.
- Questions and answers are not stored by `ingest`.
- A missing column or an empty table is rejected, as in other templates.

The ID differs from `squad-contexts` in the [strategy](rag-strategy.md), which
indexes single paragraphs.

## Converter

```bash
uv run python scripts/squad_questions.py <validation parquet URL> --count 200 --seed 1 --out data/squad
```

It writes `tune.jsonl` and `test.jsonl`, each with `--count` different questions,
in the format `evaluate` reads:

```json
{"id": "squad-<id>", "group": "who", "question": "...", "relevant": [{"document_id": "Super_Bowl_50", "start_char": 177, "end_char": 191, "text": "Denver Broncos"}]}
```

- **Positions:** `answer_start` plus the paragraph's offset inside the joined
  article. The script checks that every span slices out its answer text.
- **One span per question:** the most frequent annotator answer, the earliest
  one on a tie. The evaluator treats several spans as all required, so alternative
  answers cannot be listed together.
- **Group:** the question word (`what`, `who`, `when`, `how`, `other`), so the
  group table stays small.
- **Repeatable:** the same source, count and seed give the same files. They are
  small and are committed; the Parquet file stays in `data/cache/`.

The template and the script build articles with **the same function**, otherwise
positions would not match. `evaluate` already verifies them against the corpus.

Tune chunk size and budget on `tune.jsonl`. Use `test.jsonl` only for the final
comparison.

## Limits

- Answers are very short (median 2 tokens), so coverage will be close to all or
  nothing.
- An answer found somewhere other than the labelled position does not count.
- Questions were written while looking at one paragraph. Some are unclear when
  searched across all articles, which lowers every system's score.
- These are Wikipedia articles with simple factual questions. Conclusions may not
  carry over to other material.

## Practical notes

- Expect about 3,000 chunks at 100 tokens and 750 at 500-100.
- `evaluate` prints a line per question, so 200 questions make long output.

## Steps

1. Shared article builder and the `squad-articles` template, with tests.
2. Converter script, with tests on a tiny Parquet file.
3. Generate and commit `data/squad/tune.jsonl` and `test.jsonl`.
4. Ingest the chunking profiles, evaluate at 250, 500 and 1000 tokens, compare.

## Decisions to confirm

1. **Articles as documents**, not paragraphs (proposed: yes).
2. **Validation split only** (proposed: yes; train is much larger).
3. **200 questions** in each file (proposed).
4. **Converter as a script** (proposed) or a `raglab` command.
