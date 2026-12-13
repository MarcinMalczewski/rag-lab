# Question sets

## Intent

Store a set of questions in PostgreSQL so a later task can attach expected answers and score questions against documents. `data/sample/questions.jsonl` already carries both: each row has the question and a `relevant` list of answer spots (document id, character range, and the text of that range). An empty list means no expected answer. This task stores the questions only. It does not read or store `group` or `relevant`.

## Goals

- Import a question file into PostgreSQL with one command.
- Accept JSONL and parquet, from a local path or an `http`/`https` URL.
- A question row is an id and the question text.
- One file is one immutable set, keyed by the SHA-256 of the file bytes.
- Importing the same file again leaves the stored rows as they are and reports how many were already stored.

## Non-goals

- Expected answers, labels, groups, or linking a question to a document.
- Changing `raglab evaluate`. It keeps reading a questions file from disk.
- Chunking, embedding, Qdrant, or an ingest run.
- A list command. Deleting a set is `delete-question-set`.
- Column-renaming flags. A different column layout is a different template.

## Approaches

1. **A question import beside document ingest.** Chosen. New templates, two tables, and `ingest-questions`. The URL downloader and the file checksum stay the ones `ingest` uses.
2. **Store questions in `rag.documents`.** Rejected. A question is not a document, and `ingest` would chunk and embed it.
3. **Store `relevant` on the question row now.** Rejected. Assigning expected answers is a separate task. The sample file's extra fields are ignored so that file can still be imported.

## Behavior

### Question

A stored question has `question_id` and `text`. This is a new type. `evaluation.Question` stays the labelled question used by `evaluate` (id, group, text, answer spans). The two types are not unified.

### Templates

A separate registry from document templates, so `ingest --template` and `raglab templates` stay document-only.

| Template id | Format | Fields |
|---|---|---|
| `jsonl-questions` | one JSON object per line | `id` or `_id`, `question` or `text` |
| `parquet-questions` | one row per question | `id` or `_id`, `question` or `text` |

Both:

- The id is `id` when that key is present, otherwise `_id`. The question is `question` when that key is present, otherwise `text`. A present field that is blank, whitespace-only, or not a string is rejected and does not fall through to the next name.
- The stored text is the original string, not a trimmed copy.
- Non-strings are rejected. Numbers are not coerced.
- Duplicate ids are rejected. The error names the file and the row. JSONL row numbers count physical lines, including blank lines, and start at 1. Parquet row numbers start at 1.
- Other fields are ignored. In the sample file that includes `group` and `relevant`.
- An empty file, or a JSONL file of only blank lines, is rejected (`no questions found`).
- A missing field or column is rejected and names the first choice (`id` or `question`).
- Invalid JSON, or a JSONL line that is not an object, is rejected and names the line.

Blank JSONL lines are skipped. A parquet null in the chosen id or question column is rejected the same way as a blank string.

### Source and set id

The command resolves the source with the existing helper, then checksums the local file with the existing helper.

- A filesystem path is used as given.
- An `http` or `https` URL is downloaded into `data/cache/<sha256 of the URL>/<filename>` and reused while the file is younger than `cache_max_age_days`.
- The set id is the SHA-256 of that local file. The command prints the first 12 hex characters, same as a corpus version.

### Storage

Two tables. A question set is the file. Its questions point at that set and are deleted with it.

```text
question_sets (
    sha TEXT PRIMARY KEY,
    link TEXT NOT NULL,
    name TEXT
)
questions (
    question_set_sha TEXT NOT NULL REFERENCES question_sets(sha) ON DELETE CASCADE,
    question_id TEXT NOT NULL,
    text TEXT NOT NULL,
    PRIMARY KEY (question_set_sha, question_id)
)
```

`sha` is the set id. `link` is the source the user gave. `name` is the filename of that link, or NULL when the link has no filename. Insert uses `ON CONFLICT DO NOTHING`. A second import of the same bytes leaves the set and its questions untouched.

The store can save a set, look one up by a sha prefix of at least 12 hex characters, count its questions, load them ordered by `question_id`, and delete the set. `delete-question-set` is specified in `2026-12-09-delete-question-set-design.md`. No command prints the loaded questions.

### Command

```bash
uv run raglab ingest-questions data/sample/questions.jsonl --template jsonl-questions
uv run raglab ingest-questions https://example.test/questions.parquet --template parquet-questions
```

`--template` is required. There is no `--setup`, `--run-name`, or `--verbose`.

On success the command prints:

- the source the user gave
- the cache path, when the source was a URL
- the question count and the set id (first 12 hex characters)
- how many rows were new and how many were already stored

A bad template, a bad file, or a failed download exits with status 1 and a message that starts with `Question import failed:`. PostgreSQL unreachable exits with status 1 and the same "is ./start.sh running?" message `ingest` uses. No run row is written in any case.

`data/sample/questions.jsonl` imports as 25 questions. Their `group` and `relevant` values are not stored.

## Docs

- Add an "Question sets" section to `docs/cli.md` with the command above.
- Add a milestone to `docs/plan.md`.
- Mention the command and the two templates in `CLAUDE.md`.
- Do not change `docs/evaluation.md`. Evaluation is unchanged.

## Tests

No network.

- JSONL and parquet loaders: a good file, extra fields ignored, a duplicate id, a blank question, a missing field, an empty file, and a non-string id. Parquet also: a missing column.
- Store, against the existing Postgres test container: save a set, load it back in id order, and a second save of the same version leaves the first text in place.
- CLI: `ingest-questions` is an accepted command; `raglab templates` still lists only `jsonl-documents` and `parquet-documents`.
- One CLI import of a tiny local JSONL file against the test database checks the printed set id and the stored rows.

## Builder calls

- Question templates live in a new module, next to the document templates, with their own registry and `get` helper. They are not added to `TEMPLATES`.
- The store methods are `save_question_set`, `get_question_set`, `find_question_set`, `delete_question_set`, `count_questions`, and `load_question_set`. The last name stays distinct from `evaluation.load_questions`.
- The tables are created with the existing `CREATE TABLE IF NOT EXISTS` block, not a follow-up migration.
- Output goes through the existing output helpers. No new colors.
