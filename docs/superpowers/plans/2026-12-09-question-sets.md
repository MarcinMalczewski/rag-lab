# Question sets implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `raglab ingest-questions` stores an immutable set of question ids and texts in PostgreSQL from a local or remote JSONL or parquet file. `raglab delete-question-set` deletes one set and its questions after confirmation.

**Architecture:** Question templates live in their own registry and return `StoredQuestion` values. The command reuses `resolve_source` and `source_checksum`, then inserts a `question_sets` row and its `questions` rows with `ON CONFLICT DO NOTHING`. Deleting the set cascades to its questions. Document ingest and `evaluate` stay unchanged.

**Tech Stack:** Python 3.11, pytest, pyarrow, psycopg, the existing Postgres testcontainer.

**Spec:** `docs/superpowers/specs/2026-12-03-question-sets-design.md`

## Global Constraints

- A stored question is `question_id` and `text` only. Do not store `group` or `relevant`.
- Template ids are `jsonl-questions` and `parquet-questions`. The id is `id`, or `_id` when `id` is absent. The question is `question`, or `text` when `question` is absent. A present but blank or non-string preferred field is rejected and does not fall through.
- Question templates are not registered in `TEMPLATES`.
- The set id is the SHA-256 of the resolved local file. The command prints the first 12 hex characters.
- Re-import uses `ON CONFLICT DO NOTHING` and does not change stored text.
- Bad template, bad file, or failed download: exit 1, message starts with `Question import failed:`.
- PostgreSQL unreachable: exit 1, message contains `is ./start.sh running?`.
- No run row, no Qdrant, no change to `evaluate`.
- Tests do not use the network.

## Review Focus

- A question that is only spaces is rejected, while a question with surrounding spaces is stored unchanged.
- A duplicate JSONL id reports the physical line number, counting blank lines.
- A second save of the same set id leaves the first text in place.
- `jsonl-questions` is rejected by document `ingest`, and `jsonl-documents` is rejected by `ingest-questions`.
- An unsupported URL scheme fails before any database write and before any run row.

## File structure

- Create: `src/rag_lab/questions.py` — `StoredQuestion`, `QuestionSet`, `question_set_name`, `question_set_checksum`, both templates, `get_question_template`, `list_question_templates`.
- Modify: `src/rag_lab/provenance.py` — `question_sets` and `questions` tables, `save_question_set`, `get_question_set`, `find_question_set`, `delete_question_set`, `count_questions`, `load_question_set`.
- Modify: `src/rag_lab/cli.py` — `ingest-questions` and `delete-question-set`.
- Test: `tests/test_questions.py`, `tests/test_provenance.py`, `tests/test_cli.py`.
- Docs: `docs/cli.md`, `docs/plan.md`, `CLAUDE.md`.

---

### Task 1: Question templates

**Files:**
- Create: `src/rag_lab/questions.py`
- Test: `tests/test_questions.py`

**Interfaces:**
- Consumes: nothing
- Produces: `StoredQuestion(question_id: str, text: str)`; `get_question_template(template_id: str) -> QuestionTemplate`; `list_question_templates() -> tuple[QuestionTemplate, ...]`; `template.load(source: Path) -> list[StoredQuestion]`

- [x] **Step 1: Write the failing tests**

Cover the registry, the sample file (25 questions, extra fields absent from the type), kept surrounding spaces, `text` used when `question` is absent, `_id` used when `id` is absent, JSONL errors (invalid JSON, non-object, missing field, blank question, non-string id, duplicate on line 3 after a blank line, empty file), and parquet (extra column ignored, duplicate, missing column, empty table, non-string id, null id).

- [x] **Step 2: Run the tests and confirm they fail**

Run: `uv run pytest tests/test_questions.py -q`

Expected: fail because `rag_lab.questions` does not exist.

- [x] **Step 3: Implement the module**

Match the error text used by document templates: `{path}:{row}: '{field}' must be a non-empty string`, `duplicate id`, `invalid JSON`, `expected a JSON object`, `missing column`, `no questions found`.

- [x] **Step 4: Run the tests and confirm they pass**

Run: `uv run pytest tests/test_questions.py -q`

### Task 2: Store the set

**Files:**
- Modify: `src/rag_lab/provenance.py`
- Test: `tests/test_provenance.py`

**Interfaces:**
- Consumes: `StoredQuestion`
- Produces: `ProvenanceStore.save_question_set(sha, link, name, questions) -> None`; `get_question_set(sha) -> QuestionSet | None`; `find_question_set(checksum) -> QuestionSet`; `delete_question_set(sha) -> None`; `count_questions(sha) -> int`; `load_question_set(sha) -> list[StoredQuestion]` ordered by `question_id`

- [x] **Step 1: Write a failing store test**

Save two questions, save the same version again with changed text, save another version, and assert the first text remains and the load order is by id.

- [x] **Step 2: Run `uv run pytest tests/test_provenance.py::test_questions_round_trip_and_are_immutable_per_version -q` and confirm it fails**

- [x] **Step 3: Add both tables to `_TABLES` and the store methods, using `ON CONFLICT DO NOTHING`.**

- [x] **Step 4: Re-run that test and confirm it passes**

### Task 3: Command and docs

**Files:**
- Modify: `src/rag_lab/cli.py`, `tests/test_cli.py`, `docs/cli.md`, `docs/plan.md`, `CLAUDE.md`

**Interfaces:**
- Consumes: `get_question_template`, `resolve_source`, `source_checksum`, `question_set_name`, `save_question_set`, `count_questions`
- Produces: `raglab ingest-questions SOURCE --template TEMPLATE` returning 0 or 1

- [x] **Step 1: Write failing CLI tests**

Accept the command in the parser list. Reject `jsonl-documents` and `ftp://` with `Question import failed:`. Import a two-question file, assert the 12-character checksum, `Stored 2 questions (2 new, 0 already stored)`, id order, original spacing, and no new run. Import again and assert `(0 new, 2 already stored)`.

- [x] **Step 2: Run those tests and confirm they fail**

- [x] **Step 3: Add the command**

Resolve the template and the source before opening PostgreSQL. Print the given source, the cache path when it differs, `Question set (source checksum): {version[:12]}`, and `Stored {n} questions ({new} new, {existing} already stored)`.

- [x] **Step 4: Update the three docs and re-run the CLI tests**

- [x] **Step 5: Run `uv run pytest`, `uv run ruff check .`, `uv run ruff format --check .`, and `uv run mypy`**

### Task 4: Delete a set

**Files:**
- Modify: `src/rag_lab/cli.py`, `src/rag_lab/provenance.py`, `src/rag_lab/questions.py`, `tests/test_cli.py`, `tests/test_provenance.py`, `docs/cli.md`, `docs/plan.md`, `CLAUDE.md`

**Interfaces:**
- Consumes: `question_set_checksum`, `find_question_set`, `count_questions`, `delete_question_set`
- Produces: `raglab delete-question-set CHECKSUM` returning 0 or 1

- [x] **Step 1: Write failing tests**

Accept the command in the parser list. A 12-character prefix deletes the set and its questions after `y`. `n` cancels and leaves the rows. A missing checksum, a prefix that matches two sets, and fewer than 12 hex characters exit 1 and delete nothing.

- [x] **Step 2: Add `find_question_set` and the command**

Show the 12-character checksum, the name, the link, and the question count. Ask `Permanently delete this question set and its N questions? [y/N]`. Anything but `y` prints `Delete cancelled.` and returns 1. Validate the checksum before opening PostgreSQL. PostgreSQL unreachable uses the same "is ./start.sh running?" message as `ingest`.
