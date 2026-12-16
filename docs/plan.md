# Implementation plan

1. [x] Create the Python project structure, configuration registry, and CLI shell.
2. [x] Run Qdrant locally (`docker compose up -d`) and add a minimal provenance
   store (PostgreSQL, `rag_lab.provenance`).
3. Implement ingestion templates:
   1. [x] Template registry and normalized `Document` model.
   2. [x] `jsonl-documents` template (manual data, `data/sample/`).
   3. [x] `parquet-documents` template (local parquet or `http`/`https` URL; columns `_id`, `text`, `title`).
   4. MS MARCO template: dropped. `parquet-documents` reads the BeIR version, and
      step 15 covers evaluating BeIR sets.
4. Add normalized document storage and deterministic chunk identities:
   1. [x] Store normalized documents in PostgreSQL, keyed by corpus version
      (source checksum).
   2. [x] Deterministic chunk IDs (`rag_lab.chunks`) and `Chunk` model.
5. [x] Implement baseline token-window chunking profiles
   (`rag_lab.chunker`; tokens are approximated by words and punctuation).
6. Add embedding providers and index document chunks in Qdrant:
   1. [x] Ollama embedding client (batching, retries); unit tests use a mocked
      API.
   2. [x] Qdrant indexing: one collection per embedding space, filterable
      payload, point IDs recorded in PostgreSQL, run marked complete.
   3. [x] End-to-end ingest with a real Ollama model.
7. [x] Implement setup-scoped query and dense retrieval, fetching canonical
   passage text and metadata from PostgreSQL by the returned IDs.
8. Add retrieval evaluation using dataset relevance labels:
   1. [x] Evaluator, `raglab evaluate`, and saved results
      (`data/sample/questions.jsonl` labels with answer spans).
   2. [x] First evaluation run with a real embedding model (needs the model
      installed and a complete ingest).
9. Make runs the context for search and evaluation
   ([runs design](runs-design.md)):
   1. [x] Optional unique run name (`ingest --run-name`) and ingest source;
      `raglab runs`; database migration.
   2. [x] One Qdrant collection per run.
   3. [x] `--run-id` and `--run-name` for `query` and `evaluate`.
   4. [x] `raglab reset` for one run.
10. [x] Store question sets with `ingest-questions` (JSONL or parquet, local path
    or URL). Expected answers are a later task.
11. [x] `raglab delete-question-set` deletes one set and its questions after
    confirmation.
12. Apply model-specific embedding prefixes ([plan](embedding-prefixes.md)).
    It changes every nomic result, so it comes before any further measuring:
    1. [x] Prefixes on `EmbeddingProfile`, `embed_query`, and the `nomic-prefixed`
       profile.
    2. [x] Stored setup definitions record the prefixes. Support for older data
       was removed after the database was wiped.
    3. [x] Tests, docs and scripts.
    4. [x] Ingest and evaluate the sample with the `nomic-prefixed` setups.
13. [ ] SQuAD template and question converter ([plan](squad-design.md)). It
    provides longer documents and many more labelled questions.
14. Compare chunking profiles and record experiment results
    ([comparing evaluations](comparison.md)):
    1. [x] Answer coverage score.
    2. [x] Context budget (`--token-budget`), cutting the last chunk to fit.
    3. [ ] Larger corpus with longer documents and more labelled questions
       (from step 13).
    4. [ ] Record the comparison results.
15. [ ] Evaluate the BeIR datasets with document-level labels, to compare
    embedding models ([plan](beir-evaluation-design.md)).
16. Add hybrid retrieval, reranking, and late chunking as separate experiments.
