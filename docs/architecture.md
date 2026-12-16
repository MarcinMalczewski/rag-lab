# Architecture

## Principles

- PostgreSQL is the source of truth for canonical documents, ownership and
  experiment provenance.
- Qdrant stores searchable vectors and filterable retrieval payloads.
- The chunking baseline is independent token-window (or recursive) chunks;
  alternative strategies are evaluated as explicit setups.
- Embedding profiles, owner filtering, incremental updates, cross-modal search
  and profile migrations are planned experiment dimensions.
- Qdrant and PostgreSQL run locally through Docker Compose (`./start.sh`, ports
  6333 and 5433). Embeddings come from Ollama or a local Hugging Face model,
  depending on the setup.
- The PostgreSQL `rag` schema is created on first use. There are no migrations:
  after a schema change, wipe the development database and ingest again.

## Indexing

```mermaid
flowchart LR
    A[Source data] --> B[Ingestion template]
    B --> C[Normalized documents]
    C --> D[Chunker]
    D --> E[Embedding model]
    E --> F[(Qdrant)]
    C --> G[(Provenance store)]
    F --> G

    H[Experiment setup] -. configures .-> D
    H -. configures .-> E
```

## Querying

```mermaid
flowchart LR
    A[Query] --> B[Query embedding]
    B --> C[Dense or hybrid retrieval]
    C --> D[Optional reranking]
    D --> E[Ranked passages]

    F[(Qdrant)] --> C
    G[Experiment setup] -. configures .-> B
    G -. configures .-> C
    H[(Provenance store)] --> E
```

Qdrant holds vectors and retrieval payloads. The provenance store records
documents, setup definitions, runs, and evaluation results so experiments remain
reproducible.

Every ingest is a run with its own Qdrant collection, so runs never overwrite
each other. A query or evaluation works on one complete run, chosen by run ID,
run name, or as a setup's newest complete run. The run records its setup, source
and corpus checksum. See the [runs design](runs-design.md).

A setup's embedding profile may add a task prefix to the text sent to the model
(see [embedding prefixes](embedding-prefixes.md)). The provenance store also
holds question sets imported with `ingest-questions`; search and evaluation do
not use them yet.

## Components

| Component | Role |
|---|---|
| Source data | Dataset files or manually created documents. |
| Ingestion template | Parses one input format into normalized documents. |
| Normalized documents | Common document ID, text, title, and metadata representation. |
| Experiment setup | Predefined chunking, embedding, indexing, and retrieval choices. |
| Chunker | Splits a document according to the selected strategy and profile. |
| Embedding model | Produces vectors for document chunks and queries. |
| Qdrant | Stores vectors and supports dense or hybrid retrieval. |
| Provenance store | Records corpus, setup, run, vector references, and evaluation metadata. |
| Dense or hybrid retrieval | Finds candidate chunks using vector-only or vector-plus-sparse search. |
| Optional reranking | Reorders the best candidates before they are returned. |
| Ranked passages | Retrieved chunks and their metadata, ready for evaluation or generation. |

