# Milestone 09 — Knowledge Assistant

A RAG checkpoint project that answers questions from refund/shipping policies, an employee handbook, and product records. It combines ingestion, hybrid retrieval, reranking, citations, and a LangGraph workflow with conversation memory.

## Files

| File | Purpose |
| --- | --- |
| `config.py` | Paths, model names, chunk sizes, retrieval weights, and attempt limits. |
| `ingestion.py` | Load PDF/TXT/CSV sources, attach metadata, split chunks, and synchronize Chroma. |
| `retrieval.py` | Semantic search, BM25, weighted rank fusion, and cross-encoder reranking. |
| `schemas.py` | Shared graph state and structured model-response schemas. |
| `graph.py` | Question resolution, routing, retrieval, grading, generation, and verification. |
| `main.py` | Interactive chat, streamed node names, source display, and SQLite checkpoints. |
| `evaluation.py`, `tests/` | Placeholders; automated evaluation and project tests are not implemented yet. |

## Setup and run

Run from the repository root using the existing environment:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Keep `GROQ_API_KEY` in the ignored root `.env`. Embedding and reranker models run locally and may download on first use. Groq calls may incur charges or hit rate limits; configured LangSmith tracing can record inputs and outputs. The included documents are learning examples.

First build the index, then start the chat:

```bash
python 09_knowledge_assistant/ingestion.py
python 09_knowledge_assistant/main.py
```

Enter a conversation ID to start or continue a saved conversation. Use a different ID for a separate conversation. Type `exit` or `quit` to stop. Rerun ingestion after changing documents, then restart the assistant so BM25 uses the updated corpus.

`graph.py` defines the graph but does not launch the chat by itself. Run `main.py` for interactive use. `retrieval.py` can also be run directly to compare retrieval modes.

## Ingestion flow

Files → loaders → Documents with source/category metadata → overlapping chunks → stable chunk IDs → Chroma.

PDF page numbers are made readable in metadata; CSV rows remain separate documents. Chunk IDs include source, position, and text. Indexing inserts new IDs and removes obsolete IDs while retaining unchanged ones. Chroma is generated inside this project and excluded from Git.

## Question flow

1. Resolve follow-up questions using recent conversation messages; reset per-question state.
2. Route greetings to a fixed answer and factual questions to retrieval.
3. Retrieve with hybrid search and rerank candidates. Grade useful chunks and retain accepted evidence across attempts.
4. Check whether the context can answer the whole question. If not, rewrite and retrieve again.
5. Generate an answer with inline source markers and a matching citation list.
6. Validate citation IDs, then use the model to check grounding and relevance.
7. Finish on success, or retry and eventually return a fallback. Save the answer in conversation history.

`MAX_ATTEMPTS` limits retrieval rounds to three. Model calls per round can be more than one. SQLite retains conversation checkpoints across process restarts; it does not automatically update the knowledge index.

## Revision points

- **BM25:** lexical matches, including product identifiers preserved by tokenization.
- **Hybrid retrieval:** weighted reciprocal-rank fusion combines rankings rather than raw similarity scores.
- **Reranking:** the cross-encoder scores query/document pairs after candidate retrieval.
- **Citations:** the current contract requires markers such as `[S1]` in the answer AND matching IDs in `citations`. Matching IDs alone do not prove that the claims are supported.
- **Verification:** LLM graders estimate relevance and support; they can make mistakes.

## Known limitations and verification

- Citation-format errors currently retry query rewriting/retrieval. Generation does not receive the verification feedback directly; a correct retrieved price can still end in fallback. The prompt includes an explicit citation example, but this does not guarantee compliance.
- Removing all supported content causes ingestion to exit without clearing the old collection. Do not assume an empty data folder means an empty index.
- BM25 is a startup snapshot. Restart the assistant after re-ingesting.
- Metadata-only changes on an unchanged chunk ID are not synchronized by the current new-ID-only insertion logic. Changing embedding models also requires a deliberate index rebuild.
- There is no automated evaluation implementation or project test suite yet. Previously checked: syntax and targeted offline logic cases. The latest live end-to-end behavior has not been revalidated for this commit.

This is a learning checkpoint, not a production-ready assistant. Source files and code are committed; `.env`, Chroma data, and SQLite conversation files stay local.
