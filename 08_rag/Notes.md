# Milestone 08 — RAG revision notes

RAG means retrieving relevant information and giving it to a model to help generate an answer. We have progressed from loading and vector search to basic RAG, advanced retrieval, evaluation, and a bounded agentic workflow.

## 02 — Document loaders

File: `02_document_loaders.py`.

- Loaders turn sources into `Document` objects: `page_content` holds text; `metadata` holds details such as source or page.
- `TextLoader` reads the policy file; `DirectoryLoader` finds matching text files.
- PDF, CSV, and web loaders are alternatives shown in comments. Only `data/policy.txt` is currently supplied.
- Paths use the lesson file's directory, so running from the project root works too.

## 03 — Text splitting

File: `03_text_splitting.py`.

| Splitter | How it works |
| --- | --- |
| `CharacterTextSplitter` | Splits at the chosen separator and merges pieces. A paragraph can exceed the target chunk size if it contains no separator. |
| `RecursiveCharacterTextSplitter` | Tries progressively smaller separators to break long passages. |
| `from_tiktoken_encoder()` | Measures chunk length using the selected tokenizer rather than character count. |

- `chunk_size` sets a target size; `chunk_overlap` allows shared context between nearby chunks, not guaranteed exact overlap.
- `split_text()` returns strings; `split_documents()` returns Documents with metadata.
- `add_start_index=True` records a chunk's character offset in the original text.
- `cl100k_base` is the selected tokenizer; it is not every model's exact tokenization.

File: `03_semantic.py`.

- `SemanticChunker` compares sentence embeddings and splits at large changes in meaning.
- The percentile threshold of 95 selects unusually large distance changes; it does not mean 95% accuracy.
- It needs loaded documents and an embedding model. Chunk sizes are not fixed, and short text may produce very few chunks.

## 04 — Embeddings and similarity

File: `04_embeddings.py`.

- Embeddings represent text as numeric vectors for similarity comparisons.
- `embed_query()` embeds one query; `embed_documents()` embeds a list of texts.
- This lesson uses `all-MiniLM-L6-v2`, which produces 384-dimensional vectors.
- Normalized vectors have length approximately one, so their dot product equals cosine similarity.
- `document_vectors @ query_vector` scores each document. Sorting descending retrieves the highest-scoring examples.
- A high score means similarity, not proof that a document answers the question correctly.

## 05 — Vector stores

A vector store connects embeddings to the original documents and metadata. Use the same embedding model and compatible settings when indexing and querying.

### FAISS — `05_vector_databases.py`

- `FAISS.from_documents()` creates an index; this example builds it before saving, so no pre-existing index is required.
- `save_local()` saves the index and document mapping under `faiss_index/`.
- `similarity_search_with_score()` returns documents and raw scores. This example uses squared L2 distance: lower is closer.
- Reloading with `allow_dangerous_deserialization=True` reads pickle data. Only use it for an index you created and trust; the reload example stays commented out.

### Chroma — `05_chroma.py`

- Chroma stores a named collection in this lesson's `chroma_db/` directory.
- Explicit IDs identify documents; reusing them through this integration updates the same records rather than creating random-ID copies.
- Metadata filters restrict candidates: equality for one category, `$in` for alternatives, `$and` for multiple conditions.
- The script demonstrates each filter with a separate search. Retrieval returns documents; it does not generate an answer.

## 06 — Basic RAG

File: `06_basic_rag.py`; shared setup: `rag_setup.py`.

- Flow: question → retrieve policy chunks → format context → prompt → model → text answer.
- `RunnablePassthrough()` preserves the question while the other branch retrieves context.
- The prompt asks the model to use only context and admit missing information. This instruction is not a guarantee of correctness.
- `rag_setup.py` holds the shared model, embeddings, policy loading, and Chroma setup so evaluation and agentic RAG use the same source.
- The policy collection is synchronized on setup: current chunks replace their IDs and obsolete IDs are removed. The small lesson re-embeds chunks each time; this is not an optimized production ingestion pipeline.

## 07 — Advanced retrieval

File: `07_advanced_retrieval.py`. This uses separate motor examples, not the policy collection.

| Concept | Revision note |
| --- | --- |
| BM25 | Lexical matching: useful for exact terms and product IDs. This example lowercases and splits on whitespace. |
| Hybrid retrieval | Combines BM25 and semantic ranked results. Ensemble weights control reciprocal-rank contributions, not an average of raw similarity scores. |
| MMR | Balances query relevance with diversity. `fetch_k` is the candidate pool; `k` is the returned count. |
| Query rewriting | An LLM reformulates the search query while trying to preserve intent and identifiers. Inspect it for drift. |
| Multi-query retrieval | Generates alternative queries, searches them, and combines unique results. It can increase model and retrieval work. |
| Cross-encoder reranking | Scores question-document pairs after retrieval; higher scores rank first here. Scores are not guaranteed probabilities. |

The script prints each approach separately. Retrieval quality depends on the corpus; reranking cannot recover documents that were never retrieved.

## 08 — RAG evaluation

File: `08_rag_evaluation.py`.

- Four labelled questions supply reference answers from the policy.
- For each question, capture `user_input`, `retrieved_contexts`, generated `response`, and `reference` in an `EvaluationDataset`.
- Generate with the exact documents recorded for evaluation, rather than retrieving again and possibly scoring different context.

| Metric | What it estimates |
| --- | --- |
| Faithfulness | Whether answer claims are supported by retrieved context. |
| Response relevancy | Whether the answer addresses the question. |
| Context precision with reference | Whether useful retrieved chunks are ranked ahead of less useful ones. |
| Context recall | How much information needed for the reference answer appears in retrieved context. |

Groq is explicitly wrapped as the judge and local HuggingFace embeddings supply embedding-based metrics. One evaluation worker reduces concurrency; it does not remove rate limits. The same model generates and judges, so scores are not independent proof of quality.

Results are saved to `rag_evaluation_results.csv`. Failed metric calls raise errors instead of silently producing missing scores. Four examples are a learning check, not a robust benchmark. Ragas 0.4.4 still supports these legacy metric/wrapper APIs but emits deprecation warnings; migration is a future version-specific step.

## 09 — Agentic RAG

File: `09_agentic_rag.py`.

Flow: router → retrieve → grade documents → generate → verify answer → finish.

- Greetings/small talk can route to a fixed direct answer without retrieval.
- Irrelevant retrieved documents are filtered by an LLM grader.
- If no useful context is found, rewrite the search query and retrieve again.
- If an answer is judged unsupported, rewrite/retrieve again instead of immediately returning it.
- `attempts` counts retrieval rounds; after three rounds the workflow uses a fallback when needed.
- LLM graders can make mistakes: “grounded” means the judge accepted the answer, not that factual correctness is proven.
- `build_graph(model, retriever)` accepts dependencies so paths can be checked with simulated responses.
- Streaming reports completed nodes from one execution; running both `invoke()` and `stream()` would execute the workflow twice.

## Run and current limits

From the project root:

```bash
source .venv/bin/activate
python 08_rag/06_basic_rag.py
```

Type `exit` or `quit` to stop the basic chat. Replace the filename for other lessons. Main guards prevent demos from running on import. Paths resolve relative to this folder. Embedding/reranking models and tokenizer data may download on first use.

Lessons 06–09 make live model calls when run; evaluation and agentic RAG can make many calls and send configured traces. Generated databases, indexes, and evaluation CSVs are ignored by Git. Only policy text is supplied; PDF/CSV/web alternatives remain examples. Live end-to-end scores and retrieval quality have not been verified by this review.

References: [Ragas 0.4.4 evaluation](https://docs.ragas.io/en/v0.4.4/getstarted/rag_eval/).
