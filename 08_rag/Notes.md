# Milestone 08 — RAG revision notes

RAG means retrieving relevant information and giving it to a model to help generate an answer. So far, we have explored loading, splitting, embeddings, and vector search. A complete retrieval-to-answer pipeline is not implemented yet.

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

## Run and current limits

From the project root:

```bash
source .venv/bin/activate
python 08_rag/02_document_loaders.py
python 08_rag/03_text_splitting.py
```

Replace the filename for other lessons. Each script has a main guard, so importing it does not start its demo. Embedding lessons may download model files on first use; tiktoken may fetch tokenizer data. Vector indexes are generated locally and excluded from Git.

Only policy text is available. PDF/CSV/web loading, a complete RAG answer chain, and retrieval-quality evaluation remain future steps. Similarity results and chunk boundaries depend on the model, text, and settings.
