import re

from typing import Literal
from collections import defaultdict

from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from langchain_core.documents import Document

from ingestion import get_vector_store

from config import (
    FETCH_K,
    TOP_K,
    RERANKER_MODEL,
    SEMANTIC_WEIGHT,
    BM25_WEIGHT,
    RRF_CONSTANT
)


class RetrievalEngine:

    def __init__(self):

        """Open the vector store, load its chunks, and build BM25; defer loading the reranker."""
        self.vector_store = get_vector_store()

        self.documents = self.load_documents()

        self.bm25 = (
            BM25Okapi([
                self.tokenize(doc.page_content)
                for doc in self.documents
            ])
            if self.documents else None
        )

        self.reranker = None


    def load_documents(self) -> list[Document]:

        """Read stored chunk text and metadata from Chroma into Document objects."""
        data = self.vector_store.get(
            include=["documents", "metadatas"]
        )

        return [
            Document(
                page_content=content,
                metadata=metadata
            )
            for content, metadata in zip(
                data["documents"],
                data["metadatas"]
            )
        ]


    @staticmethod
    def tokenize(text: str) -> list[str]:

        """Lowercase text and extract tokens, preserving hyphenated IDs such as XZ-450."""
        return re.findall(
            r"[a-z0-9]+(?:-[a-z0-9]+)*",
            text.lower()
        )

    
    def semantic_search(
        self,
        query: str,
        k: int = FETCH_K,
        category: str | None = None
    ) -> list[Document]:

        """Find nearby document embeddings, optionally filtering by category."""
        search_filter = (
            {"category": category}
            if category else None
        )

        return self.vector_store.similarity_search(
            query,
            k=k,
            filter=search_filter
        )


    def keyword_search(
        self,
        query: str,
        k: int = FETCH_K,
        category: str | None = None
    ) -> list[Document]:


        """Rank chunks with BM25, apply category filtering, and skip chunks with no matching tokens."""
        if self.bm25 is None:
            return []

        query_tokens = self.tokenize(query)

        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )

        results = []

        for i in ranked_indices:

            doc = self.documents[i]

            if category and (
                doc.metadata.get("category") != category
            ):
                continue

            # Skip documents without matching query tokens
            if not set(query_tokens).intersection(
                self.tokenize(doc.page_content)
            ):
                continue

            results.append(doc)

            if len(results) >= k:
                break

        return results


    def hybrid_search(
        self,
        query: str,
        k: int = FETCH_K,
        category: str | None = None
    ) -> list[Document]:

        """Merge semantic and keyword rankings using weighted reciprocal rank fusion and chunk IDs."""
        semantic_docs = self.semantic_search(
            query, k, category
        )

        keyword_docs = self.keyword_search(
            query, k, category
        )

        scores = defaultdict(float)
        document_map = {}

        ranked_lists = [
            (semantic_docs, SEMANTIC_WEIGHT),
            (keyword_docs, BM25_WEIGHT)
        ]

        for documents, weight in ranked_lists:

            for rank, doc in enumerate(
                documents, start=1
            ):

                chunk_id = doc.metadata["chunk_id"]

                scores[chunk_id] += (
                    weight / (RRF_CONSTANT + rank)
                )

                document_map[chunk_id] = doc

        ranked_ids = sorted(
            scores,
            key=scores.get,
            reverse=True
        )

        return [
            document_map[chunk_id]
            for chunk_id in ranked_ids
        ]


    def rerank(
        self,
        query: str,
        documents: list[Document],
        k: int = TOP_K
    ) -> list[Document]:

        """Load the cross-encoder on first use, score query-document pairs, and return the top k."""
        if not documents:
            return []

        # Lazy initialization
        if self.reranker is None:
            self.reranker = CrossEncoder(
                RERANKER_MODEL
            )

        pairs = [
            (query, doc.page_content)
            for doc in documents
        ]

        scores = self.reranker.predict(pairs)

        ranked = sorted(
            zip(documents, scores),
            key=lambda item: item[1],
            reverse=True
        )

        return [
            doc for doc, score in ranked[:k]
        ]


    def retrieve(
        self,
        query: str,
        mode: Literal[
            "semantic", "hybrid", "advanced"
        ] = "advanced",
        category: str | None = None,
        k: int = TOP_K
    ) -> list[Document]:

        """Validate the request and select semantic search, hybrid search, or hybrid plus reranking."""
        if k <= 0:
            raise ValueError("k must be positive")

        if not query.strip():
            return []

        if mode == "semantic":

            return self.semantic_search(
                query, k, category
            )

        if mode not in ("hybrid", "advanced"):
            raise ValueError(
                f"Unsupported retrieval mode: {mode}"
            )

        candidates = self.hybrid_search(
            query,
            k=max(FETCH_K, k),
            category=category
        )

        if mode == "hybrid":
            return candidates[:k]

        return self.rerank(
            query,
            candidates,
            k=k
        )



if __name__ == "__main__":

    engine = RetrievalEngine()

    question = "What is the warranty for XZ-450?"

    for mode in [
        "semantic",
        "hybrid",
        "advanced"
    ]:

        print(f"\n--- {mode.upper()} ---")

        results = engine.retrieve(
            question,
            mode=mode,
            k=3
        )

        for i, doc in enumerate(results, start=1):

            print(f"\nResult {i}")
            print(doc.page_content)
            print("Source:", doc.metadata["source"])
            print("Category:", doc.metadata["category"])







