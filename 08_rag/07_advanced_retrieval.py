from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.retrievers import EnsembleRetriever
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_chroma import Chroma
from rag_setup import create_model, create_embeddings


def show_results(label, documents):
    print(f"\n{label}:")
    for document in documents:
        print(document.page_content)


def main():
    from sentence_transformers import CrossEncoder

    documents = [
        Document(page_content="Motor XZ-450 has a two-year warranty."),
        Document(page_content="Motor AB-200 has a one-year warranty."),
        Document(page_content="Damaged products can be returned."),
        Document(page_content="Refunds are processed within 7 days."),
        Document(page_content="Orders are shipped within 48 hours."),
    ]
    # BM25 matches lexical terms; lowercase keeps casing consistent.
    bm25 = BM25Retriever.from_documents(
        documents, preprocess_func=lambda text: text.lower().split()
    )
    bm25.k = 2
    show_results("BM25", bm25.invoke("XZ-450 warranty"))

    # This separate in-memory collection contains motor examples, not company policy.
    store = Chroma.from_documents(
        documents, create_embeddings(), collection_name="retrieval_demo"
    )
    semantic = store.as_retriever(search_kwargs={"k": 3})
    hybrid = EnsembleRetriever(retrievers=[bm25, semantic], weights=[0.4, 0.6])
    question = "What is the warranty for XZ-450?"
    show_results("Hybrid", hybrid.invoke(question))

    mmr = store.as_retriever(
        search_type="mmr", search_kwargs={"k": 3, "fetch_k": 5, "lambda_mult": 0.5}
    )
    show_results("MMR", mmr.invoke("What is the warranty policy?"))

    model = create_model()
    rewrite_prompt = ChatPromptTemplate.from_template(
        "Rewrite into a clear search query. Preserve intent and identifiers. "
        "Do not answer; return only the query. Question: {question}"
    )
    rewrite_chain = rewrite_prompt | model | StrOutputParser()
    rewritten = rewrite_chain.invoke({"question": "Can I get my money back?"})
    print("\nRewritten query:", rewritten)
    show_results("Rewritten search", semantic.invoke(rewritten))

    multi_query = MultiQueryRetriever.from_llm(
        retriever=semantic, llm=model, include_original=True
    )
    show_results("Multi-query", multi_query.invoke("Can I get my money back?"))

    # A cross-encoder scores each query-document pair after candidate retrieval.
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    candidates = hybrid.invoke(question)
    if candidates:
        scores = reranker.predict([(question, doc.page_content) for doc in candidates])
        ranked = sorted(zip(candidates, scores), key=lambda item: item[1], reverse=True)
        for doc, score in ranked[:2]:
            print("Reranked:", doc.page_content, "Score:", float(score))


if __name__ == "__main__":
    main()
