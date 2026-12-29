from pathlib import Path
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

def main():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        encode_kwargs={"normalize_embeddings": True}
    )

    documents = [
        Document(
            page_content="Refunds are available within 7 days.",
            metadata={"category": "refund", "source": "policy.txt"}
        ),
        Document(
            page_content="Orders are shipped within 48 hours.",
            metadata={"category": "shipping", "source": "policy.txt"}
        ),
        Document(
            page_content="All refunds require human approval.",
            metadata={"category": "refund", "source": "policy.txt"}
        ),
        Document(
            page_content="Payments can be made using UPI.",
            metadata={"category": "payment", "source": "payment.txt"}
        )
    ]

    ids = ["doc_1", "doc_2", "doc_3", "doc_4"]


    # Build from the sample documents so a saved index is not required.
    faiss_db = FAISS.from_documents(documents, embeddings, ids=ids)
    index_path = Path(__file__).parent / "faiss_index"
    faiss_db.save_local(str(index_path))

    # To reload an index YOU created and trust:
    # faiss_db = FAISS.load_local(
    #     str(index_path), embeddings, allow_dangerous_deserialization=True
    # )
    # The saved docstore uses pickle: never enable this for an untrusted index.

    results = faiss_db.similarity_search_with_score(
        "How can I get a refund?",
        k=2
    )

    for doc, score in results:
        print(doc.page_content)
        print("Squared L2 distance (lower is closer):", score)




if __name__ == "__main__":
    main()
