from pathlib import Path
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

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


    chroma_db = Chroma(
        collection_name="support_documents",
        embedding_function=embeddings,
        persist_directory=str(Path(__file__).parent / "chroma_db")
    )

    chroma_db.add_documents(
        documents=documents,
        ids=ids
    )

    chroma_db.add_documents(
        documents=[
            Document(
                page_content="Products have a one-year warranty.",
                metadata={"category": "warranty"}
            )
        ],
        ids=["doc_5"]
    )

    # These filters constrain candidate documents before returning nearest matches.
    filters = {
        "Refund only": {"category": "refund"},
        "Refund or shipping": {"category": {"$in": ["refund", "shipping"]}},
        "Refund from policy": {"$and": [
            {"category": "refund"}, {"source": "policy.txt"}
        ]},
    }
    for label, metadata_filter in filters.items():
        print(label)
        results = chroma_db.similarity_search("What are the rules?", k=2, filter=metadata_filter)
        for doc in results:
            print(doc.page_content)


if __name__ == "__main__":
    main()
