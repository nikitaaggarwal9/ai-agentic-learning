from langchain_huggingface import HuggingFaceEmbeddings
import numpy as np

def main():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        encode_kwargs={"normalize_embeddings": True}
    )

    vector = embeddings.embed_query(
        "What is the refund policy?"
    )

    print(type(vector))
    print(len(vector))
    print(vector[:5])


    # A = np.array([3, 4])
    # B = np.array([6, 8])

    # # Dot product
    # dot_product = np.dot(A, B)

    # # Euclidean distance
    # distance = np.linalg.norm(A - B)

    # # Cosine similarity
    # cosine = dot_product / (
    #     np.linalg.norm(A) * np.linalg.norm(B)
    # )

    # print("Dot product:", dot_product)
    # print("Euclidean distance:", distance)
    # print("Cosine similarity:", cosine)


    documents = [
        "Refunds are available within 7 days.",
        "Orders are shipped within 48 hours.",
        "Python supports object-oriented programming.",
        "Customers can return damaged products.",
        "Payments can be made using UPI."
    ]

    # Convert documents into vectors
    document_vectors = np.array(
        embeddings.embed_documents(documents)
    )

    query = "How can I get my money back?"

    # Convert query into a vector
    query_vector = np.array(
        embeddings.embed_query(query)
    )

    # Dot product equals cosine similarity
    # because our embeddings are normalized
    scores = document_vectors @ query_vector

    # Sort indices by similarity, highest first
    ranked_indices = np.argsort(scores)[::-1]

    # Retrieve top 2 documents
    for index in ranked_indices[:2]:
        print("Document:", documents[index])
        print("Score:", round(float(scores[index]), 4))
        print()


if __name__ == "__main__":
    main()
