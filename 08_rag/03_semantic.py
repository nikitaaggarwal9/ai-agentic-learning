from pathlib import Path
from langchain_community.document_loaders import TextLoader
from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings


def main():
    documents = TextLoader(
        str(Path(__file__).parent / "data" / "policy.txt"), encoding="utf-8"
    ).load()
    # First use may download the embedding model.
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    splitter = SemanticChunker(
        embeddings,
        breakpoint_threshold_type="percentile",
        breakpoint_threshold_amount=95,
    )
    # Split at unusually large changes in sentence-embedding distance.
    for chunk in splitter.split_documents(documents):
        print(chunk.page_content)


if __name__ == "__main__":
    main()
