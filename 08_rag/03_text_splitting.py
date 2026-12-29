from pathlib import Path
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter


def show_chunks(chunks):
    for chunk in chunks:
        print(chunk.page_content)
        print(chunk.metadata)
        print("-" * 30)


def main():
    text = """
Delivered orders are eligible for refunds, Refund requests must be submitted within 7 days.

All refunds require human approval.
"""
    # This splitter only breaks at the separator: paragraphs can exceed chunk_size.
    splitter = CharacterTextSplitter(separator="\n\n", chunk_size=16, chunk_overlap=10)
    print("Character splitting:")
    for chunk in splitter.split_text(text):
        print(chunk)

    documents = TextLoader(
        str(Path(__file__).parent / "data" / "policy.txt"), encoding="utf-8"
    ).load()

    # Recursive splitting tries progressively smaller separators.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=80, chunk_overlap=15, add_start_index=True
    )
    print("\nRecursive splitting:")
    show_chunks(splitter.split_documents(documents))

    # This counts cl100k_base tokens, not characters or every model's exact tokens.
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base", chunk_size=200, chunk_overlap=30
    )
    print("\nToken-based splitting:")
    show_chunks(splitter.split_documents(documents))


if __name__ == "__main__":
    main()
