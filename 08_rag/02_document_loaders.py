from pathlib import Path
from langchain_community.document_loaders import DirectoryLoader, TextLoader

# Resolve paths relative to this lesson, not the terminal's current folder.
DATA_DIR = Path(__file__).parent / "data"


def main():
    documents = TextLoader(str(DATA_DIR / "policy.txt"), encoding="utf-8").load()
    print(documents[0].page_content)
    print(documents[0].metadata)

    loader = DirectoryLoader(
        str(DATA_DIR),
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    print("Text documents:", len(loader.load()))

    # Alternatives once those files are supplied:
    # PyPDFLoader(str(DATA_DIR / "handbook.pdf")).load()
    # CSVLoader(str(DATA_DIR / "products.csv")).load()
    # WebBaseLoader("https://example.com").load()
    # Import each alternative from langchain_community.document_loaders first.


if __name__ == "__main__":
    main()
