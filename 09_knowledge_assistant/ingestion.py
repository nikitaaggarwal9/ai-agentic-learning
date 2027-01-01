import hashlib
import json
from pathlib import Path

from langchain_core.documents import Document

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    CSVLoader
)

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from config import (
    DATA_DIR,
    CHROMA_DIR,
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    COLLECTION_NAME
)


def load_file(file_path: Path) -> list[Document]:
    """Choose a PDF, text, or CSV loader; skip unsupported file types."""

    extension = file_path.suffix.lower()

    if extension == ".pdf":
        loader = PyPDFLoader(str(file_path))

    elif extension == ".txt":
        loader = TextLoader(
            str(file_path),
            encoding="utf-8"
        )

    elif extension == ".csv":
        loader = CSVLoader(
            file_path=str(file_path)
        )

    else:
        return []

    return loader.load()


def get_category(file_path: Path) -> str:
    """Map the filename without its extension to a category for filtering."""


    categories = {
        "refund_policy": "refund",
        "shipping_policy": "shipping",
        "employee_handbook": "hr",
        "products": "product"
    }

    return categories.get(
        file_path.stem.lower(),
        "general"
    )


def load_documents() -> list[Document]:
    """Load supported files recursively and attach source, category, and page metadata."""

    documents = []

    for file_path in sorted(DATA_DIR.rglob("*")):

        if not file_path.is_file():
            continue

        loaded_docs = load_file(file_path)

        for doc in loaded_docs:

            doc.metadata["source"] = (
                file_path.relative_to(DATA_DIR).as_posix()
            )

            doc.metadata["category"] = get_category(
                file_path
            )

            # PDF loaders use zero-based page numbers
            if "page" in doc.metadata:
                doc.metadata["page_number"] = (
                    doc.metadata["page"] + 1
                )

        documents.extend(loaded_docs)

        if loaded_docs:
            print(
                f"Loaded {file_path.name}: "
                f"{len(loaded_docs)} documents"
            )

    return documents    


def split_documents(documents: list[Document]) -> list[Document]:
    """Split documents using configured sizes and discard empty chunks."""

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True
    )

    chunks = splitter.split_documents(documents)

    return [
        chunk for chunk in chunks
        if chunk.page_content.strip()
    ]


def generate_chunk_id(chunk: Document) -> str:
    """Hash source, position, and text so an unchanged chunk keeps the same ID."""

    identity = {
        "source": chunk.metadata["source"],
        "page": chunk.metadata.get("page", -1),
        "row": chunk.metadata.get("row", -1),
        "start_index": chunk.metadata.get(
            "start_index", 0
        ),
        "content": chunk.page_content
    }

    serialized = json.dumps(
        identity,
        sort_keys=True
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


def get_vector_store():
    """Set up normalized embeddings and open or create the persistent Chroma collection."""

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        encode_kwargs={
            "normalize_embeddings": True
        }
    )

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR)
    )


def index_documents(chunks: list[Document]):
    """Sync the collection: add new chunk IDs, keep existing ones, and delete stale ones."""

    vector_store = get_vector_store()

    # Generate unique IDs and attach metadata
    chunk_map = {}

    for chunk in chunks:

        chunk_id = generate_chunk_id(chunk)

        chunk.metadata["chunk_id"] = chunk_id

        chunk_map[chunk_id] = chunk

    # Get existing database IDs
    existing_ids = set(
        vector_store.get(
            include=[]
        )["ids"]
    )

    current_ids = set(chunk_map.keys())

    # Identify new and outdated chunks
    new_ids = sorted(current_ids - existing_ids)
    stale_ids = sorted(existing_ids - current_ids)

    # Insert only new chunks
    if new_ids:

        vector_store.add_documents(
            documents=[
                chunk_map[id_] for id_ in new_ids
            ],
            ids=new_ids
        )

    # Remove outdated chunks
    if stale_ids:
        vector_store.delete(ids=stale_ids)

    print("New chunks:", len(new_ids))
    print("Removed chunks:", len(stale_ids))
    print("Total chunks:", len(current_ids))


def ingest():
    """Run the pipeline: check the data folder, load files, split text, and sync Chroma."""

    if not DATA_DIR.is_dir():
        raise FileNotFoundError(
            f"Data directory not found: {DATA_DIR}"
        )

    documents = load_documents()

    if not documents:
        print("No supported documents found.")
        return

    chunks = split_documents(documents)

    if not chunks:
        print("No valid chunks generated.")
        return

    print("Total documents:", len(documents))
    print("Generated chunks:", len(chunks))

    index_documents(chunks)


if __name__ == "__main__":
    ingest()
