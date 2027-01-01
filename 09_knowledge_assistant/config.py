from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Project directories
BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"

# Models
LLM_MODEL = "openai/gpt-oss-20b"

EMBEDDING_MODEL = (
    "sentence-transformers/all-MiniLM-L6-v2"
)

RERANKER_MODEL = (
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

# Chunking configuration
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100

# Database configuration
COLLECTION_NAME = "knowledge_base"

# Retrieval configuration
FETCH_K = 10
TOP_K = 4

# Agent execution limits
MAX_ATTEMPTS = 3

# Hybrid retrieval weights
SEMANTIC_WEIGHT = 0.6
BM25_WEIGHT = 0.4

# Reciprocal Rank Fusion constant
RRF_CONSTANT = 60

MEMORY_DB = BASE_DIR / "memory.db"