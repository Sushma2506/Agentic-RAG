# config/settings.py
# ─────────────────────────────────────────
# Central control panel for the entire app
# Change any value here → updates everywhere
# ─────────────────────────────────────────

import os
from dotenv import load_dotenv

# Load .env file first
load_dotenv()

# Base directory of the project (directory of this settings file's parent)
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# OCR configuration
GROQ_VISION_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"  # Updated to a valid vision model
OCR_CACHE_DIR = os.path.join(BASE_DIR, "ocr_cache")

# ─────────────────────────────────────────
# LLM SETTINGS
# ─────────────────────────────────────────

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = "llama-3.1-8b-instant"  # fast + free on Groq

# ─────────────────────────────────────────
# PINECONE SETTINGS
# ─────────────────────────────────────────

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX = "my-first-rag-1"
PINECONE_CLOUD = "aws"
PINECONE_REGION = "us-east-1"
PINECONE_DIMENSION = 384  # must match embedding model

# ─────────────────────────────────────────
# EMBEDDING SETTINGS
# ─────────────────────────────────────────

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ─────────────────────────────────────────
# COHERE SETTINGS
# ─────────────────────────────────────────

COHERE_API_KEY = os.getenv("COHERE_API_KEY")
COHERE_MODEL = "rerank-english-v3.0"

# ─────────────────────────────────────────
# RETRIEVAL SETTINGS
# ─────────────────────────────────────────

TOP_K_RETRIEVAL = 20  # how many chunks to fetch from Pinecone
TOP_K_RERANK = 5  # how many chunks to keep after reranking

# ─────────────────────────────────────────
# CACHE SETTINGS
# ─────────────────────────────────────────

CACHE_DB_PATH = "rag_cache.db"

# ─────────────────────────────────────────
# CHUNKING SETTINGS
# ─────────────────────────────────────────

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 50
