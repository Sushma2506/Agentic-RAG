# main.py
# ─────────────────────────────────────────
# Entry point for the entire RAG system
# Handles:
# 1. File ingestion into Pinecone
# 2. Question answering via orchestrator
# ─────────────────────────────────────────

import os
import sys
import time

from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore
from agents.rag_agent import get_embeddings

# Load .env file first — before anything else
load_dotenv(verbose=True)

# Reconfigure stdout for Windows utf-8 support
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

from config.settings import (
    PINECONE_API_KEY,
    PINECONE_INDEX,
    PINECONE_CLOUD,
    PINECONE_REGION,
    PINECONE_DIMENSION,
    EMBEDDING_MODEL,
)

from ui.file_picker import pick_file
from ingestion.file_loader import read_file
from ingestion.chunking import get_text_chunks
from utils.cache import init_cache
from agents.orchestrator import run_orchestrator, SessionStats


# ─────────────────────────────────────────
# STEP 1 — SETUP PINECONE INDEX
# ─────────────────────────────────────────


def setup_pinecone():
    """
    Connects to Pinecone and creates the index
    if it does not exist yet.
    Returns the index object ready to use.
    """
    pc = Pinecone(api_key=PINECONE_API_KEY)

    # Create index only if it does not exist
    if not pc.has_index(PINECONE_INDEX):
        print(f"Creating Pinecone index: {PINECONE_INDEX}")
        pc.create_index(
            name=PINECONE_INDEX,
            dimension=PINECONE_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(cloud=PINECONE_CLOUD, region=PINECONE_REGION),
        )

    return pc.Index(PINECONE_INDEX)


# ─────────────────────────────────────────
# STEP 2 — INGEST FILES INTO PINECONE
# ─────────────────────────────────────────


def ingest_files(file_paths: list, index, embeddings) -> int:
    """
    Reads all selected files, chunks them,
    and uploads to Pinecone.
    Returns total number of chunks indexed.
    """

    all_sections = []

    for file_path in file_paths:
        print(f"\n📄 Reading: {file_path}")

        # Get file extension for metadata
        file_type = file_path.split(".")[-1].lower()

        # Read file into sections
        sections = read_file(file_path)

        # Tag each section with its file type
        for section in sections:
            section["metadata"]["file_type"] = file_type

        all_sections.extend(sections)
        print(f"   → {len(sections)} sections extracted")

    print(f"\n✅ Total sections from all files: {len(all_sections)}")

    # Chunk all sections using semantic + recursive chunking
    chunks = get_text_chunks(all_sections, embeddings)
    print(f"✅ Total chunks created: {len(chunks)}")

    # Upload chunks to Pinecone
    vectorstore = PineconeVectorStore(index=index, embedding=embeddings)
    vectorstore.add_texts(
        texts=[c["text"] for c in chunks], metadatas=[c["metadata"] for c in chunks]
    )

    print("✅ Indexing complete.")
    return len(chunks)


# ─────────────────────────────────────────
# STEP 3 — HANDLE EXISTING INDEX
# ─────────────────────────────────────────


def check_existing_index(index) -> int:
    """
    Checks if Pinecone index already has vectors.
    Asks user whether to clear and re-index or keep existing.
    Returns current vector count after decision.
    """

    stats = index.describe_index_stats()
    vector_count = stats.get("total_vector_count", 0)

    if vector_count == 0:
        return 0

    print(f"\n⚠️  Index already contains {vector_count:,} vectors.")
    choice = input("Clear and re-index? (y/n): ")

    if choice.lower() != "y":
        print(f"Keeping existing {vector_count:,} vectors.")
        return vector_count

    # Clear the index
    print("Clearing index", end="")
    index.delete(delete_all=True)

    # Wait for Pinecone to finish clearing
    for _ in range(20):
        time.sleep(2)
        stats = index.describe_index_stats()
        vector_count = stats.get("total_vector_count", 0)
        print(".", end="", flush=True)
        if vector_count == 0:
            break

    print(f" done!")

    # Extra wait for Pinecone to fully reset
    time.sleep(10)
    return 0


# ─────────────────────────────────────────
# STEP 4 — QUESTION ANSWERING LOOP
# ─────────────────────────────────────────


def run_query_loop():
    """
    Main question answering loop.
    Sends every question to the orchestrator.
    Orchestrator decides which agent handles it.
    Tracks session stats across all questions.
    """

    # Track session stats
    stats = SessionStats()

    print("\n" + "=" * 50)
    print("🤖 Multi-Agent RAG System Ready!")
    print("   Type your question below.")
    print("   Type 'quit' to exit.")
    print("=" * 50)

    while True:
        question = input("\n❓ Your question: ").strip()

        # Exit commands
        if question.lower() in ["exit", "quit", "bye", "goodbye", "q"]:
            stats.print_summary()
            print("\nGoodbye! 👋")
            break

        # Skip empty input
        if not question:
            print("⚠️  Please enter a question.")
            continue

        # Send question to orchestrator
        # Orchestrator handles:
        # cache check → routing → agent → save to cache
        result = run_orchestrator(question)

        # Print the answer
        print(f"\n{'─'*50}")
        print(f"🤖 Agent used : {result['agent'].upper()}")
        print(f"⏱️  Time taken : {result['total_time']:.2f}s")
        print(f"🔥 Tokens used: {result['tokens_used']:,}")
        print(f"{'─'*50}")
        print(f"\n💬 Answer:\n{result['answer']}")

        # Show sources if available
        if result.get("sources"):
            print(f"\n📚 Sources:")
            for i, source in enumerate(result["sources"][:3], start=1):
                # Web sources have URLs
                if "url" in source:
                    print(f"  {i}. {source.get('title', 'Unknown')} → {source['url']}")
                # Document sources have file info
                else:
                    page_info = f"page {source['page']}" if source.get("page") else ""
                    slide_info = (
                        f"slide {source['slide']}" if source.get("slide") else ""
                    )
                    location = page_info or slide_info or ""
                    print(
                        f"  {i}. {source.get('source', 'unknown')} {location}".strip()
                    )

        # Update session stats
        stats.update(result)


# ─────────────────────────────────────────
# MAIN ENTRY POINT
# ─────────────────────────────────────────

if __name__ == "__main__":

    # Initialize cache database
    init_cache()

    # Load embeddings once at startup
    # Agents will reuse this instead of reloading
    embeddings = get_embeddings()

    # Connect to Pinecone
    index = setup_pinecone()

    # Check existing vectors — ask to clear or keep
    vector_count = check_existing_index(index)

    if vector_count == 0:
        # Pick files and index them
        file_paths = pick_file()
        ingest_files(file_paths, index, embeddings)
    else:
        print(f"\n✅ Using existing {vector_count:,} vectors.")
        print("   Upload new files? Pick them now or press Cancel to skip.")

        # Give user option to add more files
        try:
            extra_files = pick_file()
            if extra_files:
                ingest_files(extra_files, index, embeddings)
        except SystemExit:
            # User cancelled file picker — that is fine
            print("   No new files added.")

    # Start question answering loop
    run_query_loop()
