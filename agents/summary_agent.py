# agents/summary_agent.py
# ─────────────────────────────────────────
# Summary Agent — fetches more chunks than
# RAG agent and summarizes the full document
# Used when user wants an overview or
# key points instead of a specific answer
# ─────────────────────────────────────────

import time
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone

from config.settings import (
    PINECONE_API_KEY,
    PINECONE_INDEX,
    EMBEDDING_MODEL,
)
from utils.llm_utils import get_llm, extract_filters_from_question
from agents.rag_agent import get_vectorstore, build_pinecone_filter


# ─────────────────────────────────────────
# STEP 1 — FETCH MORE CHUNKS FOR SUMMARY
# ─────────────────────────────────────────


def fetch_chunks_for_summary(
    question: str, vectorstore, search_filter: dict, k: int = 15
) -> list:
    """
    Fetches more chunks than the RAG agent.
    RAG uses 5 chunks — summary uses 15.
    More chunks = wider view of the document.

    k=15 gives enough context for a good summary
    without overloading the LLM context window.
    """

    print(f"  → Fetching {k} chunks for summary...")

    results = vectorstore.similarity_search(
        question, k=k, filter=search_filter if search_filter else None
    )

    print(f"  → {len(results)} chunks fetched")
    return results


# ─────────────────────────────────────────
# STEP 2 — GENERATE SUMMARY
# ─────────────────────────────────────────


def generate_summary(question: str, context: str) -> str:
    """
    Sends question + large context to Groq LLM.
    Asks LLM to write a clear structured summary.

    The prompt is different from RAG agent:
    - RAG prompt → find specific answer
    - Summary prompt → give overview and key points
    """

    llm = get_llm()

    prompt = f"""You are a document summarization expert.
Read the following document content carefully and provide a clear, structured summary.

IMPORTANT:
- Start with a one paragraph overview
- Then list the key points clearly
- Keep language simple and clear
- Do not add information that is not in the context
- If context is too limited to summarize — say so honestly

Document Content:
{context}

User Request: {question}

Provide your summary in this structure:

OVERVIEW:
[One paragraph overview]

KEY POINTS:
[Bullet points of main ideas]

Answer:"""

    response = llm.invoke(prompt)

    # .content gives us the actual text string
    return response.content.strip()


# ─────────────────────────────────────────
# STEP 3 — MAIN SUMMARY AGENT FUNCTION
# ─────────────────────────────────────────


def run_summary_agent(question: str, user_role=None) -> dict:
    """
    Main entry point for the Summary Agent.
    Called by the orchestrator when user wants
    an overview or summary of documents.

    Returns a dict with:
    - answer     : the structured summary string
    - sources    : list of source metadata
    - total_time : how long this agent took
    - agent      : which agent answered (always "summary" here)
    """

    print("\n📝 Summary Agent activated...")
    start = time.time()

    # Connect to Pinecone
    vectorstore = get_vectorstore()

    # Extract filters — user might say
    # "summarize the onboarding PDF"
    # so we still need to filter correctly
    detected = extract_filters_from_question(question, user_role=user_role)

    # Convert to Pinecone filter format
    pinecone_filter = build_pinecone_filter(detected)

    # Fetch more chunks than RAG agent
    # 15 chunks gives a wider view of the document
    chunks = fetch_chunks_for_summary(question, vectorstore, pinecone_filter, k=15)

    # If nothing found — return early
    if not chunks:
        return {
            "answer": "I could not find any documents to summarize. Please make sure your documents are indexed.",
            "sources": [],
            "total_time": time.time() - start,
            "agent": "summary",
        }

    # Build context from all fetched chunks
    context = "\n\n".join([chunk.page_content for chunk in chunks])

    print(f"  → Context: {len(context):,} characters")

    # Collect source metadata for transparency
    sources = []
    seen = set()  # track unique sources so we dont repeat them

    for chunk in chunks:
        # Build a unique key for each source
        source_key = (
            chunk.metadata.get("source"),
            chunk.metadata.get("page"),
            chunk.metadata.get("slide"),
        )

        # Only add each unique source once
        if source_key not in seen:
            seen.add(source_key)
            sources.append(
                {
                    "source": chunk.metadata.get("source", "unknown"),
                    "page": chunk.metadata.get("page"),
                    "slide": chunk.metadata.get("slide"),
                    "file_type": chunk.metadata.get("file_type"),
                }
            )

    # Generate the summary using LLM
    answer = generate_summary(question, context)

    total_time = time.time() - start

    print(f"  → Total: {total_time:.2f}s")

    return {
        "answer": answer,
        "sources": sources,
        "total_time": total_time,
        "agent": "summary",
    }
