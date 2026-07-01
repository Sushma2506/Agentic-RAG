# agents/rag_agent.py
# ─────────────────────────────────────────
# RAG Agent — searches Pinecone documents
# and returns answers based on context
# ─────────────────────────────────────────

import time
import cohere
from datetime import datetime, timezone, timedelta
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone

from config.settings import (
    PINECONE_API_KEY,
    PINECONE_INDEX,
    COHERE_API_KEY,
    COHERE_MODEL,
    EMBEDDING_MODEL,
    TOP_K_RETRIEVAL,
    TOP_K_RERANK,
)
from utils.llm_utils import get_llm, extract_filters_from_question


# ─────────────────────────────────────────
# STEP 1 — SETUP CONNECTIONS
# ─────────────────────────────────────────


# Load embedding model ONCE when module loads
# Not every time a question is asked
# This saves 5-10 seconds per question
_embeddings = None
_vectorstore = None


def get_embeddings():
    """
    Returns the embedding model.
    Creates it only once — reuses after that.
    Think of it like turning on a machine once
    and leaving it running instead of restarting every time.
    """
    global _embeddings
    if _embeddings is None:
        print("⚙️  Loading embedding model (one time only)...")
        _embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return _embeddings


def get_vectorstore():
    """
    Returns the vector store connection.
    Creates it only once — reuses after that.
    """
    global _vectorstore
    if _vectorstore is None:
        embeddings = get_embeddings()
        pc = Pinecone(api_key=PINECONE_API_KEY)
        index = pc.Index(PINECONE_INDEX)
        _vectorstore = PineconeVectorStore(index=index, embedding=embeddings)
    return _vectorstore


def get_cohere_client():
    """
    Creates and returns a Cohere client.
    Used for re-ranking retrieved documents.
    """
    return cohere.Client(COHERE_API_KEY)


# ─────────────────────────────────────────
# STEP 2 — BUILD PINECONE FILTER
# ─────────────────────────────────────────


def build_pinecone_filter(detected: dict) -> dict:
    """
    Converts detected filters into Pinecone filter format.
    Pinecone needs filters in a specific structure to work.

    Example:
    detected = {"source": "report", "slide": 3}
    pinecone_filter = {"source": {"$eq": "report"}, "slide": {"$eq": 3}}
    """
    pinecone_filter = {}

    # Each key uses $eq (equals) operator in Pinecone
    simple_keys = ["source", "file_type", "page", "slide", "table_num", "content_type"]

    for key in simple_keys:
        if detected.get(key):
            pinecone_filter[key] = {"$eq": detected[key]}

    # Exact date filter
    if detected.get("date_ingested"):
        pinecone_filter["date_ingested"] = {"$eq": detected["date_ingested"]}

    # Date range filter — "last N days"
    # Builds a list of dates and uses $in operator
    if detected.get("days"):
        days_ago = int(detected["days"])
        date_range = [
            (datetime.now(timezone.utc) - timedelta(days=i)).strftime("%Y-%m-%d")
            for i in range(days_ago)
        ]
        pinecone_filter["date_ingested"] = {"$in": date_range}

    return pinecone_filter


# ─────────────────────────────────────────
# STEP 3 — RETRIEVE AND RERANK
# ─────────────────────────────────────────


def retrieve_and_rerank(question: str, vectorstore, co, search_filter: dict):
    """
    Step 1 — Fetch top K chunks from Pinecone using vector similarity
    Step 2 — Re-rank them with Cohere for better accuracy

    Why two steps?
    Vector search is fast but not perfect.
    Re-ranking reads the actual text and picks the truly best chunks.
    Think of it like:
    - Vector search = fast shortlist of candidates
    - Re-ranking = careful interview of each candidate
    """

    # Fetch top 20 similar chunks from Pinecone
    retrieved = vectorstore.similarity_search_with_score(
        question, k=TOP_K_RETRIEVAL, filter=search_filter if search_filter else None
    )

    if not retrieved:
        return []

    # Re-rank using Cohere — keeps only top 5
    rerank_results = co.rerank(
        query=question,
        documents=[doc.page_content for doc, score in retrieved],
        top_n=TOP_K_RERANK,
        model=COHERE_MODEL,
    )

    # Return re-ranked documents in new order
    reranked = [retrieved[result.index] for result in rerank_results.results]
    return reranked


# ─────────────────────────────────────────
# STEP 4 — GENERATE ANSWER
# ─────────────────────────────────────────


def generate_answer(question: str, context: str) -> str:
    """
    Sends the question + context to Groq LLM.
    Returns the answer as a string.

    The prompt tells the LLM to ONLY use the context.
    This prevents hallucination — making up answers.
    """
    llm = get_llm()

    prompt = f"""You are a helpful assistant. Use ONLY the following context to answer the question.

IMPORTANT:
- Read ALL the context carefully before answering
- If the answer is not in the context — say "I don't know based on the provided documents"
- Never make up an answer
- Be clear and concise

Context:
{context}

Question: {question}

Think step by step:
1. What exactly is the question asking?
2. Find the specific answer in the context
3. Give a direct, clear answer

Answer:"""

    response = llm.invoke(prompt)

    # .content gives us the actual text string
    return response.content.strip()


# ─────────────────────────────────────────
# STEP 5 — MAIN RAG AGENT FUNCTION
# ─────────────────────────────────────────


def run_rag_agent(question: str, user_role=None) -> dict:
    """
    Main entry point for the RAG agent.
    Called by the orchestrator when question
    needs to be answered from documents.

    Returns a dict with:
    - answer        : the final answer string
    - sources       : list of source metadata
    - retrieval_time: how long retrieval took
    - total_time    : total time for this agent
    - agent         : which agent answered (always "rag" here)
    """

    print("\n📚 RAG Agent activated...")
    start = time.time()

    # Connect to Pinecone and Cohere
    vectorstore = get_vectorstore()
    co = get_cohere_client()

    # Extract metadata filters from question
    detected = extract_filters_from_question(question, user_role=user_role)

    # Convert to Pinecone filter format
    pinecone_filter = build_pinecone_filter(detected)

    # Retrieve and re-rank documents
    reranked_docs = retrieve_and_rerank(question, vectorstore, co, pinecone_filter)

    retrieval_time = time.time()

    # If nothing found — return early
    if not reranked_docs:
        return {
            "answer": "I could not find any relevant information in your documents.",
            "sources": [],
            "retrieval_time": retrieval_time - start,
            "total_time": time.time() - start,
            "agent": "rag",
        }

    # Build context from re-ranked chunks
    context = "\n\n".join([doc.page_content for doc, score in reranked_docs])

    # Collect source metadata for transparency
    # Shows the user WHERE the answer came from
    sources = []
    for doc, score in reranked_docs:
        sources.append(
            {
                "source": doc.metadata.get("source", "unknown"),
                "page": doc.metadata.get("page"),
                "slide": doc.metadata.get("slide"),
                "file_type": doc.metadata.get("file_type"),
                "score": round(float(score), 3),
            }
        )

    print(f"  → {len(reranked_docs)} chunks retrieved and re-ranked")
    print(f"  → Context: {len(context):,} characters")

    # Generate the answer using LLM
    answer = generate_answer(question, context)

    total_time = time.time()

    print(f"  → Retrieval: {retrieval_time - start:.2f}s")
    print(f"  → Generation: {total_time - retrieval_time:.2f}s")
    print(f"  → Total: {total_time - start:.2f}s")

    return {
        "answer": answer,
        "sources": sources,
        "retrieval_time": retrieval_time - start,
        "total_time": total_time - start,
        "agent": "rag",
    }
