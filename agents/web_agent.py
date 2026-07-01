# agents/web_agent.py
# ─────────────────────────────────────────
# Web Agent — searches the internet
# for current or live information
# Used when documents cannot answer
# ─────────────────────────────────────────

import time
from duckduckgo_search import DDGS
from utils.llm_utils import get_llm


# ─────────────────────────────────────────
# STEP 1 — SEARCH THE WEB
# ─────────────────────────────────────────


def search_web(question: str, max_results: int = 5) -> list:
    """
    Searches DuckDuckGo and returns top results.
    DuckDuckGo is free — no API key needed.

    Returns a list of dicts:
    [{"title": "...", "body": "...", "href": "..."}]
    """

    print(f"  → Searching web for: {question}")

    try:
        # DDGS = DuckDuckGo Search client
        with DDGS() as ddgs:
            results = list(ddgs.text(question, max_results=max_results))
        print(f"  → Found {len(results)} web results")
        return results

    except Exception as e:
        # If web search fails — return empty list
        # Agent will handle the empty case gracefully
        print(f"  → Web search failed: {e}")
        return []


# ─────────────────────────────────────────
# STEP 2 — FORMAT RESULTS INTO CONTEXT
# ─────────────────────────────────────────


def format_web_results(results: list) -> str:
    """
    Converts raw web results into clean readable context.
    The LLM reads this context to generate an answer.

    Each result becomes:
    Source 1: [Title]
    [Body text]
    URL: [link]
    """

    if not results:
        return ""

    formatted = []

    for i, result in enumerate(results, start=1):
        # Extract fields safely — use empty string if missing
        title = result.get("title", "No title")
        body = result.get("body", "No content")
        url = result.get("href", "No URL")

        # Format each result as a numbered source
        formatted.append(f"Source {i}: {title}\n" f"{body}\n" f"URL: {url}")

    # Join all sources with a separator
    return "\n\n---\n\n".join(formatted)


# ─────────────────────────────────────────
# STEP 3 — GENERATE ANSWER FROM WEB
# ─────────────────────────────────────────


def generate_web_answer(question: str, context: str) -> str:
    """
    Sends question + web context to Groq LLM.
    Returns a synthesized answer from web results.

    Different prompt from RAG agent because:
    - Web results are messier than document chunks
    - We want the LLM to synthesize across sources
    - We want to mention sources in the answer
    """

    llm = get_llm()

    prompt = f"""You are a helpful research assistant. 
Use the following web search results to answer the question clearly and accurately.

IMPORTANT:
- Synthesize information from multiple sources when relevant
- If sources disagree — mention both perspectives
- If web results do not answer the question — say so clearly
- Keep the answer focused and concise
- Mention which source supports each key claim when possible

Web Search Results:
{context}

Question: {question}

Answer:"""

    response = llm.invoke(prompt)

    # .content gives us the actual text string
    return response.content.strip()


# ─────────────────────────────────────────
# STEP 4 — MAIN WEB AGENT FUNCTION
# ─────────────────────────────────────────


def run_web_agent(question: str, user_role=None) -> dict:
    """
    Main entry point for the Web Agent.
    Called by the orchestrator when question
    needs current or live information.

    Returns a dict with:
    - answer     : the final answer string
    - sources    : list of URLs used
    - total_time : how long this agent took
    - agent      : which agent answered (always "web" here)
    """

    print("\n🌐 Web Agent activated...")
    start = time.time()

    # Search the web for relevant results
    results = search_web(question, max_results=5)

    # If no results found — return early with helpful message
    if not results:
        return {
            "answer": "I could not find any relevant information on the web right now. Please try again later.",
            "sources": [],
            "total_time": time.time() - start,
            "agent": "web",
        }

    # Format results into readable context for LLM
    context = format_web_results(results)

    # Collect source URLs for transparency
    # Shows the user WHERE the answer came from
    sources = [
        {
            "title": r.get("title", "Unknown"),
            "url": r.get("href", "Unknown"),
        }
        for r in results
    ]

    # Generate answer using LLM + web context
    answer = generate_web_answer(question, context)

    total_time = time.time() - start

    print(f"  → Total: {total_time:.2f}s")

    return {
        "answer": answer,
        "sources": sources,
        "total_time": total_time,
        "agent": "web",
    }
