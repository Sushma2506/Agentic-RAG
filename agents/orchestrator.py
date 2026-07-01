# agents/orchestrator.py
# ─────────────────────────────────────────
# Orchestrator — the brain of the system
# Receives every question and decides:
# 1. Check cache first
# 2. Route to the right agent
# 3. Save result to cache
# 4. Return final answer
# ─────────────────────────────────────────

import time
import tiktoken

from utils.llm_utils import detect_question_type
from utils.cache import get_cached_answer, save_to_cache, init_cache
from agents.rag_agent import run_rag_agent
from agents.web_agent import run_web_agent
from agents.summary_agent import run_summary_agent


# ─────────────────────────────────────────
# STEP 1 — TOKEN COUNTER
# ─────────────────────────────────────────

# Load tokenizer once at module level
# cl100k_base works well for estimating tokens
# across different models
tokenizer = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """
    Counts how many tokens a text string uses.
    Used to track token usage per request.
    """
    return len(tokenizer.encode(text))


# ─────────────────────────────────────────
# STEP 2 — MAIN ORCHESTRATOR FUNCTION
# ─────────────────────────────────────────


def run_orchestrator(question: str, user_role=None) -> dict:
    """
    Main entry point for the entire system.
    Every question from the user comes here first.

    Flow:
    1. Check cache → return instantly if found
    2. Detect question type → rag / web / summary
    3. Call the right agent
    4. Count tokens used
    5. Save to cache
    6. Return result

    Returns a dict with:
    - answer       : final answer string
    - agent        : which agent answered
    - sources      : where the answer came from
    - from_cache   : True if answered from cache
    - total_time   : total time taken
    - tokens_used  : tokens burnt this request
    """

    print(f"\n{'='*50}")
    print(f"❓ Question: {question}")
    print(f"{'='*50}")

    overall_start = time.time()

    # ── STEP 1: CHECK CACHE FIRST ──
    # Cache check costs zero tokens
    # If we have the answer already → return instantly
    cached = get_cached_answer(question)
    print(f"🔍 Cache result: {cached}")

    if cached:
        answer, retrieval_secs, generation_secs, total_secs, tokens = cached

        print("⚡ Answer found in cache — no tokens used!")

        return {
            "answer": answer,
            "agent": "cache",
            "sources": [],
            "from_cache": True,
            "total_time": total_secs,
            "tokens_used": 0,  # cache hits cost zero tokens
        }

    # ── STEP 2: DETECT QUESTION TYPE ──
    # LLM reads the question and decides:
    # "rag", "web", or "summary"
    question_type = detect_question_type(question)

    # ── STEP 3: CALL THE RIGHT AGENT ──
    # Each agent returns the same dict structure
    # so orchestrator handles them all the same way
    retrieval_start = time.time()

    if question_type == "rag":
        result = run_rag_agent(question, user_role=user_role)

    elif question_type == "web":
        result = run_web_agent(question, user_role=user_role)

    elif question_type == "summary":
        result = run_summary_agent(question, user_role=user_role)

    else:
        # Safety fallback — should never happen
        # but always good to handle unexpected cases
        print(f"⚠️  Unknown question type: {question_type} → defaulting to RAG")
        result = run_rag_agent(question, user_role=user_role)

    retrieval_time = time.time() - retrieval_start

    # ── STEP 4: COUNT TOKENS ──
    # Count tokens in question + answer
    # This tracks how much we are spending
    prompt_tokens = count_tokens(question)
    response_tokens = count_tokens(result["answer"])
    total_tokens = prompt_tokens + response_tokens

    # ── STEP 5: SAVE TO CACHE ──
    # Save so next time this question is asked
    # we return instantly without burning tokens
    total_time = time.time() - overall_start

    save_to_cache(
        question=question,
        answer=result["answer"],
        retrieval_secs=retrieval_time,
        generation_secs=result.get("total_time", 0),
        total_secs=total_time,
        tokens_per_request=total_tokens,
    )

    print(f"\n💾 Answer saved to cache")
    print(f"🔥 Tokens used: {total_tokens:,}")
    print(f"⏱️  Total time: {total_time:.2f}s")

    # ── STEP 6: RETURN FINAL RESULT ──
    return {
        "answer": result["answer"],
        "agent": result.get("agent", question_type),
        "sources": result.get("sources", []),
        "from_cache": False,
        "total_time": total_time,
        "tokens_used": total_tokens,
    }


# ─────────────────────────────────────────
# STEP 3 — SESSION STATS TRACKER
# ─────────────────────────────────────────


class SessionStats:
    """
    Tracks usage stats across the whole session.
    Like a receipt at the end of the day.

    Keeps count of:
    - Total questions asked
    - Questions answered by each agent
    - Total tokens burnt
    - Tokens saved by cache
    """

    def __init__(self):
        self.total_questions = 0
        self.cache_hits = 0
        self.rag_count = 0
        self.web_count = 0
        self.summary_count = 0
        self.tokens_used = 0
        self.tokens_saved = 0

    def update(self, result: dict):
        """
        Updates stats after every question.
        Call this after every run_orchestrator() call.
        """
        self.total_questions += 1

        if result["from_cache"]:
            self.cache_hits += 1
            # Estimate tokens saved — use last known token count
            self.tokens_saved += result.get("tokens_used", 0)
        else:
            self.tokens_used += result.get("tokens_used", 0)

            # Track which agent was used
            agent = result.get("agent", "rag")
            if agent == "rag":
                self.rag_count += 1
            elif agent == "web":
                self.web_count += 1
            elif agent == "summary":
                self.summary_count += 1

    def print_summary(self):
        """
        Prints a clean session summary at the end.
        Shows exactly what happened during this session.
        """
        print("\n" + "━" * 40)
        print("📊 SESSION SUMMARY")
        print("━" * 40)
        print(f"  Total questions   : {self.total_questions}")
        print(f"  Cache hits        : {self.cache_hits}")
        print(f"  RAG answers       : {self.rag_count}")
        print(f"  Web answers       : {self.web_count}")
        print(f"  Summary answers   : {self.summary_count}")
        print(f"  Tokens burnt      : {self.tokens_used:,}")
        print(f"  Tokens saved      : {self.tokens_saved:,}")
        print("━" * 40)
