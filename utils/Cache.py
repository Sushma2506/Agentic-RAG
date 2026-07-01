# utils/Cache.py
# ─────────────────────────────────────────
# Handles all cache operations
# Saves answers so we never burn tokens twice
# Think of it like a notebook —
# write the answer once, read it forever
# ─────────────────────────────────────────

import sqlite3
import hashlib
from datetime import datetime, timezone

# CACHE_DB_PATH is imported once here
# All functions below can use it directly
# No need to pass it as a parameter
from config.settings import CACHE_DB_PATH


# ─────────────────────────────────────────
# STEP 1 — SETUP THE CACHE DATABASE
# ─────────────────────────────────────────


def init_cache():
    """
    Creates the SQLite cache file and table if they don't exist.
    Run this once at startup — safe to call every time.
    """
    # CACHE_DB_PATH comes from the import at the top
    conn = sqlite3.connect(CACHE_DB_PATH)
    cursor = conn.cursor()

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS query_cache (
            question_hash      TEXT PRIMARY KEY,
            question           TEXT,
            answer             TEXT,
            retrieval_secs     REAL,
            generation_secs    REAL,
            total_secs         REAL,
            tokens_per_request INTEGER,
            created_at         TEXT
        )
    """
    )

    conn.commit()
    conn.close()
    print("✅ Cache database ready.")


# ─────────────────────────────────────────
# STEP 2 — READ FROM CACHE
# ─────────────────────────────────────────


def get_cached_answer(question: str):
    """
    Check if we already have an answer for this question.
    Returns the cached row if found, None if not found.
    Think of it like checking your notebook before starting work.
    """

    # Clean the question — remove spaces, make lowercase
    # So "What is AI?" and "what is ai?" give the same hash
    clean_question = question.strip().lower()

    # Convert to bytes so hashlib can process it
    question_bytes = clean_question.encode()

    # Create a short unique fingerprint for this question
    question_hash = hashlib.md5(question_bytes).hexdigest()

    # CACHE_DB_PATH comes from the import at the top
    conn = sqlite3.connect(CACHE_DB_PATH)
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT answer, retrieval_secs, generation_secs,
               total_secs, tokens_per_request
        FROM query_cache
        WHERE question_hash = ?
    """,
        (question_hash,),
    )

    row = cursor.fetchone()
    conn.close()

    # Returns None if not found
    # Returns a tuple if found: (answer, retrieval, generation, total, tokens)
    return row


# ─────────────────────────────────────────
# STEP 3 — SAVE TO CACHE
# ─────────────────────────────────────────


def save_to_cache(
    question: str,
    answer: str,
    retrieval_secs: float,
    generation_secs: float,
    total_secs: float,
    tokens_per_request: int,
):
    """
    Save a new question + answer into the cache.
    Next time this question is asked → we return instantly.
    """

    # Hash the question the same way as get_cached_answer
    question_hash = hashlib.md5(question.strip().lower().encode()).hexdigest()

    # Timestamp for when this answer was cached
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    # CACHE_DB_PATH comes from the import at the top
    conn = sqlite3.connect(CACHE_DB_PATH)
    cursor = conn.cursor()

    # INSERT OR REPLACE means:
    # if question already exists → update it
    # if question is new → insert it
    cursor.execute(
        """
        INSERT OR REPLACE INTO query_cache (
            question_hash, question, answer,
            retrieval_secs, generation_secs, total_secs,
            tokens_per_request, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """,
        (
            question_hash,
            question,
            answer,
            retrieval_secs,
            generation_secs,
            total_secs,
            tokens_per_request,
            created_at,
        ),
    )

    conn.commit()
    conn.close()


# ─────────────────────────────────────────
# STEP 4 — CLEAR CACHE
# ─────────────────────────────────────────


def clear_cache():
    """
    Deletes ALL cached answers.
    Useful when you re-index new documents.
    Old answers become wrong after re-indexing → clear them.
    """

    # CACHE_DB_PATH comes from the import at the top
    conn = sqlite3.connect(CACHE_DB_PATH)
    cursor = conn.cursor()

    # Delete every row in the table
    cursor.execute("DELETE FROM query_cache")

    # rowcount tells us how many rows were deleted
    deleted = cursor.rowcount

    conn.commit()
    conn.close()

    print(f"🗑️  Cache cleared. {deleted} entries removed.")
