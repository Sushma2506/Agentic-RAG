# utils/llm_utils.py
# ─────────────────────────────────────────
# Three jobs:
# 1. Create the LLM instance (Groq)
# 2. Route questions to the right agent
# 3. Extract metadata filters from questions
# ─────────────────────────────────────────

import base64
import json
import re
import requests
import io
import time
from PIL import Image
from datetime import datetime, timezone
from langchain_groq import ChatGroq

from config.settings import GROQ_API_KEY, GROQ_MODEL, GROQ_VISION_MODEL, PINECONE_API_KEY, PINECONE_INDEX

# OCR vision utility using Groq
# Added imports for local OCR fallback

def _local_ocr(image_bytes: bytes) -> str:
    """Run pytesseract on image bytes and return extracted text."""
    try:
        import pytesseract
        import os
        
        # Explicitly configure the path to the Tesseract executable for Windows users.
        # This prevents issues where the user has installed Tesseract but hasn't refreshed their terminal PATH.
        if os.path.exists(r'C:\Program Files\Tesseract-OCR\tesseract.exe'):
            pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
            
        # Convert raw bytes back into an image format that pytesseract can read
        image = Image.open(io.BytesIO(image_bytes))
        
        # Execute the optical character recognition
        text = pytesseract.image_to_string(image)
        return text.strip()
    except Exception:
        # Fail silently in production. If local OCR fails or isn't installed, 
        # we return an empty string to allow the fallback to take over.
        return ""

def call_groq_vision(model: str, image_bytes: bytes) -> str:
    """
    Attempts local OCR first for production-grade speed.
    Falls back to Groq vision model silently if local fails.
    """
    # 1. Try local OCR first. 
    # Tesseract is blazing fast because it doesn't require network calls and has zero API rate limits.
    # This is critical for processing large PDFs (e.g. 39+ pages) without hanging.
    local_text = _local_ocr(image_bytes)
    if local_text:
        return local_text

    # 2. Fallback to Groq Vision
    # Only executed if Tesseract completely fails or isn't installed on the host machine.
    if not GROQ_API_KEY:
        return ""
    if not GROQ_VISION_MODEL or "placeholder" in GROQ_VISION_MODEL.lower():
        return ""
        
    # Base64 encode the image to embed it directly in the JSON payload
    b64 = base64.b64encode(image_bytes).decode()
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"}
                    }
                ]
            }
        ],
        "max_tokens": 1024,
    }
    
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
    
    try:
        # Network call to Groq API.
        # We use a strict 10-second timeout to "fail fast". If the Groq API is overwhelmed 
        # and starts applying 300+ second rate limits, we want to immediately skip rather than freezing the app.
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            json=payload,
            headers=headers,
            timeout=10, 
        )
        if response.status_code == 200:
            data = response.json()
            return data["choices"][0]["message"]["content"].strip()
    except Exception:
        # Ignore SSL errors and timeouts. Do not spam the user's terminal with tracebacks.
        pass
        
    return ""



# ─────────────────────────────────────────
# STEP 1 — CREATE LLM INSTANCE
# ─────────────────────────────────────────


def get_llm():
    """
    Creates and returns a Groq LLM instance.
    Reused by all agents — one brain for everyone.
    Temperature 0 = focused and precise answers.
    """
    return ChatGroq(
        api_key=GROQ_API_KEY,
        model=GROQ_MODEL,
        temperature=0,  # 0 = no creativity, maximum precision
    )


# ─────────────────────────────────────────
# STEP 2 — SMART QUESTION ROUTING
# ─────────────────────────────────────────


def detect_question_type(question: str) -> str:
    """
    Uses Groq LLM to decide which agent should
    handle this question.

    Returns one of:
    - "rag"     → search documents in Pinecone
    - "web"     → search the internet
    - "summary" → summarize the documents

    LLM understands meaning — not just exact words.
    So unusual phrasing still gets routed correctly.
    """

    llm = get_llm()

    prompt = f"""You are a routing assistant. Your only job is to read a question and decide which agent should handle it.

Return ONLY one word — no explanation, no punctuation, nothing else:
- "rag"     → question asks about specific information inside documents
- "web"     → question needs current, live, or recent information from the internet
- "summary" → question wants a full overview, summary, or key points of documents

Examples:
"What is on slide 3?"                    → rag
"What are the latest AI news?"           → web
"Summarize the document for me"          → summary
"What does the report say about sales?"  → rag
"What happened in the news today?"       → web
"Give me the gist of this file"          → summary
"Who won the election this week?"        → web
"What is the capital of France?"         → rag

Question: "{question}"
Answer:"""

    response = llm.invoke(prompt)

    # .content gives us the actual text string from the response object
    result = response.content.strip().lower()

    # Remove any quotes the LLM might wrap around the answer
    result = result.replace('"', "").replace("'", "")

    # If LLM returns something unexpected — default to rag
    if result not in ["rag", "web", "summary"]:
        print(f"⚠️  Unexpected routing: '{result}' → defaulting to rag")
        return "rag"

    print(f"🧭 Routed to: {result.upper()} agent")
    return result


# ─────────────────────────────────────────
# STEP 3 — EXTRACT METADATA FILTERS
# ─────────────────────────────────────────


_active_sources_cache = None


def get_active_sources() -> dict:
    """
    Retrieves all unique source file names and their metadata from Pinecone.
    Caches the results to prevent repeated index queries.
    Returns a dict mapping source_name -> {"file_type": str}
    """
    global _active_sources_cache
    if _active_sources_cache is not None:
        # Return cached active sources if already loaded
        return _active_sources_cache
    try:
        from pinecone import Pinecone
        pc = Pinecone(api_key=PINECONE_API_KEY)
        index = pc.Index(PINECONE_INDEX)
        
        # Determine dimension to construct zero vector
        stats = index.describe_index_stats()
        dimension = stats.get("dimension", 384)
        
        # Query Pinecone for top matches using a zero vector to extract metadata
        res = index.query(vector=[0.0] * dimension, top_k=10000, include_metadata=True)
        
        sources = {}
        for match in res.get("matches", []):
            meta = match.get("metadata")
            if meta and "source" in meta:
                name = meta["source"]
                if name not in sources:
                    sources[name] = {
                        "file_type": meta.get("file_type")
                    }
        _active_sources_cache = sources
        return _active_sources_cache
    except Exception as e:
        print(f"⚠️  Error fetching active sources: {e}")
        return {}


def resolve_source_filter(extracted_source: str) -> str or None:
    """
    Tries to map an extracted source filter to one of the active sources in the index.
    Supports exact and substring matching (case-insensitive).
    If no match is found, returns None.
    """
    active_sources = get_active_sources()
    if not active_sources:
        # If we failed to fetch sources, default to the extracted value
        return extracted_source

    extracted_lower = extracted_source.strip().lower()
    
    # 1. Exact match (case-insensitive)
    for src in active_sources:
        if src.lower() == extracted_lower:
            return src

    # 2. Substring match (case-insensitive)
    matches = []
    for src in active_sources:
        src_lower = src.lower()
        if extracted_lower in src_lower or src_lower in extracted_lower:
            matches.append(src)

    if len(matches) == 1:
        return matches[0]
    elif len(matches) > 1:
        # Pick the match closest in length to the extracted source
        matches.sort(key=lambda x: abs(len(x) - len(extracted_source)))
        return matches[0]

    return None


def extract_filters_from_question(question: str, user_role=None) -> dict:
    """
    Uses Groq LLM to detect metadata filters from question.

    Returns a dict like:
    {"source": "report", "slide": 3, "file_type": "pdf"}

    Metadata keys match exactly what is stored in Pinecone.
    user_role is not used yet — reserved for Phase 2 Auth0.
    """

    # Today's date so LLM understands relative dates like "last 7 days"
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    llm = get_llm()

    prompt = f"""You are a filter extraction assistant. Today's date is {today}.

Your job is to read a user's question and extract search filters from it.

Return ONLY a valid JSON object with these optional keys:
- "source"        : ONLY if user explicitly mentions a filename or document name (string, no extension, no path)
- "file_type"     : file type they mention — only these values allowed: "pdf", "pptx", "docx", "html", "txt"
- "page"          : page number they mention for a PDF (integer)
- "slide"         : slide number they mention for a PPTX (integer)
- "table_num"     : table number they mention (integer)
- "content_type"  : if they mention "table" or "chart" (string)
- "date_ingested" : exact date in YYYY-MM-DD format if they mention a specific date (string)
- "days"          : number of days if they say "last N days" or "past N days" (integer)

Rules:
- Only include a key if the question VERY CLEARLY and EXPLICITLY mentions it
- "source" ONLY when user says something like "in the file X" or "from document Y" or "in X.pdf"
- NEVER extract topic words like "school", "report", "data", "application" as source
- NEVER guess file_type from generic words like "document", "file", "slide", or "page" unless the file format is explicitly mentioned (e.g., "pdf", "word", "powerpoint", "docx", "pptx").
- Never guess — if unsure, leave the key out
- If nothing matches, return an empty object: {{}}
- Return ONLY the JSON. No explanation. No markdown. No extra text.

Examples:
Question: "What is on slide 3?"
→ {{"slide": 3}}

Question: "Show me tables from the onboarding PDF"
→ {{"source": "onboarding", "file_type": "pdf", "content_type": "table"}}

Question: "What is the school sevis code?"
→ {{}}

Question: "what is the deadline in the Online OPT STEM Extension document?"
→ {{"source": "Online OPT STEM Extension"}}

Question: "What is on page 5 of the report?"
→ {{"page": 5}}

Question: "What did we add in the last 7 days?"
→ {{"days": 7}}

Question: "school sevis code"
→ {{}}

Question: "what are the requirements for photo to use in the application?"
→ {{}}

Question: "What is the capital of France?"
→ {{}}

Now extract filters from this question:
Question: "{question}"
Answer: """

    response = llm.invoke(prompt)

    # .content gives us the actual text string from the response object
    raw = response.content.strip()

    # Remove markdown fences if LLM wraps response in code block
    cleaned = re.sub(r"```json|```", "", raw).strip()

    try:
        filters = json.loads(cleaned)

        # Only keep keys that actually exist in Pinecone
        # Removes anything the LLM invents that does not match our metadata
        allowed_keys = {
            "source",
            "file_type",
            "page",
            "slide",
            "table_num",
            "content_type",
            "date_ingested",
            "days",
        }

        # Keep only allowed keys
        filters = {k: v for k, v in filters.items() if k in allowed_keys}

        # Resolve or discard the source filter
        if "source" in filters and filters["source"]:
            resolved = resolve_source_filter(filters["source"])
            if resolved:
                filters["source"] = resolved
                # Validate and correct file_type if it doesn't match actual source file_type
                if "file_type" in filters:
                    active_sources = get_active_sources()
                    actual_type = active_sources.get(resolved, {}).get("file_type")
                    if actual_type and filters["file_type"] != actual_type:
                        print(f"⚠️  Correcting file_type filter from '{filters['file_type']}' to '{actual_type}' based on resolved source")
                        filters["file_type"] = actual_type
            else:
                print(f"⚠️  Discarding unrecognized source filter: '{filters['source']}'")
                del filters["source"]

        if filters:
            print(f"🔍 Filters detected: {filters}")
        else:
            print("🔍 No filters detected — searching everything")

        return filters

    except json.JSONDecodeError:
        # If parsing fails — return empty so search runs without filters
        return {}
