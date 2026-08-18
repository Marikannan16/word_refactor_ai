from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import httpx
import os
import asyncio
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="Message Enhancer API")

# CORS middleware for Chrome extension
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuration
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openai/gpt-oss-20b:free")

DEFAULT_MODEL = OPENROUTER_MODEL

# Single-style agents. "grammar" is accepted as an alias for "grammar_check".
STYLE_INSTRUCTIONS = {
    "simple": "rewrite the message in simple, clear, easy-to-understand language",
    "professional": "rewrite the message in a professional, formal business tone",
    "friendly": "rewrite the message in a warm, friendly, conversational tone",
    "grammar_check": "fix the spelling, grammar and punctuation only, keeping the original meaning and tone",
}

class MessageRequest(BaseModel):
    text: str
    context: Optional[str] = None
    style: Optional[str] = None
    model: Optional[str] = None
    api_key: str

class EnhancedMessage(BaseModel):
    original: str
    simple: str
    professional: str
    friendly: str
    grammar_check: str

# Reuse a single connection pool instead of opening a new client per request.
_client: httpx.AsyncClient | None = None


def get_client() -> httpx.AsyncClient:
    global _client
    if _client is None:
        _client = httpx.AsyncClient(timeout=60.0)
    return _client


# Cache of the OpenRouter model catalog (refreshed hourly).
_models_cache = {"ts": 0.0, "data": None}
MODELS_CACHE_TTL = 3600


async def fetch_models() -> list[dict]:
    """Return every model listed by OpenRouter (cached for an hour)."""
    global _models_cache
    import time as _time
    now = _time.time()
    if _models_cache["data"] and (now - _models_cache["ts"]) < MODELS_CACHE_TTL:
        return _models_cache["data"]

    try:
        client = get_client()
        response = await client.get("https://openrouter.ai/api/v1/models", timeout=15.0)
        response.raise_for_status()
        data = response.json().get("data", [])
    except Exception:
        return []

    models = [
        {"id": m["id"], "label": m.get("name") or m["id"]}
        for m in data
        if m.get("id")
    ]
    models.sort(key=lambda m: m["label"].lower())
    _models_cache = {"ts": now, "data": models}
    return models


async def call_openrouter_api(prompt: str, api_key: str, model: str = None, max_tokens: int = 300, system: str = None) -> str:
    """Call OpenRouter API with the given prompt.

    Rules live in the `system` message so the model doesn't echo them.
    """
    current_model = model or OPENROUTER_MODEL

    headers = {
        "Authorization": f"Bearer {api_key}",
        "HTTP-Referer": "http://localhost:3000",
        "X-Title": "Message Enhancer",
        "Content-Type": "application/json",
    }

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model": current_model,
        "messages": messages,
        "temperature": 0.3,
        "max_tokens": max_tokens,
    }

    client = get_client()
    last_error = None

    for attempt in range(3):
        try:
            response = await client.post(OPENROUTER_API_URL, headers=headers, json=payload)

            if response.status_code == 429 and attempt < 2:
                retry_after = 2 * (attempt + 1)
                try:
                    metadata = response.json().get("error", {}).get("metadata", {})
                    retry_after = int(metadata.get("retry_after_seconds", retry_after))
                except Exception:
                    pass
                print(f"Rate limited ({current_model}), retrying in {retry_after}s (attempt {attempt + 1})")
                await asyncio.sleep(retry_after)
                continue

            if response.status_code != 200:
                detail = str(response.text) or f"HTTP {response.status_code}"
                last_error = f"HTTP {response.status_code}: {detail}"
                print(f"Model {current_model} failed: {detail}")
                break

            data = response.json()
            content = data["choices"][0]["message"]["content"].strip()
            return content
        except httpx.TimeoutException:
            if attempt < 2:
                await asyncio.sleep(2 * (attempt + 1))
                continue
            last_error = "API request timeout"
            break

    raise HTTPException(status_code=500, detail=f"API Error: {last_error or 'max retries exceeded'}")

_FILLER_PATTERNS = (
    "do you want",
    "would you like",
    "want me to",
    "let me know",
    "if you want",
    "should i ",
    "feel free",
    "hope this helps",
    "please let me",
    "can i help",
    "anything else",
    "more points",
    "more options",
    "apply this",
    "apply it",
    "here is",
    "here's",
    "i hope",
    "let me know if",
    "feel free to",
)


def _strip_offer_trailers(text: str) -> str:
    """Remove trailing chat-bot filler (offers / follow-up questions)."""
    import re

    sentences = re.split(r"(?<=[.!?])\s+", text)
    while len(sentences) > 1:
        last = sentences[-1].strip()
        if not last:
            sentences.pop()
            continue
        lower = last.lower()
        if lower.endswith("?") and any(p in lower for p in _FILLER_PATTERNS):
            sentences.pop()
            continue
        if any(lower.startswith(p) for p in ("let me know", "hope this", "feel free", "please let me", "here is", "here's")):
            sentences.pop()
            continue
        break
    return " ".join(sentences).strip()


def parse_single_response(raw: str) -> str:
    """Extract only the rewritten text — strip everything else."""
    text = (raw or "").strip()
    if not text:
        return ""

    # Remove wrapping ```text ... ``` fences if present.
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    # Remove a single pair of surrounding quotes.
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'`":
        text = text[1:-1].strip()

    # Remove common label prefixes like "Rewritten:", "Here is:", etc.
    import re
    text = re.sub(r"^(rewritten|enhanced|improved|output|result|here[\'s\s]*is)\s*:\s*", "", text, flags=re.IGNORECASE)

    # Drop trailing filler / follow-up questions.
    return _strip_offer_trailers(text)

@app.post("/enhance", response_model=EnhancedMessage)
async def enhance_message(request: MessageRequest):
    """Enhance the message in a single selected style (one agent call)"""

    if not request.text or len(request.text.strip()) == 0:
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    style = (request.style or "simple").strip().lower()
    if style == "grammar":
        style = "grammar_check"
    if style not in STYLE_INSTRUCTIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown style '{style}'. Valid styles: {', '.join(STYLE_INSTRUCTIONS)}",
        )

    model = (request.model or "").strip() or None
    api_key = request.api_key.strip()
    if not api_key:
        raise HTTPException(status_code=400, detail="An OpenRouter API key is required. Add it in the extension settings.")

    original_text = request.text
    context_info = f"(Context: {request.context})" if request.context else ""

    system = f"""Rewrite the message in this style: {STYLE_INSTRUCTIONS[style]}.

RULES:
- Output ONLY the rewritten text.
- No preamble, explanation, labels, quotes, markdown, or follow-up questions."""

    user_prompt = f"Message: {original_text}\n{context_info}"

    try:
        raw = await call_openrouter_api(user_prompt, api_key=api_key, model=model, max_tokens=400, system=system)
        rewritten = parse_single_response(raw)
        if not rewritten:
            raise HTTPException(status_code=500, detail="The model returned an empty result.")

        result = EnhancedMessage(
            original=original_text,
            simple="",
            professional="",
            friendly="",
            grammar_check="",
        )
        setattr(result, style, rewritten)
        return result

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")

@app.get("/models")
async def list_models():
    """List all models available on OpenRouter for the extension select."""
    return {
        "models": await fetch_models(),
        "default": DEFAULT_MODEL,
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "message": "Message Enhancer API is running",
        "api_key_configured": False,
        "api_key_source": "configured per request by the extension"
    }

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "name": "Message Enhancer API",
        "version": "1.0.0",
        "endpoints": {
            "POST /enhance": "Enhance a message in one selected style (simple, professional, friendly, grammar_check) with a selectable model",
            "GET /models": "List all OpenRouter models the extension can pick from",
            "GET /health": "Check API health status"
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
