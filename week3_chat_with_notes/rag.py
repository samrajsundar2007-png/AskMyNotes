"""
rag.py — Prompt building, Gemini answer generation, and "not found" gating.

Rules enforced here:
- Answer ONLY from retrieved document context.
- If the best similarity score falls below the data-driven threshold, return
  "I could not find this in the document." WITHOUT calling the LLM.
- If the LLM itself replies that it could not find the answer, return no sources.
- Source page numbers ALWAYS come from retrieved chunk metadata, never from
  guessing or parsing free-form text.
- Handle missing GEMINI_API_KEY and API errors with clear, friendly messages.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from retrieval import Retriever

_ENV_PATH = Path(__file__).resolve().parent / ".env"

NOT_FOUND_MESSAGE = "I could not find this in the document."
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
# Data-driven default calibrated from real similarity scores on sample_notes.pdf
# in mini_project3_chat_with_notes.ipynb (see outputs/threshold_selection.png):
# max unanswerable/off-topic = 0.3815 (Q10), min answerable = 0.5266 (Q7),
# midpoint = 0.454 -> rounded to 0.45.
DEFAULT_THRESHOLD = 0.45
DEFAULT_TEMPERATURE = 0.1

# Load variables from week3_chat_with_notes/.env (and any CWD .env) if present.
load_dotenv(dotenv_path=_ENV_PATH, override=False)
load_dotenv(override=False)


def build_prompt(question: str, chunks: list[dict[str, Any]]) -> str:
    """Build a strict grounding prompt using only the retrieved chunks.

    Args:
        question: The user's question.
        chunks: List of retrieved chunk dicts containing ``page`` and ``text``.

    Returns:
        Prompt string sent to the LLM.
    """
    context_blocks = [
        f"[Excerpt {i} | Page {chunk['page']}]\n{chunk['text']}"
        for i, chunk in enumerate(chunks, start=1)
    ]
    context = "\n\n---\n\n".join(context_blocks)

    return (
        "You are a careful study assistant. Answer the question using ONLY the "
        "context excerpts provided below. Do NOT use outside knowledge, do NOT "
        "guess, and do NOT extrapolate beyond what is written in the context.\n\n"
        "Instructions:\n"
        "- Be concise, clear, and directly answer the question.\n"
        "- If the context does not contain enough information to answer the "
        f'question, reply with EXACTLY:\n{NOT_FOUND_MESSAGE}\n\n'
        f"Context:\n{context}\n\n"
        f"Question: {question.strip()}\n\n"
        "Answer:"
    )


def _is_not_found_reply(text: str) -> bool:
    """Check whether the model returned the exact 'not found' refusal message."""
    normalized = text.strip().strip('"').strip("'").rstrip(".").lower()
    target = NOT_FOUND_MESSAGE.rstrip(".").lower()
    return normalized == target


def get_api_key(explicit_key: str | None = None) -> str | None:
    """Return GEMINI_API_KEY from an explicit argument or the environment."""
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    load_dotenv(dotenv_path=_ENV_PATH, override=False)
    load_dotenv(override=False)
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    return env_key or None


def format_sources(pages: list[int]) -> str:
    """Format unique sorted page numbers as 'Sources: page 3, page 5'."""
    unique_pages = sorted(set(pages))
    if not unique_pages:
        return "Sources: none"
    return "Sources: " + ", ".join(f"page {p}" for p in unique_pages)


def answer(
    question: str,
    retriever: Retriever,
    top_k: int = 3,
    threshold: float = DEFAULT_THRESHOLD,
    api_key: str | None = None,
    model: str = DEFAULT_GEMINI_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
) -> dict[str, Any]:
    """Run the full RAG pipeline for one question.

    Args:
        question: User's question.
        retriever: Indexed ``Retriever`` instance.
        top_k: Number of passages to retrieve.
        threshold: Minimum cosine similarity score required for the top chunk
            before calling Gemini.
        api_key: Optional explicit Gemini API key (otherwise reads GEMINI_API_KEY).
        model: Gemini model name (default: ``gemini-2.5-flash``).
        temperature: Sampling temperature (default: ``0.1`` for factual answers).

    Returns:
        Dict with keys:
        - ``question``: Cleaned question string
        - ``answer``: Final answer or clear error / not-found message
        - ``sources``: Sorted unique page numbers from retrieved chunks (empty
          when not found or errored)
        - ``retrieved_chunks``: List of retrieved chunk dicts with scores
        - ``best_score``: Top chunk cosine similarity score
        - ``used_llm``: True only if Gemini was called and succeeded
        - ``status``: One of ``"ok"``, ``"below_threshold"``,
          ``"not_found_model"``, ``"missing_api_key"``, ``"api_error"``,
          ``"empty_question"``
    """
    cleaned_question = (question or "").strip()
    if not cleaned_question:
        return {
            "question": "",
            "answer": "Please enter a question about your notes.",
            "sources": [],
            "retrieved_chunks": [],
            "best_score": 0.0,
            "used_llm": False,
            "status": "empty_question",
        }

    retrieved = retriever.search(cleaned_question, top_k=top_k)
    best_score = retrieved[0]["score"] if retrieved else 0.0

    # Gate 1: Similarity threshold check BEFORE calling the LLM.
    if not retrieved or best_score < threshold:
        return {
            "question": cleaned_question,
            "answer": NOT_FOUND_MESSAGE,
            "sources": [],
            "retrieved_chunks": retrieved,
            "best_score": best_score,
            "used_llm": False,
            "status": "below_threshold",
        }

    # Gate 2: Check for GEMINI_API_KEY before creating the client.
    key = get_api_key(api_key)
    if not key:
        return {
            "question": cleaned_question,
            "answer": (
                "GEMINI_API_KEY is not set. Set it as an environment variable "
                "(or in week3_chat_with_notes/.env) to generate answers with Gemini. "
                f"Relevant passages were still retrieved (best score: {best_score:.3f})."
            ),
            "sources": [],
            "retrieved_chunks": retrieved,
            "best_score": best_score,
            "used_llm": False,
            "status": "missing_api_key",
        }

    prompt = build_prompt(cleaned_question, retrieved)

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=key)
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=temperature),
        )
        reply = (response.text or "").strip()
    except ImportError as exc:
        return {
            "question": cleaned_question,
            "answer": (
                "The google-genai package is not installed. Run: pip install google-genai"
            ),
            "sources": [],
            "retrieved_chunks": retrieved,
            "best_score": best_score,
            "used_llm": False,
            "status": "api_error",
            "error": str(exc),
        }
    except Exception as exc:
        return {
            "question": cleaned_question,
            "answer": (
                f"Gemini API error: {exc}. Please check your API key, quota, "
                "and internet connection."
            ),
            "sources": [],
            "retrieved_chunks": retrieved,
            "best_score": best_score,
            "used_llm": False,
            "status": "api_error",
            "error": str(exc),
        }

    if not reply or _is_not_found_reply(reply):
        return {
            "question": cleaned_question,
            "answer": NOT_FOUND_MESSAGE,
            "sources": [],
            "retrieved_chunks": retrieved,
            "best_score": best_score,
            "used_llm": True,
            "status": "not_found_model",
        }

    # Sources strictly come from retrieved chunk metadata (never guessed).
    sources = sorted({int(chunk["page"]) for chunk in retrieved})
    return {
        "question": cleaned_question,
        "answer": reply,
        "sources": sources,
        "retrieved_chunks": retrieved,
        "best_score": best_score,
        "used_llm": True,
        "status": "ok",
    }
