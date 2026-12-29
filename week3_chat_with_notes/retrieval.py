"""
retrieval.py — PDF loading, page-aware chunking, embedding, and cosine search.

Design goals:
- Simple, typed, well-commented code that is easy to explain in an interview.
- Every chunk stays strictly inside a single PDF page so page citations are
  always accurate and never span across page boundaries.
- Embeddings are L2-normalized so cosine similarity equals the dot product.
- The sentence-transformers model is loaded once and cached in memory.
"""

from __future__ import annotations

import os
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
from pypdf import PdfReader
from pypdf.errors import PdfReadError

DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_SEED = 42

# Module-level cache so the embedding model is loaded only once per process.
_MODEL_CACHE: dict[str, Any] = {}


def set_seed(seed: int = DEFAULT_SEED) -> None:
    """Set Python and NumPy random seeds for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def extract_pages(pdf_path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Extract text from each page of a PDF file.

    Args:
        pdf_path: Path to a text-based PDF file.

    Returns:
        List of dicts of the form ``{"page": int, "text": str}`` with 1-based
        page numbers.

    Raises:
        FileNotFoundError: If ``pdf_path`` does not exist or is not a file.
        ValueError: If the file cannot be parsed as a readable PDF or contains
            no extractable text (for example, a scanned image-only PDF).
    """
    path = Path(pdf_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(
            f"PDF file not found: '{path}'. Please check the file path and try again."
        )

    try:
        reader = PdfReader(str(path))
    except PdfReadError as exc:
        raise ValueError(
            f"Could not read PDF '{path.name}': the file appears corrupted or invalid ({exc})."
        ) from exc
    except Exception as exc:
        raise ValueError(
            f"Unexpected error while opening PDF '{path.name}': {exc}"
        ) from exc

    if reader.is_encrypted:
        try:
            decrypt_result = reader.decrypt("")
        except Exception as exc:
            raise ValueError(
                f"PDF '{path.name}' is password-protected and cannot be read."
            ) from exc
        if decrypt_result == 0:
            raise ValueError(
                f"PDF '{path.name}' is encrypted and requires a password."
            )

    if len(reader.pages) == 0:
        raise ValueError(f"PDF '{path.name}' has 0 pages.")

    pages: list[dict[str, Any]] = []
    total_chars = 0

    for page_index, page in enumerate(reader.pages, start=1):
        try:
            raw_text = page.extract_text() or ""
        except Exception as exc:
            raise ValueError(
                f"Failed to extract text from page {page_index} of '{path.name}': {exc}"
            ) from exc

        cleaned = _clean_text(raw_text)
        total_chars += len(cleaned)
        pages.append({"page": page_index, "text": cleaned})

    if total_chars == 0:
        raise ValueError(
            f"No extractable text was found in '{path.name}'. "
            "This looks like a scanned (image-only) PDF. OCR is not supported in this version."
        )

    return pages


def _clean_text(text: str) -> str:
    """Normalize PDF whitespace while preserving paragraph structure."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse repeated horizontal spaces/tabs.
    text = re.sub(r"[ \t]+", " ", text)
    # Collapse 3+ newlines down to a double newline.
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Remove single line breaks inside paragraphs while keeping blank-line breaks.
    paragraphs = [
        re.sub(r"\s*\n\s*", " ", para).strip()
        for para in text.split("\n\n")
    ]
    return "\n\n".join(p for p in paragraphs if p)


def _split_into_sentences(text: str) -> list[str]:
    """Split text into sentences using punctuation boundaries.

    Falls back to paragraph/whole-text pieces when punctuation is absent.
    """
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    sentences: list[str] = []
    for para in paragraphs:
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'`])", para)
        for part in parts:
            part = part.strip()
            if part:
                sentences.append(part)
    return sentences


def _hard_split_with_overlap(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split an oversized piece of text that exceeds ``chunk_size`` characters."""
    pieces: list[str] = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            # Prefer breaking on a space instead of cutting a word in half.
            space_idx = text.rfind(" ", start + max(1, chunk_size // 2), end)
            if space_idx != -1:
                end = space_idx
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= length:
            break
        start = max(end - overlap, start + 1)
    return pieces


def chunk_pages(
    pages: list[dict[str, Any]],
    chunk_size: int = 500,
    overlap: int = 50,
) -> list[dict[str, Any]]:
    """Split each page's text into overlapping character chunks.

    Chunks prefer sentence boundaries and NEVER cross page boundaries, so every
    returned chunk maps to exactly one page number.

    Args:
        pages: Output of ``extract_pages()`` (list of ``{"page", "text"}``).
        chunk_size: Target maximum length of each chunk in characters.
        overlap: Approximate number of trailing characters carried into the next
            chunk on the same page so ideas spanning a boundary aren't lost.

    Returns:
        List of dicts of the form ``{"chunk_id": int, "page": int, "text": str}``.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")
    if overlap < 0:
        raise ValueError(f"overlap must be non-negative, got {overlap}.")
    if overlap >= chunk_size:
        raise ValueError(
            f"overlap ({overlap}) must be strictly smaller than chunk_size ({chunk_size})."
        )

    chunks: list[dict[str, Any]] = []
    chunk_id = 0

    for page_entry in pages:
        page_num = int(page_entry["page"])
        text = str(page_entry.get("text", "")).strip()
        if not text:
            continue

        sentences = _split_into_sentences(text)
        current_parts: list[str] = []
        current_len = 0

        for sentence in sentences:
            # Handle a single sentence longer than chunk_size directly.
            if len(sentence) > chunk_size:
                if current_parts:
                    chunk_text = " ".join(current_parts).strip()
                    if chunk_text:
                        chunks.append(
                            {"chunk_id": chunk_id, "page": page_num, "text": chunk_text}
                        )
                        chunk_id += 1
                    current_parts = []
                    current_len = 0

                for piece in _hard_split_with_overlap(sentence, chunk_size, overlap):
                    chunks.append(
                        {"chunk_id": chunk_id, "page": page_num, "text": piece}
                    )
                    chunk_id += 1
                continue

            added_len = len(sentence) + (1 if current_parts else 0)
            if current_parts and current_len + added_len > chunk_size:
                chunk_text = " ".join(current_parts).strip()
                chunks.append(
                    {"chunk_id": chunk_id, "page": page_num, "text": chunk_text}
                )
                chunk_id += 1

                # Carry trailing overlap text (preferring whole sentences/tail).
                overlap_parts: list[str] = []
                overlap_len = 0
                if overlap > 0:
                    for prev_sent in reversed(current_parts):
                        sep = 1 if overlap_parts else 0
                        if overlap_len + len(prev_sent) + sep <= overlap:
                            overlap_parts.insert(0, prev_sent)
                            overlap_len += len(prev_sent) + sep
                        else:
                            if not overlap_parts:
                                tail = prev_sent[-overlap:].lstrip()
                                # Align tail to the start of a word when possible.
                                first_space = tail.find(" ")
                                if 0 < first_space < len(tail) - 10:
                                    tail = tail[first_space + 1 :]
                                if tail:
                                    overlap_parts = [tail]
                                    overlap_len = len(tail)
                            break

                current_parts = overlap_parts
                current_len = overlap_len

                # If overlap + new sentence still exceeds chunk_size, drop overlap.
                if current_parts and current_len + 1 + len(sentence) > chunk_size:
                    current_parts = []
                    current_len = 0

            current_parts.append(sentence)
            current_len += len(sentence) + (1 if len(current_parts) > 1 else 0)

        if current_parts:
            chunk_text = " ".join(current_parts).strip()
            if chunk_text:
                chunks.append(
                    {"chunk_id": chunk_id, "page": page_num, "text": chunk_text}
                )
                chunk_id += 1

    return chunks


def get_embedding_model(model_name: str = DEFAULT_MODEL_NAME) -> Any:
    """Load a SentenceTransformer model once and cache it for reuse."""
    if model_name not in _MODEL_CACHE:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is not installed. Run: pip install sentence-transformers"
            ) from exc

        set_seed(DEFAULT_SEED)
        _MODEL_CACHE[model_name] = SentenceTransformer(model_name, device="cpu")
    return _MODEL_CACHE[model_name]


def embed_texts(
    texts: list[str],
    model_name: str = DEFAULT_MODEL_NAME,
    batch_size: int = 32,
) -> np.ndarray:
    """Generate L2-normalized dense embeddings for a list of strings.

    Args:
        texts: Strings to embed.
        model_name: SentenceTransformer model identifier.
        batch_size: Encoding batch size on CPU.

    Returns:
        NumPy float32 array of shape ``(len(texts), embedding_dim)``.
        Each row has unit L2 norm so dot product equals cosine similarity.
    """
    model = get_embedding_model(model_name)
    if not texts:
        if hasattr(model, "get_embedding_dimension"):
            dim = model.get_embedding_dimension()
        else:
            dim = model.get_sentence_embedding_dimension()
        return np.empty((0, dim), dtype=np.float32)

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.asarray(embeddings, dtype=np.float32)


class Retriever:
    """In-memory semantic retriever backed by normalized embeddings and cosine search."""

    def __init__(
        self,
        chunks: list[dict[str, Any]],
        model_name: str = DEFAULT_MODEL_NAME,
        seed: int = DEFAULT_SEED,
    ) -> None:
        if not chunks:
            raise ValueError("Cannot build a Retriever from an empty list of chunks.")

        set_seed(seed)
        self.model_name = model_name
        self.chunks = list(chunks)
        texts = [c["text"] for c in self.chunks]
        self.embeddings = embed_texts(texts, model_name=model_name)

    @classmethod
    def from_pdf(
        cls,
        pdf_path: str | os.PathLike[str],
        chunk_size: int = 500,
        overlap: int = 50,
        model_name: str = DEFAULT_MODEL_NAME,
        seed: int = DEFAULT_SEED,
    ) -> "Retriever":
        """Convenience constructor: extract pages, chunk them, and index them."""
        pages = extract_pages(pdf_path)
        chunks = chunk_pages(pages, chunk_size=chunk_size, overlap=overlap)
        return cls(chunks=chunks, model_name=model_name, seed=seed)

    def search(self, question: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Return the top-k most semantically similar chunks for a question.

        Args:
            question: Natural-language query string.
            top_k: Maximum number of chunks to return.

        Returns:
            List of dicts sorted by descending cosine similarity:
            ``{"chunk_id", "page", "text", "score"}``.
        """
        query = (question or "").strip()
        if not query:
            raise ValueError("Question cannot be empty.")
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}.")

        query_vec = embed_texts([query], model_name=self.model_name)[0]
        # Embeddings are L2-normalized, so dot product == cosine similarity.
        scores = self.embeddings @ query_vec

        k = min(top_k, len(self.chunks))
        top_indices = np.argsort(-scores)[:k]

        results: list[dict[str, Any]] = []
        for idx in top_indices:
            chunk = self.chunks[int(idx)]
            results.append(
                {
                    "chunk_id": chunk["chunk_id"],
                    "page": chunk["page"],
                    "text": chunk["text"],
                    "score": float(scores[int(idx)]),
                }
            )
        return results
