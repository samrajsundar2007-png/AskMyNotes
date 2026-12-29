"""
app.py — Gradio Chat with Your Notes web interface (Mini Project 3).

Features:
- Upload any text-based PDF (defaults to data/sample_notes.pdf).
- Chat box for asking questions about the uploaded notes.
- Answers display grounded source pages ("Sources: page 3, page 5").
- Expandable panel showing the exact retrieved passages and similarity scores.
- Sliders for number of retrieved passages (1-5) and chunk size.
- Friendly messages for no PDF, empty question, missing GEMINI_API_KEY, and
  scanned (image-only) PDFs.

Run with:
    python app.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gradio as gr

from rag import DEFAULT_THRESHOLD, answer, format_sources, get_api_key
from retrieval import Retriever, chunk_pages, extract_pages

APP_DIR = Path(__file__).resolve().parent
DEFAULT_PDF = APP_DIR / "data" / "sample_notes.pdf"
DEFAULT_CHUNK_SIZE = 300
DEFAULT_OVERLAP = 50

# Simple in-memory index cache keyed by (resolved_path, mtime_ns, chunk_size).
_INDEX_CACHE: dict[tuple[str, int, int], tuple[Retriever, int, int]] = {}


def _resolve_pdf_path(pdf_file: Any) -> Path | None:
    """Handle Gradio file input (str path, Path, or file object)."""
    if pdf_file is None:
        return None
    if isinstance(pdf_file, (str, Path)):
        return Path(pdf_file)
    name = getattr(pdf_file, "name", None)
    return Path(name) if name else None


def _get_or_build_retriever(
    pdf_path: Path,
    chunk_size: int,
    overlap: int = DEFAULT_OVERLAP,
) -> tuple[Retriever, int, int]:
    """Return a cached Retriever for (pdf_path, mtime, chunk_size) or build one."""
    resolved = pdf_path.resolve()
    mtime_ns = resolved.stat().st_mtime_ns
    cache_key = (str(resolved), mtime_ns, int(chunk_size))

    if cache_key in _INDEX_CACHE:
        return _INDEX_CACHE[cache_key]

    pages = extract_pages(resolved)
    chunks = chunk_pages(pages, chunk_size=int(chunk_size), overlap=overlap)
    retriever = Retriever(chunks=chunks)
    _INDEX_CACHE[cache_key] = (retriever, len(pages), len(chunks))
    return _INDEX_CACHE[cache_key]


def _format_passages(chunks: list[dict[str, Any]], threshold: float) -> str:
    """Format retrieved chunks and cosine similarity scores as readable Markdown."""
    if not chunks:
        return "_No passages retrieved yet._"

    lines: list[str] = []
    for rank, chunk in enumerate(chunks, start=1):
        score = float(chunk["score"])
        badge = "PASS" if score >= threshold else "BELOW THRESHOLD"
        lines.append(
            f"### Passage {rank} — Page {chunk['page']} | "
            f"Chunk #{chunk['chunk_id']} | Score: `{score:.4f}` ({badge})\n\n"
            f"> {chunk['text']}\n"
        )
    return "\n---\n\n".join(lines)


def on_pdf_or_chunk_change(pdf_file: Any, chunk_size: int) -> str:
    """Validate and index the selected PDF whenever the file or chunk size changes."""
    pdf_path = _resolve_pdf_path(pdf_file)
    if pdf_path is None:
        return "No PDF uploaded. Please upload a text-based PDF to begin."

    try:
        _, page_count, chunk_count = _get_or_build_retriever(pdf_path, int(chunk_size))
    except FileNotFoundError:
        return f"Could not find PDF file: `{pdf_path.name}`. Please re-upload it."
    except ValueError as exc:
        return f"PDF error: {exc}"
    except Exception as exc:
        return f"Unexpected error while indexing `{pdf_path.name}`: {exc}"

    key_note = (
        "GEMINI_API_KEY detected."
        if get_api_key()
        else "Note: GEMINI_API_KEY is not set — retrieval works, but answer generation needs a key."
    )
    return (
        f"Indexed **{pdf_path.name}** — {page_count} page(s), {chunk_count} chunk(s) "
        f"(chunk size: {int(chunk_size)} chars, overlap: {DEFAULT_OVERLAP} chars). {key_note}"
    )


def handle_question(
    question: str,
    history: list[dict[str, str]] | None,
    pdf_file: Any,
    top_k: int,
    chunk_size: int,
    threshold: float,
) -> tuple[list[dict[str, str]], str, str, str]:
    """Process one user question and update chat history + passages view."""
    chat_history = list(history or [])
    cleaned = (question or "").strip()

    if not cleaned:
        chat_history.append(
            {
                "role": "assistant",
                "content": "Please type a question before clicking Ask.",
            }
        )
        return chat_history, "", "_No passages retrieved for an empty question._", (
            "Enter a question about your notes."
        )

    pdf_path = _resolve_pdf_path(pdf_file)
    if pdf_path is None:
        chat_history.append({"role": "user", "content": cleaned})
        chat_history.append(
            {
                "role": "assistant",
                "content": "No PDF is loaded yet. Please upload a text-based PDF on the left first.",
            }
        )
        return chat_history, "", "_No PDF loaded._", "No PDF uploaded."

    try:
        retriever, page_count, chunk_count = _get_or_build_retriever(
            pdf_path, int(chunk_size)
        )
    except ValueError as exc:
        # Handles unreadable, encrypted, and scanned (no extractable text) PDFs.
        chat_history.append({"role": "user", "content": cleaned})
        chat_history.append({"role": "assistant", "content": f"PDF error: {exc}"})
        return chat_history, "", "_No passages could be extracted from this PDF._", f"PDF error: {exc}"
    except Exception as exc:
        chat_history.append({"role": "user", "content": cleaned})
        chat_history.append(
            {"role": "assistant", "content": f"Could not load the PDF: {exc}"}
        )
        return chat_history, "", "_Indexing failed._", f"Error: {exc}"

    result = answer(
        question=cleaned,
        retriever=retriever,
        top_k=int(top_k),
        threshold=float(threshold),
    )

    if result["status"] == "ok":
        source_line = format_sources(result["sources"])
        assistant_msg = f"{result['answer']}\n\n**{source_line}**"
    elif result["status"] in {"below_threshold", "not_found_model"}:
        assistant_msg = f"{result['answer']}\n\n**Sources: none**"
    else:
        # missing_api_key, api_error, etc.
        assistant_msg = f"{result['answer']}"

    chat_history.append({"role": "user", "content": cleaned})
    chat_history.append({"role": "assistant", "content": assistant_msg})

    passages_md = _format_passages(result["retrieved_chunks"], float(threshold))
    status_text = (
        f"Indexed **{pdf_path.name}** ({page_count} pages, {chunk_count} chunks) | "
        f"Last query status: `{result['status']}` | "
        f"Best similarity score: `{result['best_score']:.4f}`"
    )
    return chat_history, "", passages_md, status_text


def clear_chat() -> tuple[list[dict[str, str]], str, str]:
    """Reset the conversation and passages viewer."""
    return [], "", "_No passages retrieved yet._"


def build_app() -> gr.Blocks:
    """Construct the Gradio Blocks application."""
    default_pdf_value = str(DEFAULT_PDF) if DEFAULT_PDF.exists() else None
    initial_status = (
        on_pdf_or_chunk_change(default_pdf_value, DEFAULT_CHUNK_SIZE)
        if default_pdf_value
        else "No PDF uploaded. Please upload a text-based PDF to begin."
    )

    with gr.Blocks(title="Chat with Your Notes — Week 3 RAG") as demo:
        gr.Markdown(
            "# Chat with Your Notes\n"
            "Ask questions about your study PDF using local semantic search "
            "(`all-MiniLM-L6-v2`) and grounded answers from Gemini (`gemini-2.5-flash`)."
        )

        with gr.Row():
            with gr.Column(scale=1):
                pdf_input = gr.File(
                    label="Study PDF (text-based)",
                    value=default_pdf_value,
                    file_types=[".pdf"],
                )
                top_k_slider = gr.Slider(
                    minimum=1,
                    maximum=5,
                    step=1,
                    value=3,
                    label="Number of passages (top-k)",
                )
                chunk_size_slider = gr.Slider(
                    minimum=200,
                    maximum=1200,
                    step=50,
                    value=DEFAULT_CHUNK_SIZE,
                    label="Chunk size (characters)",
                )
                threshold_slider = gr.Slider(
                    minimum=0.0,
                    maximum=0.9,
                    step=0.01,
                    value=DEFAULT_THRESHOLD,
                    label="Similarity threshold",
                )
                status_box = gr.Markdown(value=initial_status)

            with gr.Column(scale=2):
                chatbot = gr.Chatbot(
                    label="Conversation",
                    height=430,
                    placeholder="Upload a PDF and ask a question below.",
                )
                with gr.Row():
                    question_box = gr.Textbox(
                        label="Your question",
                        placeholder="e.g., Why can accuracy be misleading on imbalanced datasets?",
                        scale=4,
                    )
                    ask_btn = gr.Button("Ask", variant="primary", scale=1)
                    clear_btn = gr.Button("Clear", scale=1)

                with gr.Accordion("Retrieved passages & similarity scores", open=False):
                    passages_md = gr.Markdown("_No passages retrieved yet._")

        pdf_input.change(
            fn=on_pdf_or_chunk_change,
            inputs=[pdf_input, chunk_size_slider],
            outputs=[status_box],
        )
        chunk_size_slider.change(
            fn=on_pdf_or_chunk_change,
            inputs=[pdf_input, chunk_size_slider],
            outputs=[status_box],
        )

        ask_inputs = [
            question_box,
            chatbot,
            pdf_input,
            top_k_slider,
            chunk_size_slider,
            threshold_slider,
        ]
        ask_outputs = [chatbot, question_box, passages_md, status_box]

        ask_btn.click(fn=handle_question, inputs=ask_inputs, outputs=ask_outputs)
        question_box.submit(fn=handle_question, inputs=ask_inputs, outputs=ask_outputs)
        clear_btn.click(fn=clear_chat, outputs=[chatbot, question_box, passages_md])

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch(inbrowser=False, theme=gr.themes.Soft())
