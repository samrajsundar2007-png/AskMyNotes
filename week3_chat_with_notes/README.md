# Week 3: Embeddings, Semantic Search & RAG — Chat with Your Notes

**Skill Nexis — Generative AI & LLM Internship**
Covers both **Assignment 3 (Document Retrieval Evaluation)** and **Mini Project 3 (Chat with Your Notes)**.

This project builds a local semantic search engine over a text-based study PDF (`data/sample_notes.pdf`, 10 original pages on *Introduction to Machine Learning*) using `sentence-transformers` (`all-MiniLM-L6-v2` on CPU) and pairs it with Gemini (`gemini-2.5-flash`) for grounded, source-cited answers. Every metric, table, plot, and page citation comes directly from running the code — nothing is hardcoded or fabricated.

---

## How It Works (Pipeline Diagram)

```text
+---------------------+
|  Text-based PDF     |   pypdf (extract_pages)
|  (1-based pages)    |   Raises clear errors for missing, corrupt, or scanned PDFs
+----------+----------+
           |
           v
+---------------------+
|  Page-aware Chunks  |   chunk_pages(chunk_size, overlap=50)
|  (never cross page) |   Prefers sentence boundaries; each chunk has 1 page number
+----------+----------+
           |
           v
+---------------------+
|  Embeddings         |   sentence-transformers: all-MiniLM-L6-v2 (CPU, 384-dim)
|  (L2-normalized)    |   Model loaded once and cached in memory
+----------+----------+
           |
           v
+---------------------+
|  Semantic Retrieval |   Retriever.search(question, top_k=3)
|  (cosine similarity)|   Dot product of normalized vectors -> ranked chunks + scores
+----------+----------+
           |
           v
+---------------------+
|  Threshold Gate     |   best_score < 0.45 ?
|  (data-driven)      |   -> Return "I could not find this in the document." (no LLM call)
+----------+----------+
           |  (best_score >= 0.45)
           v
+---------------------+
|  Gemini Generation  |   gemini-2.5-flash, temperature=0.1
|  (strict grounding) |   Answers ONLY from retrieved context; returns exact refusal
+----------+----------+   if context is insufficient
           |
           v
+---------------------+
|  Answer + Sources   |   "Sources: page 2, ..." (always from chunk metadata)
+---------------------+   "Sources: none" if not found or errored
```

---

## Project Structure

```text
week3_chat_with_notes/
├── data/
│   └── sample_notes.pdf                 # 10-page text-based ML study guide (generated via reportlab)
├── outputs/
│   ├── chunk_size_comparison.png        # Top-1 & Top-3 hit rates (300 vs 800 chars)
│   ├── retrieval_results.csv            # Full 20-row evaluation table with manual_review column
│   ├── threshold_selection.png          # Best similarity scores for all 12 questions + threshold line
│   ├── test_results.csv                 # Full 12-question end-to-end pipeline results
│   └── sample_answers.md                # Readable per-question outputs with page references
├── generate_sample_pdf.py               # Reproducible script that generates data/sample_notes.pdf
├── retrieval.py                         # PDF extraction, chunking, cached embeddings, Retriever class
├── rag.py                               # Prompt building, threshold gate, Gemini call, error handling
├── app.py                               # Gradio web chat interface
├── assignment3_retrieval_evaluation.ipynb
├── mini_project3_chat_with_notes.ipynb
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## Setup

1. **Create and activate a virtual environment** (Python 3.10+ recommended):

   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```

2. **Install dependencies:**

   ```bash
   cd week3_chat_with_notes
   pip install -r requirements.txt
   ```

3. **Set `GEMINI_API_KEY`** (never hardcode it in source files or commit `.env`):

   - **Option A — `.env` file (recommended):**
     Copy `.env.example` to `.env` and replace the placeholder with your key from Google AI Studio.
   - **Option B — Windows PowerShell (current session):**
     ```powershell
     $env:GEMINI_API_KEY="your_real_key_here"
     ```
   - **Option C — macOS / Linux:**
     ```bash
     export GEMINI_API_KEY="your_real_key_here"
     ```

   > Retrieval, evaluation, and below-threshold rejection run 100% locally without an API key. Answer generation for questions passing the threshold requires `GEMINI_API_KEY`.

---

## How to Run

```bash
# (Optional) Regenerate the 10-page sample PDF
python generate_sample_pdf.py

# Run Assignment 3 notebook (top to bottom)
jupyter nbconvert --to notebook --execute --inplace assignment3_retrieval_evaluation.ipynb

# Run Mini Project 3 notebook (top to bottom)
jupyter nbconvert --to notebook --execute --inplace mini_project3_chat_with_notes.ipynb

# Or open interactively in Jupyter
jupyter lab

# Launch the Gradio chat app
python app.py
```

---

## Real Experimental Results

### Assignment 3 — Chunk Size Comparison (`overlap = 50`, `top_k = 3`)

Hit rates are evaluated across the **8 answerable questions** (`Q1`–`Q8`), each targeting a distinct page (pages 2–9). `Q9`–`Q10` are unanswerable ML questions (Transformer attention formula, LoRA fine-tuning).

| Chunk Size | Chunks | Top-1 Hit Rate | Top-3 Hit Rate | Mean Top-1 (Answerable) | Mean Top-1 (Unanswerable) | Min Answerable − Max Unanswerable Gap |
|---:|---:|---:|---:|---:|---:|---:|
| **300 chars** | 132 | **8 / 8 (100.0%)** | **8 / 8 (100.0%)** | **0.6353** | 0.3628 | **0.1451** (`0.5266 − 0.3815`) |
| 800 chars | 44 | 7 / 8 (87.5%) | 8 / 8 (100.0%) | 0.5918 | 0.3163 | 0.0453 (`0.4314 − 0.3861`) |

**Key takeaway:** Smaller `300`-char chunks kept each vector focused on one concept, preventing page 10's glossary summary from beating page 4's dedicated *Data Leakage* section on `Q3` (`0.4461` vs. `0.4370` with `800`-char chunks). See `outputs/chunk_size_comparison.png` and `outputs/retrieval_results.csv`.

### Mini Project 3 — End-to-End Pipeline (`chunk_size = 300`, `overlap = 50`, `top_k = 3`, `threshold = 0.45`)

Threshold `0.45` was chosen directly from data: the midpoint between the highest unanswerable/off-topic score (`Q10`: `0.3815`) and the lowest answerable score (`Q7`: `0.5266`), giving `(0.3815 + 0.5266) / 2 = 0.4541 → 0.45`. See `outputs/threshold_selection.png`.

| ID | Category | Retrieved Pages | Top-1 Score | Status | Source Pages | Not-Found Correct |
|---|---|---|---:|---|---|---|
| Q1 | answerable | 2, 2, 2 | 0.7951 | `missing_api_key` | none | SKIPPED (no API key) |
| Q2 | answerable | 3, 3, 3 | 0.6346 | `missing_api_key` | none | SKIPPED (no API key) |
| Q3 | answerable | 4, 4, 10 | 0.5420 | `missing_api_key` | none | SKIPPED (no API key) |
| Q4 | answerable | 5, 5, 5 | 0.6760 | `missing_api_key` | none | SKIPPED (no API key) |
| Q5 | answerable | 6, 6, 6 | 0.6572 | `missing_api_key` | none | SKIPPED (no API key) |
| Q6 | answerable | 7, 7, 7 | 0.6039 | `missing_api_key` | none | SKIPPED (no API key) |
| Q7 | answerable | 8, 8, 8 | 0.5266 | `missing_api_key` | none | SKIPPED (no API key) |
| Q8 | answerable | 9, 9, 5 | 0.6471 | `missing_api_key` | none | SKIPPED (no API key) |
| Q9 | unanswerable_in_domain | 4, 8, 8 | 0.3440 | `below_threshold` | none | **True** |
| Q10 | unanswerable_in_domain | 5, 10, 9 | 0.3815 | `below_threshold` | none | **True** |
| Q11 | off_topic | 6, 9, 7 | 0.1617 | `below_threshold` | none | **True** |
| Q12 | off_topic | 7, 7, 7 | 0.1384 | `below_threshold` | none | **True** |

> **Honesty note:** `GEMINI_API_KEY` was not set in the execution environment when these notebooks ran, so `Q1`–`Q8` clearly report `missing_api_key` instead of fabricated answers. Once you add your own `GEMINI_API_KEY` and re-run `mini_project3_chat_with_notes.ipynb`, `outputs/test_results.csv` and `outputs/sample_answers.md` will populate with live Gemini answers and page citations.

---

## 3 Sample Outputs (from the Real Run)

1. **Q1 — Answerable (retrieved correctly, awaiting API key):**
   - **Question:** *What is the difference between binary classification, multiclass classification, and regression?*
   - **Retrieved:** `p.2 (0.7951), p.2 (0.4645), p.2 (0.4504)`
   - **Status:** `missing_api_key` (passed threshold `0.45`)
   - **Output:** `GEMINI_API_KEY is not set. Set it as an environment variable (or in week3_chat_with_notes/.env) to generate answers with Gemini. Relevant passages were still retrieved (best score: 0.795).`
   - **Sources:** `none` (will display `Sources: page 2` once `GEMINI_API_KEY` is configured)

2. **Q10 — Hard In-Domain Unanswerable (rejected before calling Gemini):**
   - **Question:** *How does LoRA reduce the number of trainable parameters when fine-tuning large language models?*
   - **Retrieved:** `p.5 (0.3815), p.10 (0.3686), p.9 (0.3619)`
   - **Status:** `below_threshold` (`0.3815 < 0.45`, LLM not called)
   - **Output:** `I could not find this in the document.`
   - **Sources:** `none`

3. **Q11 — Off-Topic (rejected before calling Gemini):**
   - **Question:** *Who won the 2018 football world cup?*
   - **Retrieved:** `p.6 (0.1617), p.9 (0.1565), p.7 (0.1290)`
   - **Status:** `below_threshold` (`0.1617 < 0.45`, LLM not called)
   - **Output:** `I could not find this in the document.`
   - **Sources:** `none`

---

## Limitations and Next Steps

- **No OCR for scanned PDFs:** `pypdf` extracts embedded text only; image-only PDFs raise a clear error telling the user OCR is unsupported. *Next step:* add optional Tesseract / Docling OCR fallback.
- **Fixed-size character chunking:** Splitting by character count (even at sentence boundaries) can separate a table header from its rows or split multi-step proofs. *Next step:* try recursive/heading-aware semantic chunking and parent-document retrieval.
- **Dense-only, in-memory search:** Works effortlessly for dozens of pages, but forgets embeddings on restart and can miss exact acronyms or rare symbols. *Next step:* persist vectors in **ChromaDB** or **FAISS**, combine dense embeddings with **BM25 hybrid search**, and add a **cross-encoder re-ranker** before sending top passages to Gemini.
- **Small threshold calibration set:** `threshold = 0.45` was tuned on 12 questions against one 10-page PDF. *Next step:* validate on a larger multi-document evaluation set and track automated faithfulness/relevance metrics (e.g., RAGAS).
