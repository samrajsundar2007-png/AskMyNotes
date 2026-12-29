# Mini Project 3 — Sample RAG Outputs

- **Document:** `data/sample_notes.pdf` (10 pages, 132 chunks)
- **Settings:** `chunk_size=300`, `overlap=50`, `top_k=3`, `threshold=0.45`
- **GEMINI_API_KEY configured during this run:** `No`

---

## Q1 (answerable)
**Question:** What is the difference between binary classification, multiclass classification, and regression?
**Retrieved:** p.2 (0.7951), p.2 (0.4645), p.2 (0.4504)
**Status:** `missing_api_key` | **Used LLM:** `False`

**Answer:** GEMINI_API_KEY is not set. Set it as an environment variable (or in week3_chat_with_notes/.env) to generate answers with Gemini. Relevant passages were still retrieved (best score: 0.795).

**Sources: none**

---

## Q2 (answerable)
**Question:** How does the k-Means clustering algorithm update its centroids, and how do you choose k?
**Retrieved:** p.3 (0.6346), p.3 (0.6050), p.3 (0.5861)
**Status:** `missing_api_key` | **Used LLM:** `False`

**Answer:** GEMINI_API_KEY is not set. Set it as an environment variable (or in week3_chat_with_notes/.env) to generate answers with Gemini. Relevant passages were still retrieved (best score: 0.635).

**Sources: none**

---

## Q3 (answerable)
**Question:** What is data leakage, and how should feature scaling be applied to prevent it?
**Retrieved:** p.4 (0.5420), p.4 (0.4736), p.10 (0.4508)
**Status:** `missing_api_key` | **Used LLM:** `False`

**Answer:** GEMINI_API_KEY is not set. Set it as an environment variable (or in week3_chat_with_notes/.env) to generate answers with Gemini. Relevant passages were still retrieved (best score: 0.542).

**Sources: none**

---

## Q4 (answerable)
**Question:** How does L1 (Lasso) regularization differ from L2 (Ridge) regularization?
**Retrieved:** p.5 (0.6760), p.5 (0.5526), p.5 (0.4427)
**Status:** `missing_api_key` | **Used LLM:** `False`

**Answer:** GEMINI_API_KEY is not set. Set it as an environment variable (or in week3_chat_with_notes/.env) to generate answers with Gemini. Relevant passages were still retrieved (best score: 0.676).

**Sources: none**

---

## Q5 (answerable)
**Question:** Why can accuracy be misleading on an imbalanced fraud detection dataset?
**Retrieved:** p.6 (0.6572), p.6 (0.5651), p.6 (0.4230)
**Status:** `missing_api_key` | **Used LLM:** `False`

**Answer:** GEMINI_API_KEY is not set. Set it as an environment variable (or in week3_chat_with_notes/.env) to generate answers with Gemini. Relevant passages were still retrieved (best score: 0.657).

**Sources: none**

---

## Q6 (answerable)
**Question:** What happens during gradient descent when the learning rate is too small versus too large?
**Retrieved:** p.7 (0.6039), p.7 (0.5817), p.7 (0.5236)
**Status:** `missing_api_key` | **Used LLM:** `False`

**Answer:** GEMINI_API_KEY is not set. Set it as an environment variable (or in week3_chat_with_notes/.env) to generate answers with Gemini. Relevant passages were still retrieved (best score: 0.604).

**Sources: none**

---

## Q7 (answerable)
**Question:** Why do neural networks need nonlinear activation functions, and which activation is typically used in hidden layers?
**Retrieved:** p.8 (0.5266), p.8 (0.5198), p.8 (0.5169)
**Status:** `missing_api_key` | **Used LLM:** `False`

**Answer:** GEMINI_API_KEY is not set. Set it as an environment variable (or in week3_chat_with_notes/.env) to generate answers with Gemini. Relevant passages were still retrieved (best score: 0.527).

**Sources: none**

---

## Q8 (answerable)
**Question:** How does bagging differ from boosting in terms of reducing bias and variance?
**Retrieved:** p.9 (0.6471), p.9 (0.4474), p.5 (0.3789)
**Status:** `missing_api_key` | **Used LLM:** `False`

**Answer:** GEMINI_API_KEY is not set. Set it as an environment variable (or in week3_chat_with_notes/.env) to generate answers with Gemini. Relevant passages were still retrieved (best score: 0.647).

**Sources: none**

---

## Q9 (unanswerable_in_domain)
**Question:** What is the mathematical formula for multi-head scaled dot-product attention in Transformers?
**Retrieved:** p.4 (0.3440), p.8 (0.2591), p.8 (0.2587)
**Status:** `below_threshold` | **Used LLM:** `False`

**Answer:** I could not find this in the document.

**Sources: none**

---

## Q10 (unanswerable_in_domain)
**Question:** How does LoRA reduce the number of trainable parameters when fine-tuning large language models?
**Retrieved:** p.5 (0.3815), p.10 (0.3686), p.9 (0.3619)
**Status:** `below_threshold` | **Used LLM:** `False`

**Answer:** I could not find this in the document.

**Sources: none**

---

## Q11 (off_topic)
**Question:** Who won the 2018 football world cup?
**Retrieved:** p.6 (0.1617), p.9 (0.1565), p.7 (0.1290)
**Status:** `below_threshold` | **Used LLM:** `False`

**Answer:** I could not find this in the document.

**Sources: none**

---

## Q12 (off_topic)
**Question:** What is the best recipe for homemade chocolate chip cookies?
**Retrieved:** p.7 (0.1384), p.7 (0.1357), p.7 (0.1129)
**Status:** `below_threshold` | **Used LLM:** `False`

**Answer:** I could not find this in the document.

**Sources: none**

---
