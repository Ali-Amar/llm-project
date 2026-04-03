# Architecture Design Document

## System Architecture

The NUST Bank AI Assistant uses a Retrieval-Augmented Generation (RAG) architecture with hybrid retrieval and multi-layer safety mechanisms.

## Component Overview

### 1. Data Ingestion Pipeline

**Input:** Excel workbook (36 sheets) + JSON FAQ file  
**Output:** 305+ preprocessed Q&A chunks

- **Excel Parser:** Auto-detects Q&A structure across sheets using heuristics (question detection, best-column identification, multi-column merging)
- **JSON Parser:** Handles categorized FAQ format
- **Preprocessor:** PII anonymization (phone, CNIC, email, account numbers), text normalization, deduplication by question+answer prefix

### 2. Retrieval System (Hybrid)

Three-stage retrieval for maximum relevance:

**Stage 1 — Parallel Retrieval:**
- **Dense (ChromaDB + BGE):** Captures semantic similarity. Handles paraphrased queries well. Weakness: misses exact keyword matches for product abbreviations.
- **BM25 (rank_bm25):** Captures exact keyword matches. Handles product names like "NUST4Car", "PLS", "ESFCA" well. Weakness: doesn't understand meaning.

**Stage 2 — Reciprocal Rank Fusion (RRF):**
- Merges ranked results from both retrievers using `score = Σ 1/(k + rank)` where k=60
- Robust to different score scales between BM25 and cosine similarity
- Documents found by both retrievers get boosted

**Stage 3 — Cross-Encoder Reranking:**
- ms-marco-MiniLM-L-6-v2 jointly attends to query and each candidate
- Re-scores top 20 merged candidates
- Returns final top-5 most relevant chunks

### 3. LLM Generation

**Model:** Phi-3.5-mini-instruct (3.8B parameters)

**Why Phi-3.5:**
- 128K context window — fits multiple retrieved chunks + system prompt
- Strong instruction-following on benchmarks (MMLU, MT-Bench)
- 3.8B params — well within the 6B project limit
- MIT license — unrestricted academic use
- Efficient inference on T4/A100

**Fine-tuning:** QLoRA (4-bit NF4 quantization + LoRA rank-16 adapters)
- 500+ synthetic training examples
- 3 epochs on A100
- Trainable params: ~0.5% of total

### 4. Guard Rails (3 Layers)

See `docs/guard_rails.md` for detailed design.

### 5. API Layer

FastAPI with three primary endpoints:
- `/chat` — synchronous chat
- `/chat/stream` — Server-Sent Events streaming
- `/upload-document` — real-time knowledge base expansion

### 6. Frontend

Vanilla HTML/CSS/JS chat interface with:
- SSE streaming consumption for real-time token display
- Source citation display
- Document upload tab
- Connection status indicator

## Data Flow

```
User Query
    │
    ▼
[Input Filter] ──blocked──► Refusal Response
    │ safe
    ▼
[BM25 Search] ──┐
                 ├──► [RRF Fusion] ──► [Reranker] ──► Top-5 Chunks
[Dense Search] ──┘
    │
    ▼
[Prompt Builder] ──► System Prompt + Context + Query
    │
    ▼
[Phi-3.5 Generate] ──► Raw Response
    │
    ▼
[Output Filter] ──► PII Redacted + Warnings
    │
    ▼
User Response (+ Sources)
```

## Design Decisions

| Decision | Rationale |
|---|---|
| Hybrid over dense-only | BM25 catches exact product name matches that dense embeddings miss |
| RRF over linear combination | Score-scale agnostic — works without tuning weights |
| Cross-encoder reranker | Joint attention produces much better relevance than bi-encoder similarity |
| QLoRA over full fine-tuning | Feasible on Colab; 4-bit quantization + LoRA = <1% trainable params |
| 3-layer guard rails | Defense in depth — no single layer needs to be perfect |
| Regex over ML for jailbreak detection | Fast, interpretable, no additional model loading |
| FastAPI over Flask | Native async, SSE support, auto-generated API docs |
