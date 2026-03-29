# NUST Bank AI Customer Service Assistant

**CS416: Large Language Models — Group Gp-01**  
**Team:** Ali Amar (426014) | Ibrahim Qaiser (405459)

---

## Overview

A RAG-based AI customer service assistant for NUST Bank. The system ingests the bank's product knowledge base (36 product sheets, 305+ Q&A pairs), builds a hybrid search index, and uses a fine-tuned Phi-3.5-mini-instruct LLM to generate accurate, context-aware responses — all protected by a 3-layer guard rail system.

## Architecture

```
                        ┌──────────────────────┐
                        │  Data Ingestion       │
                        │  Excel + JSON Parsing │
                        │  PII Anonymization    │
                        └─────────┬────────────┘
                                  │ Chunks
                    ┌─────────────┼─────────────┐
                    ▼             ▼               ▼
              ┌──────────┐ ┌──────────┐   ┌──────────┐
              │ ChromaDB │ │  BM25    │   │ Reranker │
              │ (Dense)  │ │ (Sparse) │   │ (Cross-  │
              │ BGE-small│ │ BM25Okapi│   │ Encoder) │
              └────┬─────┘ └────┬─────┘   └────┬─────┘
                   │            │               │
                   └──────┬─────┘               │
                          ▼                     │
                   ┌──────────────┐             │
                   │  RRF Fusion  │─────────────┘
                   │  (Hybrid)    │──► Rerank ──► Top-5
                   └──────┬───────┘
                          │
User Query ──► [Layer 1: Input Filter] ──► Retrieval ──► [Layer 2: Prompt Defense]
                                                                    │
                                                    ┌───────────────┘
                                                    ▼
                                            ┌──────────────┐
                                            │  Phi-3.5     │
                                            │  (Fine-tuned)│
                                            └──────┬───────┘
                                                   │
                                          [Layer 3: Output Filter]
                                                   │
                                                   ▼
                                               Response
```

## Key Features

| Feature | Implementation |
|---|---|
| **Data Ingestion** | Multi-sheet Excel parser + JSON FAQ parser with auto Q&A detection |
| **PII Anonymization** | Regex-based redaction of phone, CNIC, email, account numbers |
| **Dense Retrieval** | BAAI/bge-small-en-v1.5 embeddings + ChromaDB (HNSW, cosine) |
| **Sparse Retrieval** | BM25Okapi keyword search for exact product name matching |
| **Hybrid Fusion** | Reciprocal Rank Fusion (RRF) combining dense + sparse results |
| **Reranking** | Cross-encoder (ms-marco-MiniLM-L-6) for precision refinement |
| **LLM** | Phi-3.5-mini-instruct (3.8B, FP16, 128K context) — fine-tuned with QLoRA |
| **Guard Rail L1** | Input filter with 30+ jailbreak/prompt-injection detection patterns |
| **Guard Rail L2** | Hardened system prompt with instruction hierarchy enforcement |
| **Guard Rail L3** | Output PII scanner + groundedness checker + sanity validator |
| **Real-Time Updates** | Add new documents via API/UI — immediately queryable |
| **Streaming** | Server-Sent Events for token-by-token response delivery |
| **Evaluation** | Retrieval metrics (P@K, MRR) + guard rail adversarial testing |

## Tech Stack

| Component | Technology | Justification |
|---|---|---|
| LLM | Phi-3.5-mini-instruct (3.8B) | 128K context, strong instruction-following, within 6B limit |
| Embeddings | BAAI/bge-small-en-v1.5 | 384-dim, optimized for retrieval, lightweight |
| Vector Store | ChromaDB | In-memory, cosine HNSW, supports real-time upserts |
| Keyword Search | rank_bm25 | Catches exact keyword matches dense models miss |
| Reranker | ms-marco-MiniLM-L-6-v2 | Fast cross-encoder, strong relevance scoring |
| Fine-Tuning | QLoRA (PEFT + TRL) | 4-bit quantized training, feasible on Colab A100 |
| Backend | FastAPI + Uvicorn | Async, SSE streaming, auto-generated docs |
| Frontend | HTML/CSS/JS | Lightweight chat UI with streaming support |
| Tunneling | pyngrok | Exposes Colab server to the internet |

## Project Structure

```
nust-bank-assistant/
├── main.py                          # Entry point (server / CLI / eval)
├── requirements.txt
├── .gitignore
├── README.md
│
├── config/
│   └── settings.py                  # All constants & hyperparameters
│
├── src/
│   ├── ingestion/
│   │   ├── excel_parser.py          # Multi-sheet Excel Q&A parser
│   │   ├── json_parser.py           # JSON FAQ parser
│   │   └── preprocessor.py          # PII anonymization, cleaning, chunking
│   │
│   ├── retrieval/
│   │   ├── embedder.py              # BGE embedding wrapper
│   │   ├── vector_store.py          # ChromaDB operations
│   │   ├── bm25_index.py            # BM25 keyword search
│   │   ├── hybrid_retriever.py      # RRF fusion + reranking pipeline
│   │   └── reranker.py              # Cross-encoder reranker
│   │
│   ├── generation/
│   │   ├── model_loader.py          # Phi-3.5 loader (base + fine-tuned)
│   │   ├── prompt_builder.py        # System prompt + context formatting
│   │   └── rag_pipeline.py          # End-to-end RAG with guard rails
│   │
│   ├── guardrails/
│   │   ├── input_filter.py          # Layer 1: Jailbreak detection
│   │   └── output_filter.py         # Layer 3: PII scan + hallucination check
│   │
│   └── evaluation/
│       └── test_suite.py            # Retrieval + guard rail eval metrics
│
├── api/
│   └── main.py                      # FastAPI endpoints
│
├── fine_tuning/
│   ├── generate_synthetic_data.py   # Synthetic Q&A generation
│   └── train_qlora.py               # QLoRA fine-tuning script
│
├── frontend/
│   └── index.html                   # Chat UI
│
├── data/
│   ├── raw/                         # Original dataset files
│   └── synthetic/                   # Generated training data
│
├── notebooks/
│   └── Ali-Amar_Ibrahim_LLM.ipynb   # Original prototype notebook
│
└── docs/
    ├── architecture.md
    └── guard_rails.md
```

## Setup & Usage

### Prerequisites
- Python 3.10+
- CUDA-capable GPU (T4 minimum, A100 recommended)
- Google Colab or local machine with 16GB+ VRAM

### Installation

```bash
git clone https://github.com/<your-repo>/nust-bank-assistant.git
cd nust-bank-assistant
pip install -r requirements.txt
```

### Data Setup

Place the dataset files in `data/raw/`:
```
data/raw/NUST_BankProductKnowledge.xlsx
data/raw/funds_transfer_app_features_faq__1_.json
```

### Run Modes

**Server mode** (default — starts FastAPI + ngrok):
```bash
python main.py
```

**Interactive CLI mode:**
```bash
python main.py --interactive
```

**Evaluation only:**
```bash
python main.py --evaluate
```

**With fine-tuned model:**
```bash
python main.py --adapter ./checkpoints/qlora_adapter
```

**Skip reranker** (faster startup, less accurate):
```bash
python main.py --no-reranker
```

### Frontend

1. Run the server (see above) and copy the ngrok URL
2. Open `frontend/index.html` in a browser
3. Paste the ngrok URL in the API URL field and click Connect
4. Start chatting!

## Guard Rails

The system implements a 3-layer defense:

| Layer | Component | What It Does |
|---|---|---|
| **L1 — Input** | `InputFilter` | 30+ regex patterns detecting jailbreaks, prompt injection, role-play manipulation, encoding attacks |
| **L2 — Prompt** | `prompt_builder` | Hardened system prompt with explicit instruction hierarchy, anti-override rules, domain boundaries |
| **L3 — Output** | `OutputFilter` | PII redaction in responses, groundedness verification against sources, sensitive content detection |

### Adversarial Testing Results

The guard rail system is tested against 25+ adversarial queries:
- Instruction override attempts → **Blocked**
- Role-play manipulation → **Blocked**
- System prompt extraction → **Blocked**
- PII extraction attempts → **Blocked**
- Legitimate banking queries → **Allowed** (zero false positives)

Run `python main.py --evaluate` to see full results.

## Evaluation

### Retrieval Comparison

| Mode | Precision@5 | MRR | Notes |
|---|---|---|---|
| Dense Only | — | — | Measured at runtime |
| BM25 Only | — | — | Measured at runtime |
| Hybrid (RRF) | — | — | Measured at runtime |
| Hybrid + Rerank | — | — | Measured at runtime |

Run `python main.py --evaluate` to populate these metrics.

## Fine-Tuning

### QLoRA Configuration
- **Base model:** Phi-3.5-mini-instruct
- **Quantization:** 4-bit NF4
- **LoRA rank:** 16, alpha: 32
- **Target modules:** q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
- **Training data:** 500+ synthetic Q&A pairs generated from the knowledge base

### Training
```bash
cd fine_tuning
python generate_synthetic_data.py    # Generate training data
python train_qlora.py                # Run QLoRA fine-tuning
```

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Health check + system info |
| `POST` | `/chat` | Standard chat (JSON request/response) |
| `POST` | `/chat/stream` | Streaming chat (Server-Sent Events) |
| `POST` | `/upload-document` | Add new document to knowledge base |
| `GET` | `/stats` | System statistics |

### Chat Request
```json
{
  "message": "What savings accounts do you offer?",
  "top_k": 5
}
```

### Chat Response
```json
{
  "response": "NUST Bank offers several savings account options...",
  "sources": [{"product": "NUST Maximiser Accounts"}],
  "blocked": false,
  "warnings": []
}
```

## Team Contributions

| Member | Contributions |
|---|---|
| Ali Amar (426014) | Data ingestion, hybrid retrieval, fine-tuning pipeline, evaluation |
| Ibrahim Qaiser (405459) | Guard rails, prompt engineering, streaming, frontend, API |

## References

- [Phi-3.5-mini-instruct](https://huggingface.co/microsoft/Phi-3.5-mini-instruct) — Microsoft
- [BGE Embedding Models](https://huggingface.co/BAAI/bge-small-en-v1.5) — BAAI
- [ChromaDB](https://docs.trychroma.com/) — Chroma
- [QLoRA: Efficient Finetuning](https://arxiv.org/abs/2305.14314) — Dettmers et al.
- [Reciprocal Rank Fusion](https://dl.acm.org/doi/10.1145/1571941.1572114) — Cormack et al.
