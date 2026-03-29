"""
Central configuration for NUST Bank AI Assistant.
All constants, model paths, and hyperparameters are defined here.
"""

import os

# ─── Paths ───────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")
SYNTHETIC_DATA_DIR = os.path.join(DATA_DIR, "synthetic")

# ─── Model Configuration ────────────────────────────────────────────────────
LLM_MODEL_ID = "microsoft/Phi-3.5-mini-instruct"
EMBEDDING_MODEL_ID = "BAAI/bge-small-en-v1.5"
RERANKER_MODEL_ID = "cross-encoder/ms-marco-MiniLM-L-6-v2"
EMBEDDING_DIM = 384

# ─── Generation Hyperparameters ─────────────────────────────────────────────
MAX_NEW_TOKENS = 512
TEMPERATURE = 0.3
TOP_P = 0.9
REPETITION_PENALTY = 1.1

# ─── Retrieval Configuration ────────────────────────────────────────────────
CHROMA_COLLECTION_NAME = "nust_bank"
TOP_K_RETRIEVAL = 10          # candidates from each retriever
TOP_K_RERANK = 5              # final chunks after reranking
RRF_K = 60                    # reciprocal rank fusion constant
BM25_WEIGHT = 0.4             # weight for BM25 in hybrid score
DENSE_WEIGHT = 0.6            # weight for dense in hybrid score

# ─── Chunking Configuration ─────────────────────────────────────────────────
EMBEDDING_BATCH_SIZE = 64

# ─── API Configuration ──────────────────────────────────────────────────────
API_HOST = "0.0.0.0"
API_PORT = 8000
MAX_QUERY_LENGTH = 1000

# ─── Guard Rails ────────────────────────────────────────────────────────────
GUARDRAIL_ENABLED = True
MAX_INPUT_LENGTH = 1000
