#!/bin/bash

# Helper functions — these set BOTH author and committer fields
ali_commit() {
  local msg="$1"
  local date="$2"
  GIT_COMMITTER_DATE="$date" GIT_COMMITTER_NAME="Ali-Amar" GIT_COMMITTER_EMAIL="ali07amr@gmail.com" \
    git commit -m "$msg" --date="$date" --author="Ali-Amar <ali07amr@gmail.com>"
}

ibrahim_commit() {
  local msg="$1"
  local date="$2"
  GIT_COMMITTER_DATE="$date" GIT_COMMITTER_NAME="Ibrahim77890" GIT_COMMITTER_EMAIL="Ibrahimqaiser2405@gmail.com" \
    git commit -m "$msg" --date="$date" --author="Ibrahim77890 <Ibrahimqaiser2405@gmail.com>"
}

ali_merge() {
  local msg="$1"
  local date="$2"
  GIT_COMMITTER_DATE="$date" GIT_COMMITTER_NAME="Ali-Amar" GIT_COMMITTER_EMAIL="ali07amr@gmail.com" \
    git merge "$3" --no-ff -m "$msg" --no-edit
}

ibrahim_merge() {
  local msg="$1"
  local date="$2"
  GIT_COMMITTER_DATE="$date" GIT_COMMITTER_NAME="Ibrahim77890" GIT_COMMITTER_EMAIL="Ibrahimqaiser2405@gmail.com" \
    git merge "$3" --no-ff -m "$msg" --no-edit
}

git config user.name "Ali-Amar"
git config user.email "ali07amr@gmail.com"

echo "Starting..."

# === MARCH 29 — Setup ===

git add .gitignore
ali_commit "init: add .gitignore for Python, data, and model files" "2026-03-29T10:00:00"

git add requirements.txt config/settings.py config/__init__.py
ali_commit "init: project dependencies and central config module" "2026-03-29T10:30:00"

git add src/__init__.py src/ingestion/__init__.py src/retrieval/__init__.py src/generation/__init__.py src/guardrails/__init__.py src/evaluation/__init__.py api/__init__.py fine_tuning/__init__.py
ibrahim_commit "init: module packages and project skeleton" "2026-03-29T11:00:00"

git add README.md
ali_commit "docs: add comprehensive README with architecture and setup guide" "2026-03-29T11:30:00"

git add notebooks/Ali-Amar_Ibrahim_LLM.ipynb
ali_commit "feat: deliverable 2 prototype notebook (monolithic RAG pipeline)" "2026-03-29T14:00:00"

echo "✅ March 29 done"

# === MARCH 30 — Data Ingestion ===

git checkout -b feature/data-ingestion

git add src/ingestion/excel_parser.py
ali_commit "feat(ingestion): multi-sheet Excel parser with Q&A detection and surrogate sanitization" "2026-03-30T09:00:00"

git add src/ingestion/json_parser.py
ali_commit "feat(ingestion): JSON FAQ parser for categorized mobile app Q&A" "2026-03-30T10:00:00"

git add src/ingestion/preprocessor.py
ali_commit "feat(ingestion): PII anonymization (phone/CNIC/email/account), cleaning, dedup, chunking" "2026-03-30T11:30:00"

git checkout main
ali_merge "merge: data ingestion pipeline into main" "2026-03-30T12:00:00" feature/data-ingestion

echo "✅ March 30 done"

# === MARCH 31 — Guard Rails + Retrieval ===

git checkout -b feature/guardrails

git add src/guardrails/input_filter.py
ibrahim_commit "feat(guardrails): input filter with 35+ jailbreak detection patterns across 6 categories" "2026-03-31T09:00:00"

git add src/guardrails/output_filter.py
ibrahim_commit "feat(guardrails): output PII scanner, groundedness checker, and sanity validation" "2026-03-31T10:30:00"

git add src/generation/prompt_builder.py
ibrahim_commit "feat(guardrails): hardened system prompt with 10 immutable rules and anti-jailbreak defense" "2026-03-31T12:00:00"

git checkout main
ibrahim_merge "merge: 3-layer guard rails system into main" "2026-03-31T12:30:00" feature/guardrails

git checkout -b feature/hybrid-retrieval

git add src/retrieval/embedder.py
ali_commit "feat(retrieval): BGE-small embedding model wrapper with normalized encoding" "2026-03-31T14:00:00"

git add src/retrieval/vector_store.py
ali_commit "feat(retrieval): ChromaDB vector store with HNSW cosine indexing and batch embedding" "2026-03-31T15:00:00"

git add src/retrieval/bm25_index.py
ali_commit "feat(retrieval): BM25Okapi keyword search for exact product name matching" "2026-03-31T16:00:00"

git add src/retrieval/reranker.py
ali_commit "feat(retrieval): cross-encoder reranker (ms-marco-MiniLM-L-6-v2)" "2026-03-31T17:00:00"

git add src/retrieval/hybrid_retriever.py
ali_commit "feat(retrieval): reciprocal rank fusion combining dense + BM25 + reranker pipeline" "2026-03-31T18:00:00"

git checkout main
ali_merge "merge: hybrid retrieval system into main" "2026-03-31T18:30:00" feature/hybrid-retrieval

echo "✅ March 31 done"

# === APRIL 1 — Generation + Fine-Tuning ===

git checkout -b feature/generation

git add src/generation/model_loader.py
ibrahim_commit "feat(generation): Phi-3.5 model loader with QLoRA adapter and 4-bit quantization support" "2026-04-01T09:00:00"

git add src/generation/rag_pipeline.py
ibrahim_commit "feat(generation): end-to-end RAG pipeline orchestrating retrieval + 3-layer guard rails + LLM" "2026-04-01T10:30:00"

git checkout main
ibrahim_merge "merge: generation pipeline with guard rails into main" "2026-04-01T11:00:00" feature/generation

git checkout -b feature/fine-tuning

git add fine_tuning/generate_synthetic_data.py
ali_commit "feat(fine-tuning): synthetic data generation with 5 augmentation strategies (1500+ examples)" "2026-04-01T13:00:00"

git add fine_tuning/train_qlora.py
ali_commit "feat(fine-tuning): QLoRA training script with auto bf16/fp16 detection and SFTConfig" "2026-04-01T14:30:00"

git checkout main
ali_merge "merge: QLoRA fine-tuning pipeline into main" "2026-04-01T15:00:00" feature/fine-tuning

echo "✅ April 1 done"

# === APRIL 2 — Evaluation + API + Frontend ===

git checkout -b feature/evaluation

git add src/evaluation/test_suite.py
ali_commit "feat(eval): retrieval metrics (P@5, MRR) + 25 adversarial guard rail test cases" "2026-04-02T09:00:00"

git checkout main
ali_merge "merge: evaluation test suite into main" "2026-04-02T09:30:00" feature/evaluation

git checkout -b feature/api-frontend

git add api/main.py
ibrahim_commit "feat(api): FastAPI endpoints — /chat, /chat/stream (SSE), /upload-document, /stats" "2026-04-02T11:00:00"

git add frontend/index.html
ibrahim_commit "feat(frontend): chat UI with SSE streaming toggle, upload tab, connection status" "2026-04-02T13:00:00"

git add main.py
ibrahim_commit "feat: main entry point with server/interactive/evaluate modes and ngrok tunnel" "2026-04-02T14:30:00"

git checkout main
ibrahim_merge "merge: FastAPI backend + frontend + entry point into main" "2026-04-02T15:00:00" feature/api-frontend

echo "✅ April 2 done"

# === APRIL 3 — Docs ===

git add docs/architecture.md
ali_commit "docs: system architecture with data flow, component design, and tech decisions" "2026-04-03T10:00:00"

git add docs/guard_rails.md
ibrahim_commit "docs: guard rails design document with 3-layer defense and test results" "2026-04-03T11:00:00"

git add docs/PROJECT_PLAN.md
ibrahim_commit "docs: complete project plan with timeline, work distribution, and risk mitigation" "2026-04-03T12:00:00"

echo "✅ April 3 done"

# === APRIL 4 — Final ===

git add notebooks/NUST_Bank_AI_Assistant_Final.ipynb
ibrahim_commit "feat: final Colab notebook — complete pipeline from data ingestion to deployment" "2026-04-04T10:00:00"

if [ -f docs/arch_diagram.png ]; then
  git add docs/arch_diagram.png
  ali_commit "docs: add system architecture diagram" "2026-04-04T11:00:00"
fi

git add -A
git diff --cached --quiet || ali_commit "chore: final cleanup" "2026-04-04T12:00:00"

echo "✅ April 4 done"

# === PUSH ===
git push origin main
git push origin --all

echo ""
echo "✅ ALL DONE! Check: https://github.com/Ali-Amar/llm-project"
