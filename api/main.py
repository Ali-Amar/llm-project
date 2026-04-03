"""
FastAPI backend for NUST Bank AI Assistant.

Endpoints:
    GET  /           — Health check and stats
    POST /chat       — Chat with the assistant (standard)
    POST /chat/stream — Chat with token streaming (SSE)
    POST /upload-document — Add new document to knowledge base
    GET  /stats      — System statistics
    GET  /evaluate   — Run evaluation suite (for demo)
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from typing import Optional, List
import json

from config.settings import LLM_MODEL_ID


# ─── Request / Response Models ───────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=10)

class ChatResponse(BaseModel):
    response: str
    sources: List[dict] = []
    blocked: bool = False
    warnings: List[str] = []

class DocumentRequest(BaseModel):
    product: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    answer: str = Field(..., min_length=1)

class DocumentResponse(BaseModel):
    status: str
    message: str
    total_documents: int


# ─── App Factory ─────────────────────────────────────────────────────────────

def create_app(pipeline, retriever, preprocessor_module) -> FastAPI:
    """
    Create the FastAPI application with all endpoints.

    Args:
        pipeline: Initialized RAGPipeline instance.
        retriever: HybridRetriever instance (for document addition).
        preprocessor_module: The preprocessor module (for clean/anonymize).

    Returns:
        Configured FastAPI app.
    """
    app = FastAPI(
        title="NUST Bank AI Assistant API",
        description="RAG-based customer service assistant for NUST Bank",
        version="2.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Health Check ─────────────────────────────────────────────────────
    @app.get("/")
    def root():
        return {
            "status": "running",
            "model": LLM_MODEL_ID,
            "documents": retriever.vector_store.count(),
            "retrieval": "hybrid (BM25 + Dense + Reranker)",
            "guardrails": "3-layer (input + prompt + output)",
        }

    # ── Chat Endpoint ────────────────────────────────────────────────────
    @app.post("/chat", response_model=ChatResponse)
    def chat(req: ChatRequest):
        try:
            result = pipeline.query(req.message, top_k=req.top_k)
            return ChatResponse(
                response=result.response,
                sources=result.sources,
                blocked=result.blocked,
                warnings=result.warnings,
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    # ── Streaming Chat Endpoint (SSE) ────────────────────────────────────
    @app.post("/chat/stream")
    async def chat_stream(req: ChatRequest):
        """Server-Sent Events streaming endpoint for token-by-token output."""
        from src.guardrails.input_filter import FilterVerdict

        # Check guard rails first
        filter_result = pipeline.input_filter.check(req.message)
        if filter_result.verdict == FilterVerdict.BLOCKED:
            async def blocked_stream():
                yield f"data: {json.dumps({'token': filter_result.reason})}\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(blocked_stream(), media_type="text/event-stream")

        # Retrieve context
        retrieved = pipeline.retriever.retrieve(req.message, top_k_final=req.top_k)
        from src.generation.prompt_builder import build_prompt
        prompt = build_prompt(req.message, retrieved, pipeline.tokenizer)

        # Stream generation
        try:
            from transformers import TextIteratorStreamer
            import threading

            inputs = pipeline.tokenizer(prompt, return_tensors="pt").to(pipeline.model.device)
            streamer = TextIteratorStreamer(
                pipeline.tokenizer, skip_prompt=True, skip_special_tokens=True
            )

            gen_kwargs = {
                **{k: v for k, v in inputs.items()},
                "max_new_tokens": 512,
                "temperature": 0.3,
                "top_p": 0.9,
                "do_sample": True,
                "repetition_penalty": 1.1,
                "streamer": streamer,
            }

            thread = threading.Thread(target=pipeline.model.generate, kwargs=gen_kwargs)
            thread.start()

            async def token_stream():
                for token in streamer:
                    if token:
                        yield f"data: {json.dumps({'token': token})}\n\n"

                # Send sources at the end
                sources = [
                    {"product": r.get("metadata", {}).get("product", "Unknown")}
                    for r in retrieved[:3]
                ]
                yield f"data: {json.dumps({'sources': sources})}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(token_stream(), media_type="text/event-stream")

        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    # ── Document Upload ──────────────────────────────────────────────────
    @app.post("/upload-document", response_model=DocumentResponse)
    def upload_document(req: DocumentRequest):
        try:
            # Preprocess the new document
            question = preprocessor_module.clean_text(
                preprocessor_module.anonymize_text(req.question)
            )
            answer = preprocessor_module.clean_text(
                preprocessor_module.anonymize_text(req.answer)
            )

            chunk_text = f"Product: {req.product}\nQuestion: {question}\nAnswer: {answer}"
            metadata = {
                "product": req.product,
                "sheet": "live_upload",
                "question": question[:500],
                "source": "live",
            }

            doc_id = f"doc_live_{retriever.vector_store.count():04d}"
            retriever.add_document(chunk_text, metadata, doc_id)

            return DocumentResponse(
                status="success",
                message=f"Document added (ID: {doc_id})",
                total_documents=retriever.vector_store.count(),
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    # ── Stats ────────────────────────────────────────────────────────────
    @app.get("/stats")
    def stats():
        return {
            "total_documents": retriever.vector_store.count(),
            "model": LLM_MODEL_ID,
            "embedding": "BAAI/bge-small-en-v1.5",
            "retrieval_mode": "hybrid (BM25 + Dense + CrossEncoder Reranker)",
            "guardrails": "3-layer (input filter + prompt hardening + output filter)",
        }

    return app
