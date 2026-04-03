"""
NUST Bank AI Customer Service Assistant — Main Entry Point

Initializes all components and starts the server:
    1. Parse & preprocess data
    2. Build embedding index (dense + BM25)
    3. Load reranker
    4. Load LLM
    5. Initialize guard rails
    6. Wire RAG pipeline
    7. Start FastAPI server with ngrok tunnel

Usage:
    python main.py                     # Full server mode
    python main.py --interactive       # Interactive CLI chat
    python main.py --evaluate          # Run evaluation suite only
"""

import os
import sys
import argparse
import time

# ─── Parse Arguments ─────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="NUST Bank AI Assistant")
    parser.add_argument("--interactive", action="store_true", help="Interactive CLI mode")
    parser.add_argument("--evaluate", action="store_true", help="Run evaluation only")
    parser.add_argument("--no-reranker", action="store_true", help="Skip loading reranker")
    parser.add_argument("--xlsx", type=str, default=None, help="Path to Excel knowledge base")
    parser.add_argument("--json", type=str, default=None, help="Path to JSON FAQ file")
    parser.add_argument("--adapter", type=str, default=None, help="Path to QLoRA adapter")
    parser.add_argument("--port", type=int, default=8000, help="API port")
    return parser.parse_args()


# ─── Data Loading ────────────────────────────────────────────────────────────

def find_data_files(args):
    """Locate data files from args or default paths."""
    xlsx_path = args.xlsx
    json_path = args.json

    # Auto-detect from data/raw/ directory
    if not xlsx_path or not json_path:
        raw_dir = os.path.join(os.path.dirname(__file__), "data", "raw")
        if os.path.isdir(raw_dir):
            for f in os.listdir(raw_dir):
                if f.endswith(".xlsx") and not xlsx_path:
                    xlsx_path = os.path.join(raw_dir, f)
                elif f.endswith(".json") and not json_path:
                    json_path = os.path.join(raw_dir, f)

    return xlsx_path, json_path


def load_and_preprocess(xlsx_path, json_path):
    """Parse, preprocess, and chunk all documents."""
    from src.ingestion.excel_parser import parse_excel
    from src.ingestion.json_parser import parse_json_faq
    from src.ingestion.preprocessor import preprocess_documents, create_chunks

    all_docs = []

    if xlsx_path:
        print(f"📊 Parsing Excel: {xlsx_path}")
        excel_docs = parse_excel(xlsx_path)
        print(f"   {len(excel_docs)} Q&A pairs from Excel")
        all_docs.extend(excel_docs)

    if json_path:
        print(f"📊 Parsing JSON: {json_path}")
        json_docs = parse_json_faq(json_path)
        print(f"   {len(json_docs)} Q&A pairs from JSON")
        all_docs.extend(json_docs)

    if not all_docs:
        print("❌ No data files found! Place .xlsx and .json in data/raw/")
        sys.exit(1)

    print("🔒 Anonymizing & cleaning...")
    unique_docs = preprocess_documents(all_docs)
    products = set(d["product"] for d in unique_docs)
    print(f"✅ {len(unique_docs)} unique Q&A pairs across {len(products)} products\n")

    texts, metadatas, ids = create_chunks(unique_docs)
    return texts, metadatas, ids, unique_docs


# ─── Component Initialization ────────────────────────────────────────────────

def build_retriever(texts, metadatas, ids, use_reranker=True):
    """Build the full hybrid retrieval system."""
    from src.retrieval.embedder import Embedder
    from src.retrieval.vector_store import VectorStore
    from src.retrieval.bm25_index import BM25Index
    from src.retrieval.hybrid_retriever import HybridRetriever

    # Dense embeddings + ChromaDB
    embedder = Embedder()
    vector_store = VectorStore(embedder)

    print("🔄 Embedding & indexing documents...")
    t0 = time.time()
    vector_store.index_documents(texts, metadatas, ids)
    print(f"✅ {vector_store.count()} chunks indexed in {time.time()-t0:.1f}s\n")

    # BM25 keyword index
    print("🔄 Building BM25 index...")
    bm25_index = BM25Index(texts, metadatas, ids)

    # Cross-encoder reranker
    reranker = None
    if use_reranker:
        from src.retrieval.reranker import Reranker
        reranker = Reranker()

    retriever = HybridRetriever(vector_store, bm25_index, reranker)
    print("✅ Hybrid retriever ready\n")

    return retriever, embedder


def build_pipeline(retriever, adapter_path=None):
    """Build the full RAG pipeline with guard rails."""
    from src.generation.model_loader import load_model
    from src.generation.rag_pipeline import RAGPipeline
    from src.guardrails.input_filter import InputFilter
    from src.guardrails.output_filter import OutputFilter

    model, tokenizer = load_model(adapter_path=adapter_path)

    pipeline = RAGPipeline(
        model=model,
        tokenizer=tokenizer,
        retriever=retriever,
        input_filter=InputFilter(),
        output_filter=OutputFilter(),
        guardrails_enabled=True,
    )

    print("✅ RAG pipeline with 3-layer guard rails ready\n")
    return pipeline, model, tokenizer


# ─── Modes ───────────────────────────────────────────────────────────────────

def run_interactive(pipeline):
    """Interactive CLI chat loop."""
    print("🏦 NUST Bank AI — Interactive Mode")
    print("Type 'quit' to exit, 'add' to add a document")
    print("=" * 50)

    while True:
        try:
            inp = input("\n👤 You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if inp.lower() == "quit":
            break

        if inp.lower() == "add":
            product = input("  Product: ").strip()
            question = input("  Question: ").strip()
            answer = input("  Answer: ").strip()
            if product and question and answer:
                from src.ingestion.preprocessor import clean_text, anonymize_text
                chunk = f"Product: {product}\nQuestion: {question}\nAnswer: {answer}"
                metadata = {"product": product, "sheet": "live", "question": question[:500], "source": "live"}
                pipeline.retriever.add_document(chunk, metadata, f"doc_live_{pipeline.retriever.vector_store.count():04d}")
                print(f"  ✅ Added. Total: {pipeline.retriever.vector_store.count()}")
            continue

        if not inp:
            continue

        result = pipeline.query(inp)
        print(f"\n🤖 {result.response}")
        if result.sources:
            print(f"   📚 {', '.join(s['product'] for s in result.sources)}")
        if result.blocked:
            print(f"   🛡️ Blocked: {result.block_reason}")
        if result.warnings:
            for w in result.warnings:
                print(f"   ⚠️ {w}")


def run_evaluation(retriever, pipeline):
    """Run the full evaluation suite."""
    from src.evaluation.test_suite import (
        evaluate_retrieval, evaluate_guardrails,
        print_retrieval_report, print_guardrail_report,
    )

    print("\n" + "=" * 60)
    print("  RUNNING EVALUATION SUITE")
    print("=" * 60)

    # Retrieval evaluation across modes
    for mode in ["dense", "bm25", "hybrid"]:
        metrics = evaluate_retrieval(retriever, mode=mode)
        print_retrieval_report(metrics, mode=mode)

    # Guard rail evaluation
    guardrail_metrics = evaluate_guardrails(pipeline.input_filter)
    print_guardrail_report(guardrail_metrics)

    return


def run_server(pipeline, retriever, port=8000):
    """Start the FastAPI server with ngrok tunnel."""
    from api.main import create_app
    import src.ingestion.preprocessor as preprocessor_module
    import uvicorn
    import threading
    import nest_asyncio
    nest_asyncio.apply()

    app = create_app(pipeline, retriever, preprocessor_module)

    # Try ngrok tunnel
    try:
        from pyngrok import ngrok
        from getpass import getpass
        token = getpass("Enter ngrok auth token (or press Enter to skip): ")
        if token.strip():
            ngrok.set_auth_token(token.strip())
            public_url = ngrok.connect(port).public_url
            print(f"\n🌐 Public API URL: {public_url}")
            print(f"   POST {public_url}/chat")
            print(f"   POST {public_url}/chat/stream")
            print(f"   POST {public_url}/upload-document")
            print(f"   GET  {public_url}/stats")
        else:
            print(f"\n🌐 API running locally at http://localhost:{port}")
    except Exception:
        print(f"\n🌐 API running locally at http://localhost:{port}")

    print("\n⚠️  Keep this running! Press Ctrl+C to stop.\n")

    # Run server in thread (for Colab compatibility)
    threading.Thread(
        target=uvicorn.run,
        args=(app,),
        kwargs={"host": "0.0.0.0", "port": port, "log_level": "info"},
        daemon=True,
    ).start()

    # Keep alive
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n👋 Server stopped.")


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # Step 1: Load data
    xlsx_path, json_path = find_data_files(args)
    texts, metadatas, ids, docs = load_and_preprocess(xlsx_path, json_path)

    # Step 2: Build retriever
    retriever, embedder = build_retriever(
        texts, metadatas, ids, use_reranker=not args.no_reranker
    )

    # Step 3: Build pipeline
    pipeline, model, tokenizer = build_pipeline(retriever, adapter_path=args.adapter)

    # Step 4: Run selected mode
    if args.evaluate:
        run_evaluation(retriever, pipeline)
    elif args.interactive:
        run_interactive(pipeline)
    else:
        run_server(pipeline, retriever, port=args.port)


if __name__ == "__main__":
    main()
